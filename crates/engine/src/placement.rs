//! Tensor-parallel slicing of Qwen4 weights over `world` GPUs (1 or 2).
//!
//! Split: GDN key heads (and the value heads that read them), attention KV heads (and their
//! query heads), the width of every expert, the vocabulary of the output head. Replicated: the
//! residual streams, the gated-residual matrices, the router, the QSA indexer and the PLE
//! projections. Every split block ends in a partial sum that `vm_allreduce2` completes.

use std::ops::Range;

use anyhow::{ensure, Result};
use crate::arch::ArchDims;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shard {
    pub rank: usize,
    pub world: usize,
}

impl Shard {
    pub const SINGLE: Self = Self { rank: 0, world: 1 };

    pub fn new(rank: usize, world: usize) -> Result<Self> {
        ensure!(world >= 1 && rank < world, "invalid shard {rank}/{world}");
        Ok(Self { rank, world })
    }

    /// This rank's contiguous share of `n` items (`n` must divide evenly).
    pub fn part(&self, n: usize) -> Range<usize> {
        let size = n / self.world;
        self.rank * size..(self.rank + 1) * size
    }
}

/// Checks that every split dimension divides evenly and stays block-aligned.
pub fn check(cfg: &ArchDims, world: usize) -> Result<()> {
    const QBLOCK: usize = crate::repack::QBLOCK;
    ensure!(cfg.gdn.k_heads.is_multiple_of(world), "{} GDN key heads over {world} GPUs", cfg.gdn.k_heads);
    ensure!(cfg.n_head_kv.is_multiple_of(world), "{} KV heads over {world} GPUs", cfg.n_head_kv);
    ensure!(cfg.ffn.is_multiple_of(world * QBLOCK), "FFN / expert width {} over {world} GPUs", cfg.ffn);
    ensure!(cfg.shared_ffn.is_multiple_of(world * QBLOCK), "shared expert width {} over {world} GPUs", cfg.shared_ffn);
    ensure!(cfg.vocab.is_multiple_of(world), "vocabulary {} over {world} GPUs", cfg.vocab);
    Ok(())
}

/// Global GDN value heads owned by `shard`, in local order (local head `l` reads local key
/// head `l % local_k_heads`, which keeps the GGUF tiled order).
pub fn gdn_v_heads(cfg: &ArchDims, shard: Shard) -> Vec<usize> {
    let keys = shard.part(cfg.gdn.k_heads);
    let groups = cfg.gdn.v_heads / cfg.gdn.k_heads;
    (0..groups).flat_map(|g| keys.clone().map(move |k| g * cfg.gdn.k_heads + k)).collect()
}

/// Rows of the fused `[q | k | v | z]` projection owned by `shard`, in local order.
pub fn gdn_qkvz_rows(cfg: &ArchDims, shard: Shard) -> Vec<usize> {
    let (kd, vd) = (cfg.gdn.k_dim, cfg.gdn.v_dim);
    let key_width = cfg.gdn.k_heads * kd;
    let value_width = cfg.gdn.v_heads * vd;
    let keys: Vec<usize> = shard.part(cfg.gdn.k_heads).flat_map(|h| h * kd..(h + 1) * kd).collect();
    let values: Vec<usize> = gdn_v_heads(cfg, shard).into_iter().flat_map(|h| h * vd..(h + 1) * vd).collect();
    let q = keys.iter().copied();
    let k = keys.iter().map(|r| key_width + r);
    let v = values.iter().map(|r| 2 * key_width + r);
    let z = values.iter().map(|r| 2 * key_width + value_width + r);
    q.chain(k).chain(v).chain(z).collect()
}

/// Rows of the fused `[beta | alpha]` projection owned by `shard`.
pub fn gdn_beta_alpha_rows(cfg: &ArchDims, shard: Shard) -> Vec<usize> {
    let heads = gdn_v_heads(cfg, shard);
    heads.iter().copied().chain(heads.iter().map(|h| cfg.gdn.v_heads + h)).collect()
}

/// Short-conv channels (q, k, v) owned by `shard`: the first `local` rows of `gdn_qkvz_rows`.
pub fn gdn_conv_channels(cfg: &ArchDims, shard: Shard) -> Vec<usize> {
    let local = (2 * cfg.gdn.k_heads * cfg.gdn.k_dim + cfg.gdn.v_heads * cfg.gdn.v_dim) / shard.world;
    gdn_qkvz_rows(cfg, shard).into_iter().take(local).collect()
}

/// Input columns of `ssm_out` owned by `shard`, adjacent heads merged into one range.
pub fn gdn_out_cols(cfg: &ArchDims, shard: Shard) -> Vec<Range<usize>> {
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for h in gdn_v_heads(cfg, shard) {
        let cols = h * cfg.gdn.v_dim..(h + 1) * cfg.gdn.v_dim;
        match ranges.last_mut() {
            Some(last) if last.end == cols.start => last.end = cols.end,
            _ => ranges.push(cols),
        }
    }
    ranges
}

/// Query heads owned by `shard`: those of its KV heads.
pub fn attn_q_heads(cfg: &ArchDims, shard: Shard) -> Range<usize> {
    shard.part(cfg.n_head)
}

/// Rows of `attn_q` (per head: query then gate, `head_dim` each) owned by `shard`.
pub fn attn_q_rows(cfg: &ArchDims, shard: Shard) -> Vec<usize> {
    let per_head = 2 * cfg.head_dim;
    attn_q_heads(cfg, shard).flat_map(|h| h * per_head..(h + 1) * per_head).collect()
}

/// Rows of `attn_k` / `attn_v` owned by `shard`.
pub fn attn_kv_rows(cfg: &ArchDims, shard: Shard) -> Range<usize> {
    let kv = shard.part(cfg.n_head_kv);
    kv.start * cfg.head_dim..kv.end * cfg.head_dim
}

/// Input columns of `attn_output` owned by `shard`.
pub fn attn_out_cols(cfg: &ArchDims, shard: Shard) -> Range<usize> {
    let heads = attn_q_heads(cfg, shard);
    heads.start * cfg.head_dim..heads.end * cfg.head_dim
}

/// Slice of every expert's (and the shared expert's) hidden width owned by `shard`.
pub fn ffn_part(width: usize, shard: Shard) -> Range<usize> {
    shard.part(width)
}

/// Vocabulary rows of the output head owned by `shard`.
pub fn vocab_part(cfg: &ArchDims, shard: Shard) -> Range<usize> {
    shard.part(cfg.vocab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use missile_model::gdn::OutputGate;
    use missile_model::qwen4::Qwen4Config;

    fn cfg() -> ArchDims {
        ArchDims::from(&Qwen4Config {
            n_layer: 4,
            n_embd: 2048,
            vocab: 248320,
            rms_eps: 1e-6,
            layers: Vec::new(),
            n_head: 16,
            n_head_kv: 2,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 1e7,
            indexer_heads: 4,
            indexer_dim: 128,
            indexer_budget: 2048,
            compress_ratio: 4,
            conv_kernel: 4,
            k_heads: 16,
            v_heads: 32,
            k_dim: 128,
            v_dim: 128,
            gdn_gate: OutputGate::Sigmoid,
            n_expert: 256,
            n_expert_used: 8,
            expert_ffn: 512,
            shared_ffn: 512,
            expert_weights_norm: true,
            hc_count: 4,
            hc_low_rank: 256,
            ple: None,
            n_nextn: 0,
        })
    }

    fn covers_once(parts: Vec<Vec<usize>>, n: usize) -> bool {
        let mut all: Vec<usize> = parts.into_iter().flatten().collect();
        all.sort_unstable();
        all == (0..n).collect::<Vec<_>>()
    }

    #[test]
    fn two_way_split_covers_every_row_once() {
        let c = cfg();
        check(&c, 2).expect("Qwen4 splits over 2 GPUs");
        let shards = [Shard::new(0, 2).unwrap(), Shard::new(1, 2).unwrap()];
        let qkvz = 2 * c.gdn.k_heads * c.gdn.k_dim + 2 * c.gdn.v_heads * c.gdn.v_dim;
        assert!(covers_once(shards.iter().map(|&s| gdn_qkvz_rows(&c, s)).collect(), qkvz));
        assert!(covers_once(shards.iter().map(|&s| gdn_beta_alpha_rows(&c, s)).collect(), 2 * c.gdn.v_heads));
        assert!(covers_once(shards.iter().map(|&s| attn_q_rows(&c, s)).collect(), 2 * c.n_head * c.head_dim));
    }

    #[test]
    fn local_value_heads_keep_tiled_key_order() {
        let c = cfg();
        let s = Shard::new(1, 2).unwrap();
        let local_k = c.gdn.k_heads / 2;
        let keys = s.part(c.gdn.k_heads);
        for (l, g) in gdn_v_heads(&c, s).into_iter().enumerate() {
            assert_eq!(keys.start + l % local_k, g % c.gdn.k_heads);
        }
    }

    #[test]
    fn single_shard_is_identity() {
        let c = cfg();
        let rows = gdn_qkvz_rows(&c, Shard::SINGLE);
        assert!(rows.iter().enumerate().all(|(i, &r)| i == r));
    }
}
