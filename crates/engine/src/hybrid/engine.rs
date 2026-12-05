//! A GDN hybrid over one or two devices: step bookkeeping, PLE rows from the host table, the
//! cross-device exchange, logits and speculative rollback.

use anyhow::{ensure, Context, Result};
use missile_gguf::GgufModel;
use missile_kernels::args::core::{StepInfo, MAX_SNAPSHOTS, MAX_T};
use missile_model::qwen4::config::PleConfig;
use missile_model::qwen4::loop_adapter::LoopAdapter;
use missile_model::qwen4::ple::{gather, TokenWindow};
use missile_model::tensor::Matrix;

use super::exchange::Exchange;
use super::mtp::MTP_TOKENS_PER_CALL;
use super::recurrence::RecurrenceMats;
use super::shard::{Head, ShardRunner};
use super::weights::{MtpMats, ShardWeights};
use crate::arch::ArchDims;
use crate::gpu::Gpu;
use crate::placement::Shard;

/// Tensor-parallel widths the engine supports.
const MAX_WORLD: usize = 2;
const FIRST_SEQ: u32 = 1;
/// Graph keys: one per MTP head input, then one per trunk step size (with or without GDN
/// snapshots) since launch grids follow the step size.
const GRAPH_MTP_SAVED: u64 = 0;
const GRAPH_MTP_HEAD: u64 = 1;
const GRAPH_MTP_TRUNK_ROW: u64 = 2;
const GRAPH_TRUNK: u64 = GRAPH_MTP_TRUNK_ROW + MAX_T as u64;

fn trunk_graph(t: usize, snapshots: bool) -> u64 {
    GRAPH_TRUNK + 2 * t as u64 + u64::from(snapshots)
}

/// The n-gram table stays in host memory; its rows are gathered per step.
struct PleHost<'g> {
    table: Matrix<'g>,
    cfg: PleConfig,
    window: TokenWindow,
}

pub struct HybridEngine<'g> {
    pub arch: ArchDims,
    gguf: &'g GgufModel,
    shards: Vec<ShardRunner>,
    ple: Option<PleHost<'g>>,
    /// Window before the last step, to replay accepted tokens after a rollback.
    window_before: Option<TokenWindow>,
    pos: usize,
    /// Step counter in `StepInfo.seq`; starts at 1 because the cross-device flags start at 0 and
    /// a sum waits for `flag >= epoch`.
    seq: u32,
    capacity: usize,
    last_step: usize,
    /// Cache slots of the MTP head holding verified positions.
    mtp_slots: usize,
    /// Head of the last step (trunk or MTP draft), for reading its logits.
    last_head: Head,
}

/// Where the MTP head reads its `h` from.
#[derive(Debug, Clone, Copy)]
pub enum HeadInput {
    /// MTP input of the last verified trunk position (kept across steps).
    Saved,
    /// MTP input after token `i` of the last trunk step.
    Trunk(usize),
    /// The head's own output from its previous call (chained drafts).
    Head,
}

impl<'g> HybridEngine<'g> {
    /// Loads the model over `gpus` (1 or 2 devices, tensor parallel) for `capacity` tokens.
    pub fn load(gguf: &'g GgufModel, gpus: Vec<Gpu>, capacity: usize) -> Result<Self> {
        Self::load_with_draft_vocab(gguf, gpus, capacity, None)
    }

    /// Like [`Self::load`]; MTP drafts only among the first `draft_vocab` ids (all when `None`).
    pub fn load_with_draft_vocab(gguf: &'g GgufModel, gpus: Vec<Gpu>, capacity: usize, draft_vocab: Option<usize>) -> Result<Self> {
        let arch = ArchDims::from_gguf(gguf)?;
        let world = gpus.len();
        ensure!((1..=MAX_WORLD).contains(&world), "{world} devices: 1 or {MAX_WORLD} supported");
        let mut shards = Vec::with_capacity(world);
        for (rank, gpu) in gpus.into_iter().enumerate() {
            let draft = draft_vocab.unwrap_or(arch.vocab);
            let weights = ShardWeights::load(gguf, &arch, Shard::new(rank, world)?, draft).with_context(|| format!("shard {rank}"))?;
            shards.push(ShardRunner::new(gpu, &arch, &weights, capacity)?);
        }
        if world == MAX_WORLD {
            link(&mut shards, arch.n_embd)?;
        }
        let ple = match &arch.ple {
            Some(p) => Some(PleHost { table: Matrix::load(gguf, "per_layer_token_embd.weight")?, cfg: p.clone(), window: TokenWindow::new(p) }),
            None => None,
        };
        Ok(Self { arch, gguf, shards, ple, window_before: None, pos: 0, seq: FIRST_SEQ, capacity, last_step: 0, mtp_slots: 0, last_head: Head::Full })
    }

    /// Starts a new sequence at position 0 (same weights, buffers and recorded graphs).
    pub fn reset(&mut self) -> Result<()> {
        for shard in &mut self.shards {
            shard.reset()?;
        }
        if let Some(ple) = &mut self.ple {
            ple.window = TokenWindow::new(&ple.cfg);
        }
        self.window_before = None;
        self.pos = 0;
        self.mtp_slots = 0;
        self.last_step = 0;
        self.last_head = Head::Full;
        Ok(())
    }

    /// Bytes allocated on each device (weights, caches, activations).
    pub fn device_bytes(&self) -> Vec<usize> {
        self.shards.iter().map(|s| s.gpu.allocated_bytes()).collect()
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// Loads the MTP head from `gguf` (an `mtp-*.gguf` sidecar or the target file).
    pub fn attach_mtp(&mut self, gguf: &GgufModel) -> Result<()> {
        let world = self.shards.len();
        for (rank, shard) in self.shards.iter_mut().enumerate() {
            let mats = MtpMats::load(gguf, self.gguf, &self.arch, Shard::new(rank, world)?).with_context(|| format!("MTP head, shard {rank}"))?;
            shard.attach_mtp(&mats, self.capacity)?;
        }
        Ok(())
    }

    /// Runs the adapter's core layers `num_passes` times per token (Looped-Qwen4); before the
    /// first step, since the step graphs are recorded with or without the loop.
    pub fn attach_loop(&mut self, adapter: &LoopAdapter) -> Result<()> {
        ensure!(self.pos == 0, "attach the loop adapter before the first step");
        let mats = RecurrenceMats::new(adapter, &self.arch)?;
        for shard in &mut self.shards {
            shard.attach_loop(&mats, self.capacity)?;
        }
        Ok(())
    }

    pub fn mtp_slots(&self) -> usize {
        self.mtp_slots
    }

    /// Runs the MTP head on `token` (rotary position `pos`, head cache slot `slot`) and returns
    /// its greedy draft for the next position.
    pub fn mtp_step(&mut self, token: u32, pos: usize, slot: usize, input: HeadInput) -> Result<u32> {
        ensure!(slot < self.capacity, "MTP cache full");
        let mut info = StepInfo { n_tokens: MTP_TOKENS_PER_CALL as i32, pos0: pos as i32, slot0: slot as i32, seq: self.seq, ..StepInfo::default() };
        info.tokens[0] = i32::try_from(token).context("token id")?;
        let mut inputs = Vec::with_capacity(self.shards.len());
        for shard in &mut self.shards {
            shard.upload_mtp_step(&info)?;
            inputs.push(match input {
                HeadInput::Saved => shard.saved_mtp_input()?,
                HeadInput::Trunk(i) => shard.trunk_mtp_input(i),
                HeadInput::Head => shard.head_mtp_input()?,
            } as u64);
        }
        let key = match input {
            HeadInput::Saved => GRAPH_MTP_SAVED,
            HeadInput::Head => GRAPH_MTP_HEAD,
            HeadInput::Trunk(i) => GRAPH_MTP_TRUNK_ROW + i as u64,
        };
        run_all(&self.shards, |shard, rank| shard.gpu.replay_or_record(key, || shard.enqueue_mtp(inputs[rank] as *const f32)))?;
        for shard in &self.shards {
            shard.gpu.synchronize()?;
        }
        self.seq += 1;
        self.last_step = MTP_TOKENS_PER_CALL;
        self.last_head = Head::Draft;
        Ok(self.argmax()?[0])
    }

    /// Feeds the verified `tokens` (positions `pos - tokens.len()..pos` of the last trunk step,
    /// its first `tokens.len()` rows) to the MTP head, then keeps the last trunk MTP input.
    pub fn mtp_observe(&mut self, tokens: &[u32]) -> Result<()> {
        let first = self.pos - tokens.len();
        for (i, &tok) in tokens.iter().enumerate() {
            let q = first + i;
            if q == 0 {
                continue;
            }
            let input = if i == 0 { HeadInput::Saved } else { HeadInput::Trunk(i - 1) };
            self.mtp_step(tok, q, self.mtp_slots, input)?;
            self.mtp_slots += 1;
        }
        for shard in &mut self.shards {
            shard.save_mtp_input(tokens.len() - 1)?;
        }
        Ok(())
    }

    /// Greedy chain of `n` MTP drafts after `next` (the token at the current position).
    pub fn mtp_draft(&mut self, next: u32, n: usize) -> Result<Vec<u32>> {
        let mut drafts = Vec::with_capacity(n);
        let (mut tok, mut input) = (next, HeadInput::Saved);
        for j in 0..n {
            tok = self.mtp_step(tok, self.pos + j, self.mtp_slots + j, input)?;
            drafts.push(tok);
            input = HeadInput::Head;
        }
        Ok(drafts)
    }

    /// Runs `tokens` (≤ MAX_T) through the model; with `snapshots` (≤ MAX_SNAPSHOTS tokens) the
    /// GDN states after each token are kept so that [`Self::rollback`] can drop a rejected tail.
    pub fn forward(&mut self, tokens: &[u32], snapshots: bool) -> Result<()> {
        let t = tokens.len();
        ensure!((1..=MAX_T).contains(&t), "{t} tokens per step (1..={MAX_T})");
        ensure!(!snapshots || t <= MAX_SNAPSHOTS, "snapshots of a {t}-token step (at most {MAX_SNAPSHOTS})");
        ensure!(self.pos + t <= self.capacity, "context full ({} + {t} > {})", self.pos, self.capacity);
        let mut info = StepInfo { n_tokens: t as i32, pos0: self.pos as i32, slot0: self.pos as i32, seq: self.seq, ..StepInfo::default() };
        for (slot, &tok) in info.tokens.iter_mut().zip(tokens) {
            *slot = i32::try_from(tok).context("token id")?;
        }
        let rows = self.ple_rows(tokens)?;
        for shard in &mut self.shards {
            shard.upload_step(&info, rows.as_deref())?;
        }
        let key = trunk_graph(t, snapshots && t > 1);
        run_all(&self.shards, |shard, _| shard.gpu.replay_or_record(key, || shard.enqueue(t, snapshots)))?;
        for shard in &self.shards {
            shard.gpu.synchronize()?;
        }
        self.pos += t;
        self.seq += 1;
        self.last_step = t;
        self.last_head = Head::Full;
        Ok(())
    }

    /// Full-vocabulary logits of each token of the last step.
    pub fn logits(&self) -> Result<Vec<Vec<f32>>> {
        let t = self.last_step;
        let head = self.last_head;
        let parts = self.shards.iter().map(|s| s.logits(t, head)).collect::<Result<Vec<_>>>()?;
        Ok((0..t)
            .map(|i| parts.iter().zip(&self.shards).flat_map(|(p, s)| p[i * s.head_rows(head)..(i + 1) * s.head_rows(head)].to_vec()).collect())
            .collect())
    }

    /// Greedy token after each token of the last step.
    pub fn argmax(&self) -> Result<Vec<u32>> {
        if let [only] = self.shards.as_slice() {
            return only.argmax(self.last_step)?.into_iter().map(|i| u32::try_from(i).context("argmax id")).collect();
        }
        Ok(self.logits()?.iter().map(|l| missile_model::ops::argmax(l) as u32).collect())
    }

    /// The best candidates (token, logit) after each token of the last step, best first.
    pub fn candidates(&self) -> Result<Vec<Vec<(u32, f32)>>> {
        let t = self.last_step;
        let mut merged: Vec<Vec<(u32, f32)>> = vec![Vec::new(); t];
        for shard in &self.shards {
            let offset = shard.vocab_offset(self.last_head) as u32;
            for (all, local) in merged.iter_mut().zip(shard.top_candidates(t)?) {
                all.extend(local.into_iter().map(|(id, v)| (offset + id as u32, v)));
            }
        }
        for c in &mut merged {
            c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        Ok(merged)
    }

    /// Keeps the first `keep` tokens of the last (snapshotted) step and drops the rest.
    pub fn rollback(&mut self, step_tokens: &[u32], keep: usize) -> Result<()> {
        let t = self.last_step;
        ensure!(step_tokens.len() == t && (1..=t).contains(&keep), "rollback of {keep} kept tokens on a {t}-token step");
        if keep < t {
            for shard in &mut self.shards {
                shard.restore_snapshots(keep)?;
            }
            self.pos -= t - keep;
            if let (Some(ple), Some(before)) = (self.ple.as_mut(), self.window_before.take()) {
                ple.window = before;
                for &tok in &step_tokens[..keep] {
                    ple.window.push(&ple.cfg, tok);
                }
            }
        }
        self.last_step = keep;
        Ok(())
    }

    /// `[T][embed_dim]` n-gram rows gathered on the host (the window advances).
    fn ple_rows(&mut self, tokens: &[u32]) -> Result<Option<Vec<f32>>> {
        let Some(ple) = self.ple.as_mut() else { return Ok(None) };
        self.window_before = Some(ple.window.clone());
        let dim = ple.cfg.embed_dim();
        let mut rows = vec![0.0; tokens.len() * dim];
        for (&tok, out) in tokens.iter().zip(rows.chunks_mut(dim)) {
            let context = ple.window.push(&ple.cfg, tok);
            gather(&ple.table, &ple.cfg, &context, out)?;
        }
        Ok(Some(rows))
    }
}

/// Queues work on every device at once: under tensor parallelism the devices wait on each
/// other's flags, so (emulated) launches must not run one device after the other.
fn run_all(shards: &[ShardRunner], work: impl Fn(&ShardRunner, usize) -> Result<()> + Sync) -> Result<()> {
    if let [only] = shards {
        return work(only, 0);
    }
    std::thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = shards.iter().enumerate().map(|(rank, s)| scope.spawn(move || work(s, rank))).collect();
        handles.into_iter().try_for_each(|h| h.join().map_err(|_| anyhow::anyhow!("device thread panicked"))?)
    })
}

/// Gives each of the two devices the address of the other's receive buffer and flags.
fn link(shards: &mut [ShardRunner], n_embd: usize) -> Result<()> {
    if !shards[0].gpu.is_emulated() {
        let (a, b) = (shards[0].gpu.index, shards[1].gpu.index);
        ensure!(
            missile_hip::enable_peer_access(a, b)?,
            "GPU {a} cannot write to GPU {b}: enable peer access (on X99, MMIOH base below 16 TiB, see docs/RESEARCH.md)"
        );
    }
    let own = shards.iter().map(|s| Exchange::alloc(&s.gpu, n_embd)).collect::<Result<Vec<_>>>()?;
    let addresses: Vec<(u64, u64)> = own.iter().map(Exchange::addresses).collect();
    for (rank, (shard, buffers)) in shards.iter_mut().zip(own).enumerate() {
        let (peer_recv, peer_flags) = addresses[1 - rank];
        shard.set_exchange(Exchange::new(buffers, peer_recv, peer_flags));
    }
    Ok(())
}
