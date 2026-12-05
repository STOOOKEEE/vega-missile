//! `missile inspect`: what a GGUF holds and how many bytes one decoded token reads.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use missile_gguf::{GgufModel, TensorInfo};
use missile_model::qwen4::Qwen4Config;

const GIB: f64 = (1u64 << 30) as f64;
/// Effective HBM bandwidth of one MI50 measured by others (docs/RESEARCH.md).
const MI50_EFFECTIVE_BYTES_PER_S: f64 = 800e9;

/// How a tensor is read during one decode step.
enum Access {
    /// Every weight is read once.
    Full,
    /// A routed expert stack: `used / total` of it is read.
    Experts,
    /// A lookup table: a handful of rows, negligible.
    Rows,
}

fn access(t: &TensorInfo) -> Access {
    if t.name.ends_with("_exps.weight") {
        Access::Experts
    } else if t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight" {
        Access::Rows
    } else {
        Access::Full
    }
}

pub fn run(path: &Path) -> Result<()> {
    let gguf = GgufModel::open(path)?;
    println!("architecture: {}", gguf.architecture()?);
    let cfg = Qwen4Config::from_gguf(&gguf).ok();
    if let Some(c) = &cfg {
        let sparse = c.layers.iter().take(c.n_layer).filter(|k| matches!(k, missile_model::qwen4::config::LayerKind::Sparse)).count();
        println!(
            "layers {} ({} GDN + {sparse} QSA), width {}, experts {} (top {}), hc {}, vocab {}",
            c.n_layer,
            c.n_layer - sparse,
            c.n_embd,
            c.n_expert,
            c.n_expert_used,
            c.hc_count,
            c.vocab
        );
    }

    let mut by_type: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut per_token = 0.0f64;
    let mut total = 0u64;
    for t in gguf.tensors() {
        let bytes = t.n_bytes() as u64;
        total += bytes;
        let entry = by_type.entry(t.ty.to_string()).or_default();
        entry.0 += 1;
        entry.1 += bytes;
        per_token += match (access(t), &cfg) {
            (Access::Full, _) => bytes as f64,
            (Access::Experts, Some(c)) => bytes as f64 * c.n_expert_used as f64 / c.n_expert as f64,
            (Access::Experts, None) | (Access::Rows, _) => 0.0,
        };
    }
    println!("total {:.2} GiB in {} tensors", total as f64 / GIB, gguf.tensors().count());
    for (ty, (count, bytes)) in &by_type {
        println!("  {ty:<8} {count:>5} tensors {:>8.2} GiB", *bytes as f64 / GIB);
    }
    println!(
        "weights read per decoded token: {:.2} GiB → bandwidth ceiling {:.0} tok/s on one MI50, {:.0} on two (tensor parallel)",
        per_token / GIB,
        MI50_EFFECTIVE_BYTES_PER_S / per_token,
        2.0 * MI50_EFFECTIVE_BYTES_PER_S / per_token
    );
    Ok(())
}
