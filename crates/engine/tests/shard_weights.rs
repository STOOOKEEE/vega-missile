//! Shard weights of the tiny Qwen4 and Qwen3.5 models load with the expected layouts.

use std::path::{Path, PathBuf};

use missile_engine::arch::ArchDims;
use missile_engine::hybrid::weights::{FfnMats, LayerMats, MixerMats, ReadMats, ShardHead};
use missile_engine::placement::Shard;
use missile_gguf::GgufModel;

fn fixture(relative: &str) -> Option<PathBuf> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(relative);
    if !path.exists() {
        println!("skipping: {} missing, run the scripts/make_tiny_*.py generator", path.display());
        return None;
    }
    Some(path)
}

/// The host-side head and every layer of `path` as one shard.
fn load(path: &Path) -> (ArchDims, ShardHead, Vec<LayerMats>) {
    let gguf = GgufModel::open_single(path).expect("open");
    let arch = ArchDims::from_gguf(&gguf).expect("architecture");
    let head = ShardHead::load(&gguf, &arch, Shard::SINGLE, arch.vocab).expect("head");
    let layers: Vec<LayerMats> = (0..arch.n_layer).map(|il| LayerMats::load(&gguf, &arch, Shard::SINGLE, il).expect("layer")).collect();
    assert_eq!(head.output.rows, arch.vocab);
    let MixerMats::Linear(gdn) = &layers[0].mixer else { panic!("layer 0 is GDN") };
    assert_eq!(gdn.qkvz.rows, arch.gdn.conv_channels() + arch.gdn.v_heads * arch.gdn.v_dim);
    assert_eq!(gdn.conv.len(), arch.gdn.conv_channels() * arch.gdn.conv_kernel);
    (arch, head, layers)
}

#[test]
fn tiny_qwen4_loads_as_one_shard() {
    let Some(path) = fixture("tiny-qwen4/tiny-qwen4-q8_0.gguf") else { return };
    let (arch, _, layers) = load(&path);
    let FfnMats::Moe(moe) = &layers[0].ffn else { panic!("Qwen4 layers are MoE") };
    assert_eq!(moe.router.rows, arch.moe.expect("experts").n_expert + 1);
    assert!(matches!(layers[0].attn_read, ReadMats::Gated(_)));
    assert!(layers[arch.ple.as_ref().expect("ple").layer].ple.is_some());
}

#[test]
fn tiny_qwen35_loads_as_one_shard() {
    let Some(path) = fixture("tiny-qwen35/tiny-qwen35-q8_0.gguf") else { return };
    let (arch, head, layers) = load(&path);
    let FfnMats::Dense(ffn) = &layers[0].ffn else { panic!("Qwen3.5 layers are dense") };
    assert_eq!(ffn.local_width, arch.ffn);
    assert!(matches!(head.head_read, ReadMats::Norm(_)));
    let attention = arch.layers.iter().position(|&m| m == missile_engine::arch::Mixer::Attention).expect("an attention layer");
    let MixerMats::Attention(at) = &layers[attention].mixer else { panic!("layer {attention} is attention") };
    assert!(at.indexer.is_none());
}
