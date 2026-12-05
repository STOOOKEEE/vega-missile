//! Shard weights of the tiny Qwen4 and Qwen3.5 models load with the expected layouts.

use std::path::{Path, PathBuf};

use missile_engine::arch::ArchDims;
use missile_engine::hybrid::weights::{FfnMats, MixerMats, ReadMats, ShardWeights};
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

fn load(path: &Path) -> (ArchDims, ShardWeights) {
    let gguf = GgufModel::open_single(path).expect("open");
    let arch = ArchDims::from_gguf(&gguf).expect("architecture");
    let w = ShardWeights::load(&gguf, &arch, Shard::SINGLE, arch.vocab).expect("load");
    assert_eq!(w.layers.len(), arch.n_layer);
    assert_eq!(w.output.rows, arch.vocab);
    assert!(w.bytes() > 0);
    let MixerMats::Linear(gdn) = &w.layers[0].mixer else { panic!("layer 0 is GDN") };
    assert_eq!(gdn.qkvz.rows, arch.gdn.conv_channels() + arch.gdn.v_heads * arch.gdn.v_dim);
    assert_eq!(gdn.conv.len(), arch.gdn.conv_channels() * arch.gdn.conv_kernel);
    (arch, w)
}

#[test]
fn tiny_qwen4_loads_as_one_shard() {
    let Some(path) = fixture("tiny-qwen4/tiny-qwen4-q8_0.gguf") else { return };
    let (arch, w) = load(&path);
    let FfnMats::Moe(moe) = &w.layers[0].ffn else { panic!("Qwen4 layers are MoE") };
    assert_eq!(moe.router.rows, arch.moe.expect("experts").n_expert + 1);
    assert!(matches!(w.layers[0].attn_read, ReadMats::Gated(_)));
    assert!(w.layers[arch.ple.as_ref().expect("ple").layer].ple.is_some());
}

#[test]
fn tiny_qwen35_loads_as_one_shard() {
    let Some(path) = fixture("tiny-qwen35/tiny-qwen35-q8_0.gguf") else { return };
    let (arch, w) = load(&path);
    let FfnMats::Dense(ffn) = &w.layers[0].ffn else { panic!("Qwen3.5 layers are dense") };
    assert_eq!(ffn.local_width, arch.ffn);
    assert!(matches!(w.head_read, ReadMats::Norm(_)));
    let attention = arch.layers.iter().position(|&m| m == missile_engine::arch::Mixer::Attention).expect("an attention layer");
    let MixerMats::Attention(at) = &w.layers[attention].mixer else { panic!("layer {attention} is attention") };
    assert!(at.indexer.is_none());
}
