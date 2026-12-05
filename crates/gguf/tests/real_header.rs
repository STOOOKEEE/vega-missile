//! Parses the metadata-only first split of the ggml-org Qwen4-35B-A3B Q8_0 model.

use std::path::Path;

use missile_gguf::GgufModel;

const SAMPLE: &str = "/Users/armandsechon/dev/ai-lab/refs/ggufhdr/q8_1.gguf";
const VOCAB_SIZE: usize = 248_320;

#[test]
fn parses_qwen4_q8_header() {
    if !Path::new(SAMPLE).exists() {
        eprintln!("skipping: {SAMPLE} not found");
        return;
    }
    let m = GgufModel::open_single(SAMPLE).unwrap();
    assert_eq!(m.architecture().unwrap(), "qwen4exp");
    assert_eq!(m.get_u64("qwen4exp.block_count").unwrap(), 40);
    assert_eq!(m.get_u64("split.count").unwrap(), 3);
    let offsets = m.get_u64_array("qwen4exp.ple.head_offsets").unwrap();
    assert_eq!(offsets.len(), 16);
    assert_eq!(offsets[1], 10_000_019);
    assert_eq!(m.get_bool_array("qwen4exp.attention.recurrent_layers").unwrap().len(), 40);
    assert!(m.get_f32("qwen4exp.rope.freq_base").unwrap() > 1e6);
    let tokens = m.get_str_array("tokenizer.ggml.tokens").unwrap();
    assert_eq!(tokens.len(), VOCAB_SIZE);
    assert_eq!(tokens[0], "!");
    assert_eq!(m.get_str("tokenizer.ggml.pre").unwrap(), "qwen4");
    assert_eq!(m.tensors().count(), 0);
}
