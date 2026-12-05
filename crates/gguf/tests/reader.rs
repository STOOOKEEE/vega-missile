mod common;

use std::path::{Path, PathBuf};

use common::GgufWriter;
use missile_gguf::{GgmlType, GgufModel, MetaValue};

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn str_value(s: &str) -> MetaValue {
    MetaValue::Str(s.to_owned())
}

fn sample_writer() -> GgufWriter {
    let q8_block: Vec<u8> = (0..GgmlType::Q8_0.block_bytes() as u8).collect();
    GgufWriter::default()
        .kv("general.architecture", str_value("qwen4exp"))
        .kv("qwen4exp.block_count", MetaValue::U32(40))
        .kv("neg", MetaValue::I32(-3))
        .kv("eps", MetaValue::F32(1e-6))
        .kv("flag", MetaValue::Bool(true))
        .kv(
            "nested",
            MetaValue::Array(vec![
                MetaValue::Array(vec![MetaValue::U8(1), MetaValue::U8(2)]),
                MetaValue::Array(vec![MetaValue::U8(3)]),
            ]),
        )
        .kv(
            "layers",
            MetaValue::Array(vec![MetaValue::Bool(true), MetaValue::Bool(false)]),
        )
        .kv(
            "tokens",
            MetaValue::Array(vec![str_value("a"), str_value("é")]),
        )
        .kv(
            "offsets",
            MetaValue::Array(vec![MetaValue::I64(0), MetaValue::U64(10_000_019)]),
        )
        .tensor("f", &[3], GgmlType::F32, vec![1; 12])
        .tensor("w", &[32, 2], GgmlType::Q8_0, [q8_block.clone(), q8_block].concat())
}

#[test]
fn reads_metadata_and_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "m.gguf", &sample_writer().to_bytes());
    let m = GgufModel::open(&path).unwrap();

    assert_eq!(m.architecture().unwrap(), "qwen4exp");
    assert_eq!(m.get_u64("qwen4exp.block_count").unwrap(), 40);
    assert!(m.get_u64("neg").is_err());
    assert_eq!(m.get_i64("neg").unwrap(), -3);
    assert_eq!(m.get_f32("eps").unwrap(), 1e-6);
    assert!(m.get_bool("flag").unwrap());
    assert_eq!(m.get_bool_array("layers").unwrap(), vec![true, false]);
    assert_eq!(m.get_str_array("tokens").unwrap(), vec!["a", "é"]);
    assert_eq!(m.get_u64_array("offsets").unwrap(), vec![0, 10_000_019]);
    let nested = m.meta("nested").unwrap().as_array().unwrap();
    assert_eq!(nested[0], MetaValue::Array(vec![MetaValue::U8(1), MetaValue::U8(2)]));
    assert!(m.get_str("missing").unwrap_err().to_string().contains("missing"));

    let w = m.tensor("w").unwrap();
    assert_eq!((w.ty, w.row_len(), w.n_rows(), w.n_elements()), (GgmlType::Q8_0, 32, 2, 64));
    assert_eq!(w.n_bytes(), 68);
    let data = m.data(w);
    assert_eq!(data.len(), 68);
    assert_eq!(&data[..3], &[0, 1, 2]);
    assert_eq!(m.data(m.tensor("f").unwrap()), &[1; 12]);
    assert_eq!(m.tensors().count(), 2);
}

#[test]
fn honours_custom_alignment() {
    let mut writer = sample_writer().kv("general.alignment", MetaValue::U32(64));
    writer.alignment = Some(64);
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "a.gguf", &writer.to_bytes());
    let m = GgufModel::open(&path).unwrap();
    assert_eq!(m.data(m.tensor("w").unwrap())[33], 33);
}

#[test]
fn opens_every_split_part() {
    let dir = tempfile::tempdir().unwrap();
    let first = GgufWriter::default()
        .kv("general.architecture", str_value("qwen35"))
        .kv("split.no", MetaValue::U16(0))
        .kv("split.count", MetaValue::U16(2))
        .tensor("a", &[2], GgmlType::F32, vec![7; 8]);
    let second = GgufWriter::default()
        .kv("split.no", MetaValue::U16(1))
        .kv("split.count", MetaValue::U16(2))
        .tensor("b", &[4], GgmlType::F16, vec![9; 8]);
    write(dir.path(), "m-00001-of-00002.gguf", &first.to_bytes());
    let second_path = write(dir.path(), "m-00002-of-00002.gguf", &second.to_bytes());

    let m = GgufModel::open(&second_path).unwrap();
    assert_eq!(m.paths().len(), 2);
    assert_eq!(m.architecture().unwrap(), "qwen35");
    assert_eq!(m.get_u64("split.no").unwrap(), 0);
    let b = m.tensor("b").unwrap();
    assert_eq!(b.file_index(), 1);
    assert_eq!(m.data(b), &[9; 8]);
    assert_eq!(m.data(m.tensor("a").unwrap()), &[7; 8]);
}

#[test]
fn missing_split_part_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(
        dir.path(),
        "m-00001-of-00002.gguf",
        &GgufWriter::default().to_bytes(),
    );
    let err = format!("{:#}", GgufModel::open(&path).err().unwrap());
    assert!(err.contains("m-00002-of-00002.gguf"), "{err}");
}

fn open_error(bytes: &[u8]) -> String {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "bad.gguf", bytes);
    format!("{:#}", GgufModel::open(&path).err().unwrap())
}

#[test]
fn rejects_bad_magic() {
    let mut bytes = sample_writer().to_bytes();
    bytes[0] = b'X';
    assert!(open_error(&bytes).contains("bad magic"));
}

#[test]
fn rejects_truncated_header() {
    let bytes = sample_writer().to_bytes();
    assert!(open_error(&bytes[..40]).contains("truncated"));
    assert!(open_error(&[]).contains("empty"));
}

#[test]
fn rejects_unknown_tensor_type() {
    let name = "tensor_with_bad_type";
    let mut bytes = GgufWriter::default()
        .tensor(name, &[3], GgmlType::F32, vec![0; 12])
        .to_bytes();
    let type_pos = find_tensor_type_pos(&bytes, name);
    bytes[type_pos..type_pos + 4].copy_from_slice(&99u32.to_le_bytes());
    assert!(open_error(&bytes).contains("unknown tensor type id 99"));
}

/// Position of the type id of the tensor info named `name` (1-d tensor).
fn find_tensor_type_pos(bytes: &[u8], name: &str) -> usize {
    let mut needle = (name.len() as u64).to_le_bytes().to_vec();
    needle.extend_from_slice(name.as_bytes());
    let start = bytes
        .windows(needle.len())
        .rposition(|w| w == needle.as_slice())
        .unwrap();
    // name, n_dims (u32), one dim (u64)
    start + needle.len() + 4 + 8
}

#[test]
fn rejects_tensor_out_of_bounds() {
    let bytes = sample_writer().to_bytes();
    let err = open_error(&bytes[..bytes.len() - 40]);
    assert!(err.contains("out of file bounds"), "{err}");
}

#[test]
fn patch_replaces_tensors_of_the_same_shape() {
    let dir = tempfile::tempdir().unwrap();
    let base = GgufWriter::default()
        .kv("general.architecture", str_value("qwen35"))
        .tensor("a", &[2], GgmlType::F32, vec![7; 8])
        .tensor("b", &[4], GgmlType::F16, vec![9; 8]);
    let base_path = write(dir.path(), "base.gguf", &base.to_bytes());
    let patch_path = write(dir.path(), "patch.gguf", &GgufWriter::default().tensor("b", &[4], GgmlType::F32, vec![3; 16]).to_bytes());
    let wrong_path = write(dir.path(), "wrong.gguf", &GgufWriter::default().tensor("b", &[8], GgmlType::F16, vec![3; 16]).to_bytes());
    let unknown_path = write(dir.path(), "unknown.gguf", &GgufWriter::default().tensor("c", &[2], GgmlType::F32, vec![3; 8]).to_bytes());

    let mut m = GgufModel::open(&base_path).unwrap();
    assert_eq!(m.apply_patch(&patch_path).unwrap(), 1);
    let b = m.tensor("b").unwrap();
    assert_eq!(b.ty, GgmlType::F32);
    assert_eq!(m.data(b), &[3; 16]);
    assert_eq!(m.data(m.tensor("a").unwrap()), &[7; 8]);
    assert_eq!(m.architecture().unwrap(), "qwen35");
    assert!(m.apply_patch(&wrong_path).is_err(), "shape mismatch");
    assert!(m.apply_patch(&unknown_path).is_err(), "unknown tensor");
}
