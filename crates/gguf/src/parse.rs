//! Parsing of one GGUF file: header, metadata, tensor infos, data offset.

use anyhow::{bail, ensure, Context, Result};

use crate::byte_reader::ByteReader;
use crate::ggml_type::GgmlType;
use crate::meta::MetaValue;
use crate::tensor::TensorInfo;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const SUPPORTED_VERSIONS: [u32; 2] = [2, 3];
/// Default data alignment when `general.alignment` is absent.
pub(crate) const DEFAULT_ALIGNMENT: u64 = 32;
pub(crate) const ALIGNMENT_KEY: &str = "general.alignment";
/// GGML_MAX_DIMS.
const MAX_DIMS: u32 = 4;

/// Content of one GGUF file.
pub(crate) struct ParsedFile {
    /// Metadata in file order.
    pub(crate) metadata: Vec<(String, MetaValue)>,
    pub(crate) tensors: Vec<TensorInfo>,
}

/// Parses `bytes` (the whole file); tensors are tagged with `file_index`.
pub(crate) fn parse_file(bytes: &[u8], file_index: usize) -> Result<ParsedFile> {
    let mut r = ByteReader::new(bytes);
    read_header_magic(&mut r)?;
    let n_tensors = r.size().context("reading tensor count")?;
    let n_kv = r.size().context("reading metadata count")?;

    let metadata = read_metadata(&mut r, n_kv)?;
    let alignment = alignment(&metadata)?;
    let raw = read_tensor_infos(&mut r, n_tensors)?;
    let data_start = align_up(r.position() as u64, alignment);

    let tensors = raw
        .into_iter()
        .map(|t| locate_tensor(t, data_start, alignment, bytes.len() as u64, file_index))
        .collect::<Result<Vec<_>>>()?;
    Ok(ParsedFile { metadata, tensors })
}

fn read_header_magic(r: &mut ByteReader<'_>) -> Result<()> {
    let magic = r.take(GGUF_MAGIC.len()).context("reading magic")?;
    if magic != GGUF_MAGIC {
        bail!("bad magic {magic:02x?}: not a GGUF file (expected \"GGUF\")");
    }
    let version = r.u32().context("reading version")?;
    ensure!(
        SUPPORTED_VERSIONS.contains(&version),
        "unsupported GGUF version {version} (supported: {SUPPORTED_VERSIONS:?})"
    );
    Ok(())
}

fn read_metadata(r: &mut ByteReader<'_>, n_kv: usize) -> Result<Vec<(String, MetaValue)>> {
    let mut metadata: Vec<(String, MetaValue)> = Vec::with_capacity(n_kv.min(r.remaining()));
    for index in 0..n_kv {
        let key = r
            .string()
            .with_context(|| format!("reading key of metadata entry {index}"))?;
        let ty = r.u32().with_context(|| format!("reading type of {key}"))?;
        let value = MetaValue::read(r, ty).with_context(|| format!("reading value of {key}"))?;
        ensure!(
            metadata.iter().all(|(k, _)| *k != key),
            "duplicate metadata key {key}"
        );
        metadata.push((key, value));
    }
    Ok(metadata)
}

fn alignment(metadata: &[(String, MetaValue)]) -> Result<u64> {
    let Some((_, value)) = metadata.iter().find(|(k, _)| k == ALIGNMENT_KEY) else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let alignment = value
        .as_u64()
        .with_context(|| format!("{ALIGNMENT_KEY} is not an integer: {value:?}"))?;
    ensure!(
        alignment.is_power_of_two(),
        "{ALIGNMENT_KEY} = {alignment} is not a power of two"
    );
    Ok(alignment)
}

/// Tensor info as stored in the file (offset relative to the data section).
struct RawTensorInfo {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    relative_offset: u64,
}

fn read_tensor_infos(r: &mut ByteReader<'_>, n_tensors: usize) -> Result<Vec<RawTensorInfo>> {
    let mut tensors = Vec::with_capacity(n_tensors.min(r.remaining()));
    for index in 0..n_tensors {
        let tensor =
            read_tensor_info(r).with_context(|| format!("reading tensor info {index}"))?;
        tensors.push(tensor);
    }
    Ok(tensors)
}

fn read_tensor_info(r: &mut ByteReader<'_>) -> Result<RawTensorInfo> {
    let name = r.string()?;
    let n_dims = r.u32()?;
    ensure!(
        n_dims <= MAX_DIMS,
        "tensor {name} has {n_dims} dimensions (max {MAX_DIMS})"
    );
    let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
    let type_id = r.u32()?;
    let ty = GgmlType::from_id(type_id)
        .with_context(|| format!("unknown tensor type id {type_id} for tensor {name}"))?;
    let relative_offset = r.u64()?;
    Ok(RawTensorInfo {
        name,
        dims,
        ty,
        relative_offset,
    })
}

fn locate_tensor(
    raw: RawTensorInfo,
    data_start: u64,
    alignment: u64,
    file_len: u64,
    file_index: usize,
) -> Result<TensorInfo> {
    let name = &raw.name;
    ensure!(
        raw.relative_offset.is_multiple_of(alignment),
        "tensor {name}: offset {} is not aligned to {alignment}",
        raw.relative_offset
    );
    let n_bytes = checked_n_bytes(&raw)?;
    let start = data_start
        .checked_add(raw.relative_offset)
        .with_context(|| format!("tensor {name}: offset overflow"))?;
    let end = start
        .checked_add(n_bytes)
        .with_context(|| format!("tensor {name}: size overflow"))?;
    ensure!(
        end <= file_len,
        "tensor {name} out of file bounds: bytes {start}..{end} but file is {file_len} bytes"
    );
    Ok(TensorInfo {
        name: raw.name,
        dims: raw.dims,
        ty: raw.ty,
        file: file_index,
        offset: usize::try_from(start)?,
    })
}

/// Byte size of a tensor, validating the shape against the block size.
fn checked_n_bytes(raw: &RawTensorInfo) -> Result<u64> {
    let name = &raw.name;
    let row_len = raw.dims.first().copied().unwrap_or(1);
    let block_len = raw.ty.block_len() as u64;
    ensure!(
        row_len.is_multiple_of(block_len),
        "tensor {name}: row length {row_len} is not a multiple of the {} block length {block_len}",
        raw.ty
    );
    let n_rows = raw
        .dims
        .iter()
        .skip(1)
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .with_context(|| format!("tensor {name}: element count overflow"))?;
    (row_len / block_len)
        .checked_mul(raw.ty.block_bytes() as u64)
        .and_then(|row_bytes| row_bytes.checked_mul(n_rows))
        .with_context(|| format!("tensor {name}: size overflow"))
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}
