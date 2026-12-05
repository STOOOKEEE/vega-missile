//! Minimal safetensors reader: the JSON header, then F32 / BF16 tensors converted to f32.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

/// Bytes of the little-endian header length that opens the file.
const HEADER_LEN_BYTES: usize = 8;
/// A BF16 value is the upper half of the f32 with the same bits.
const BF16_SHIFT: u32 = 16;

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    begin: usize,
    end: usize,
}

pub struct SafeTensors {
    data: Vec<u8>,
    data_start: usize,
    entries: HashMap<String, Entry>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        ensure!(data.len() >= HEADER_LEN_BYTES, "{}: not a safetensors file", path.display());
        let mut len_bytes = [0u8; HEADER_LEN_BYTES];
        len_bytes.copy_from_slice(&data[..HEADER_LEN_BYTES]);
        let header_len = usize::try_from(u64::from_le_bytes(len_bytes)).context("header length")?;
        let data_start = HEADER_LEN_BYTES.checked_add(header_len).filter(|&end| end <= data.len()).context("header past the end of the file")?;
        let header: Value = serde_json::from_slice(&data[HEADER_LEN_BYTES..data_start]).context("safetensors header")?;
        let Value::Object(map) = header else { bail!("safetensors header is not an object") };
        let mut entries = HashMap::new();
        for (name, info) in map {
            if name == "__metadata__" {
                continue;
            }
            entries.insert(name.clone(), parse_entry(&info).with_context(|| format!("tensor {name}"))?);
        }
        for (name, e) in &entries {
            ensure!(e.begin <= e.end && data_start + e.end <= data.len(), "tensor {name}: data past the end of the file");
        }
        Ok(Self { data, data_start, entries })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// The tensor `name` in f32 with its shape.
    pub fn tensor(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let e = self.entries.get(name).with_context(|| format!("missing tensor {name}"))?;
        let bytes = &self.data[self.data_start + e.begin..self.data_start + e.end];
        let count: usize = e.shape.iter().product();
        let values: Vec<f32> = match e.dtype.as_str() {
            "F32" => bytes.as_chunks::<{ size_of::<f32>() }>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
            "BF16" => bytes.as_chunks::<{ size_of::<u16>() }>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << BF16_SHIFT)).collect(),
            other => bail!("tensor {name}: dtype {other} not supported"),
        };
        ensure!(values.len() == count, "tensor {name}: {} values for shape {:?}", values.len(), e.shape);
        Ok((values, e.shape.clone()))
    }

    /// The tensor `name` in f32, checked against `shape`.
    pub fn tensor_shaped(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (values, got) = self.tensor(name)?;
        ensure!(got == shape, "tensor {name}: shape {got:?}, expected {shape:?}");
        Ok(values)
    }
}

fn parse_entry(info: &Value) -> Result<Entry> {
    let dtype = info.get("dtype").and_then(Value::as_str).context("dtype")?.to_string();
    let shape = info
        .get("shape")
        .and_then(Value::as_array)
        .context("shape")?
        .iter()
        .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()).context("shape dimension"))
        .collect::<Result<Vec<_>>>()?;
    let offsets = info.get("data_offsets").and_then(Value::as_array).context("data_offsets")?;
    ensure!(offsets.len() == 2, "data_offsets has {} values", offsets.len());
    let offset = |i: usize| offsets[i].as_u64().and_then(|v| usize::try_from(v).ok()).context("data offset");
    Ok(Entry { dtype, shape, begin: offset(0)?, end: offset(1)? })
}
