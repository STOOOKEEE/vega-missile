//! GGUF metadata values and their typed conversions.

use anyhow::{bail, Context, Result};

use crate::byte_reader::ByteReader;

/// Maximum nesting depth of metadata arrays (guards against malicious files).
const MAX_ARRAY_DEPTH: usize = 8;

/// A GGUF metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

/// GGUF value type ids (`gguf_type`).
mod type_id {
    pub const U8: u32 = 0;
    pub const I8: u32 = 1;
    pub const U16: u32 = 2;
    pub const I16: u32 = 3;
    pub const U32: u32 = 4;
    pub const I32: u32 = 5;
    pub const F32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const U64: u32 = 10;
    pub const I64: u32 = 11;
    pub const F64: u32 = 12;
}

impl MetaValue {
    /// Reads a value of GGUF type `ty`.
    pub(crate) fn read(r: &mut ByteReader<'_>, ty: u32) -> Result<Self> {
        Self::read_nested(r, ty, 0)
    }

    fn read_nested(r: &mut ByteReader<'_>, ty: u32, depth: usize) -> Result<Self> {
        Ok(match ty {
            type_id::U8 => Self::U8(r.u8()?),
            type_id::I8 => Self::I8(r.i8()?),
            type_id::U16 => Self::U16(r.u16()?),
            type_id::I16 => Self::I16(r.i16()?),
            type_id::U32 => Self::U32(r.u32()?),
            type_id::I32 => Self::I32(r.i32()?),
            type_id::U64 => Self::U64(r.u64()?),
            type_id::I64 => Self::I64(r.i64()?),
            type_id::F32 => Self::F32(r.f32()?),
            type_id::F64 => Self::F64(r.f64()?),
            type_id::BOOL => Self::Bool(read_bool(r)?),
            type_id::STRING => Self::Str(r.string()?),
            type_id::ARRAY => Self::Array(read_array(r, depth)?),
            other => bail!(
                "unknown metadata value type {other} at offset {}",
                r.position()
            ),
        })
    }

    /// Non-negative integer value (any integer type).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Signed integer value (any integer type that fits in i64).
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(v.into()),
            Self::I16(v) => Some(v.into()),
            Self::I32(v) => Some(v.into()),
            Self::I64(v) => Some(v),
            _ => self.as_u64().and_then(|v| i64::try_from(v).ok()),
        }
    }

    /// Floating-point value (F32, or F64 narrowed to f32).
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }
}

fn read_bool(r: &mut ByteReader<'_>) -> Result<bool> {
    let at = r.position();
    match r.u8()? {
        0 => Ok(false),
        1 => Ok(true),
        other => bail!("invalid bool value {other} at offset {at}"),
    }
}

fn read_array(r: &mut ByteReader<'_>, depth: usize) -> Result<Vec<MetaValue>> {
    if depth >= MAX_ARRAY_DEPTH {
        bail!("metadata arrays nested deeper than {MAX_ARRAY_DEPTH} levels");
    }
    let elem_ty = r.u32()?;
    let count = r.size()?;
    // Every element takes at least one byte: cap the allocation by what is left.
    let mut items = Vec::with_capacity(count.min(r.remaining()));
    for index in 0..count {
        let item = MetaValue::read_nested(r, elem_ty, depth + 1)
            .with_context(|| format!("array element {index}/{count}"))?;
        items.push(item);
    }
    Ok(items)
}
