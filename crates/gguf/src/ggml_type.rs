//! ggml tensor element types (ids and block layouts as in ggml).

use std::fmt;

/// Elements per super-block of the k-quants and most i-quants.
const QK_K: usize = 256;
/// Elements per block of the legacy quants, IQ4_NL and MXFP4.
const QK_LEGACY: usize = 32;
/// Size of an fp16 scale in bytes.
const F16_BYTES: usize = 2;

/// ggml tensor type. Discriminants are the ggml type ids.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
}

impl GgmlType {
    /// Every known type, in id order.
    pub const ALL: [GgmlType; 32] = [
        Self::F32,
        Self::F16,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q5_0,
        Self::Q5_1,
        Self::Q8_0,
        Self::Q8_1,
        Self::Q2_K,
        Self::Q3_K,
        Self::Q4_K,
        Self::Q5_K,
        Self::Q6_K,
        Self::Q8_K,
        Self::IQ2_XXS,
        Self::IQ2_XS,
        Self::IQ3_XXS,
        Self::IQ1_S,
        Self::IQ4_NL,
        Self::IQ3_S,
        Self::IQ2_S,
        Self::IQ4_XS,
        Self::I8,
        Self::I16,
        Self::I32,
        Self::I64,
        Self::F64,
        Self::IQ1_M,
        Self::BF16,
        Self::TQ1_0,
        Self::TQ2_0,
        Self::MXFP4,
    ];

    /// Type for a ggml type id, `None` for unknown or removed ids.
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|ty| ty.id() == id)
    }

    /// ggml type id.
    pub fn id(self) -> u32 {
        self as u32
    }

    /// Elements per block (1 for plain scalar types).
    pub fn block_len(self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::F64
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4_NL
            | Self::MXFP4 => QK_LEGACY,
            _ => QK_K,
        }
    }

    /// Bytes per block (same table as gguf-py `GGML_QUANT_SIZES`).
    pub fn block_bytes(self) -> usize {
        const H: usize = F16_BYTES;
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 => 1,
            Self::Q4_0 | Self::IQ4_NL => H + QK_LEGACY / 2,
            Self::Q4_1 => 2 * H + QK_LEGACY / 2,
            Self::Q5_0 => H + 4 + QK_LEGACY / 2,
            Self::Q5_1 => 2 * H + 4 + QK_LEGACY / 2,
            Self::Q8_0 => H + QK_LEGACY,
            Self::Q8_1 => 2 * H + QK_LEGACY,
            Self::MXFP4 => 1 + QK_LEGACY / 2,
            Self::Q2_K => 2 * H + QK_K / 16 + QK_K / 4,
            Self::Q3_K => H + QK_K / 4 + QK_K / 8 + 12,
            Self::Q4_K => 2 * H + QK_K / 2 + 12,
            Self::Q5_K => 2 * H + QK_K / 2 + QK_K / 8 + 12,
            Self::Q6_K => H + QK_K / 2 + QK_K / 4 + QK_K / 16,
            Self::Q8_K => 4 + QK_K + QK_K / 8,
            Self::IQ2_XXS => H + QK_K / 4,
            Self::IQ2_XS => H + QK_K / 4 + QK_K / 32,
            Self::IQ3_XXS => H + QK_K / 4 + QK_K / 8,
            Self::IQ1_S => H + QK_K / 8 + QK_K / 16,
            Self::IQ3_S => H + QK_K / 4 + QK_K / 8 + QK_K / 32 + 4,
            Self::IQ2_S => H + QK_K / 4 + QK_K / 16,
            Self::IQ4_XS => 2 * H + QK_K / 2 + QK_K / 64,
            Self::IQ1_M => QK_K / 8 + QK_K / 16 + QK_K / 32,
            Self::TQ1_0 => H + 4 * 13,
            Self::TQ2_0 => H + QK_K / 4,
        }
    }

    /// Bytes of a row of `n` elements.
    ///
    /// # Panics
    /// If `n` is not a multiple of [`Self::block_len`].
    pub fn row_bytes(self, n: usize) -> usize {
        let block_len = self.block_len();
        assert!(
            n.is_multiple_of(block_len),
            "{self}: row length {n} is not a multiple of the block length {block_len}"
        );
        n / block_len * self.block_bytes()
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip() {
        for ty in GgmlType::ALL {
            assert_eq!(GgmlType::from_id(ty.id()), Some(ty));
        }
        assert_eq!(GgmlType::from_id(4), None);
        assert_eq!(GgmlType::from_id(1000), None);
    }

    #[test]
    fn block_sizes_match_ggml() {
        assert_eq!(GgmlType::Q8_0.block_bytes(), 34);
        assert_eq!(GgmlType::Q4_K.block_bytes(), 144);
        assert_eq!(GgmlType::Q5_K.block_bytes(), 176);
        assert_eq!(GgmlType::Q6_K.block_bytes(), 210);
        assert_eq!(GgmlType::IQ4_XS.block_bytes(), 136);
        assert_eq!(GgmlType::MXFP4.block_bytes(), 17);
        assert_eq!(GgmlType::Q8_0.row_bytes(64), 68);
        assert_eq!(GgmlType::BF16.row_bytes(3), 6);
    }

    #[test]
    #[should_panic(expected = "not a multiple")]
    fn row_bytes_rejects_partial_blocks() {
        GgmlType::Q4_K.row_bytes(100);
    }
}
