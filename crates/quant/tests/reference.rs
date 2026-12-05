//! Compares missile-quant with gguf-py on fixtures from `gen_reference.py`.

use std::path::PathBuf;

use missile_quant::{dequantize, dot, matvec, quantize_q8_0, supported, GgmlType};

const FIXTURE_TYPES: [GgmlType; 16] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
    GgmlType::MXFP4,
];
/// Row length used to split fixtures into a matrix (multiple of 256).
const ROW_LEN: usize = 1024;
const DOT_RELATIVE_TOLERANCE: f64 = 1e-5;

struct Fixture {
    raw: Vec<u8>,
    dequantized: Vec<f32>,
    source: Option<Vec<f32>>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        out
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn f32s(&mut self, n: usize) -> Vec<f32> {
        self.take(4 * n)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }
}

fn load(ty: GgmlType) -> Fixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{ty}.bin"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut c = Cursor { bytes: &bytes, pos: 0 };
    assert_eq!(c.u32(), ty.id(), "{}", path.display());
    let n = c.u32() as usize;
    let raw_len = c.u32() as usize;
    let raw = c.take(raw_len).to_vec();
    let dequantized = c.f32s(n);
    let source = (c.u32() == 1).then(|| c.f32s(n));
    assert_eq!(c.pos, bytes.len(), "{}: trailing bytes", path.display());
    Fixture {
        raw,
        dequantized,
        source,
    }
}

/// Deterministic input vector in [-1, 1).
fn input(n: usize) -> Vec<f32> {
    let mut state = 0x9E37_79B9_u32;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

fn reference_dot(a: &[f32], x: &[f32]) -> (f64, f64) {
    let dot = a.iter().zip(x).map(|(&p, &q)| f64::from(p) * f64::from(q)).sum();
    let magnitude = a.iter().zip(x).map(|(&p, &q)| (f64::from(p) * f64::from(q)).abs()).sum();
    (dot, magnitude)
}

#[test]
fn dequantize_matches_gguf_py_bit_for_bit() {
    for ty in FIXTURE_TYPES {
        let f = load(ty);
        let mut out = vec![0f32; f.dequantized.len()];
        dequantize(ty, &f.raw, &mut out).unwrap();
        for (i, (got, want)) in out.iter().zip(&f.dequantized).enumerate() {
            let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(same, "{ty}[{i}]: got {got:e}, gguf-py {want:e}");
        }
    }
}

#[test]
fn dot_matches_f64_reference() {
    for ty in FIXTURE_TYPES {
        let f = load(ty);
        let x = input(f.dequantized.len());
        let got = f64::from(dot(ty, &f.raw, &x));
        let (want, magnitude) = reference_dot(&f.dequantized, &x);
        let error = (got - want).abs();
        assert!(
            error <= DOT_RELATIVE_TOLERANCE * magnitude,
            "{ty}: dot {got}, reference {want} (error {error}, magnitude {magnitude})"
        );
    }
}

#[test]
fn dot_handles_rows_shorter_than_a_chunk() {
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::F16] {
        let f = load(ty);
        let n = 3 * ty.block_len().max(32);
        let x = input(n);
        let got = f64::from(dot(ty, &f.raw[..ty.row_bytes(n)], &x));
        let (want, magnitude) = reference_dot(&f.dequantized[..n], &x);
        assert!((got - want).abs() <= DOT_RELATIVE_TOLERANCE * magnitude, "{ty}");
    }
}

#[test]
fn matvec_equals_row_dots() {
    for ty in FIXTURE_TYPES {
        let f = load(ty);
        let n_rows = f.dequantized.len() / ROW_LEN;
        let x = input(ROW_LEN);
        let mut y = vec![0f32; n_rows];
        matvec(ty, &f.raw, n_rows, &x, &mut y);
        let row_bytes = ty.row_bytes(ROW_LEN);
        for (r, &yr) in y.iter().enumerate() {
            let row = &f.raw[r * row_bytes..(r + 1) * row_bytes];
            assert_eq!(yr.to_bits(), dot(ty, row, &x).to_bits(), "{ty} row {r}");
        }
    }
}

#[test]
fn quantize_q8_0_matches_gguf_py() {
    let f = load(GgmlType::Q8_0);
    let source = f.source.expect("Q8_0 fixture is quantized from source data");
    let mut out = Vec::new();
    quantize_q8_0(&source, &mut out);
    assert_eq!(out, f.raw);
}

#[test]
fn supported_reflects_decoders() {
    for ty in FIXTURE_TYPES {
        assert!(supported(ty), "{ty}");
    }
    for ty in [GgmlType::IQ2_XXS, GgmlType::Q8_K, GgmlType::I32, GgmlType::TQ1_0] {
        assert!(!supported(ty), "{ty}");
        assert!(dequantize(ty, &[], &mut []).is_err());
    }
}

#[test]
fn dequantize_rejects_bad_sizes() {
    let f = load(GgmlType::Q4_K);
    let mut out = vec![0f32; 256];
    assert!(dequantize(GgmlType::Q4_K, &f.raw, &mut out).is_err());
    let mut partial = vec![0f32; 100];
    assert!(dequantize(GgmlType::Q4_K, &f.raw[..144], &mut partial).is_err());
}
