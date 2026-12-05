"""Generates reference fixtures for missile-quant from gguf-py.

Run from the workspace root:
    PYTHONPATH=../refs/ggml-org_llama.cpp/gguf-py ../refs/pyref/.venv/bin/python \
        crates/quant/tests/gen_reference.py

Fixture layout (little-endian), `fixtures/<TYPE>.bin`:
    u32 type id, u32 n_elements, u32 raw_len, raw bytes,
    f32[n_elements] gguf-py dequantization,
    u32 has_source, f32[n_elements] source data (if has_source).
The source is present when the raw bytes come from gguf-py quantization;
otherwise the raw blocks are random but valid (finite fp16 scales).
"""

from pathlib import Path

import numpy as np
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType as T
from gguf import quants

SEED = 1234
N_ELEMENTS = 4096
SCALE_RANGE = 0.05
FIXTURES = Path(__file__).parent / "fixtures"

TYPES = [
    T.F32, T.F16, T.BF16, T.Q8_0, T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1,
    T.Q2_K, T.Q3_K, T.Q4_K, T.Q5_K, T.Q6_K, T.IQ4_NL, T.IQ4_XS, T.MXFP4,
]

# Byte offsets of fp16 fields inside a block, for random raw blocks.
F16_FIELDS = {
    T.Q2_K: [80, 82],
    T.Q3_K: [108],
    T.Q4_K: [0, 2],
    T.Q5_K: [0, 2],
    T.Q6_K: [208],
    T.IQ4_NL: [0],
    T.IQ4_XS: [0],
}


def source_data(rng: np.random.Generator) -> np.ndarray:
    data = rng.standard_normal(N_ELEMENTS).astype(np.float32)
    data[::97] *= 8.0  # a few outliers
    data[:32] = 0.0  # one all-zero block
    return data


def random_blocks(qtype: T, rng: np.random.Generator) -> np.ndarray:
    block_len, block_bytes = GGML_QUANT_SIZES[qtype]
    n_blocks = N_ELEMENTS // block_len
    blocks = rng.integers(0, 256, size=(n_blocks, block_bytes), dtype=np.uint8)
    for offset in F16_FIELDS[qtype]:
        scales = rng.uniform(-SCALE_RANGE, SCALE_RANGE, n_blocks).astype(np.float16)
        scales[0] = 0.0
        blocks[:, offset:offset + 2] = scales.view(np.uint8).reshape(n_blocks, 2)
    return blocks.reshape(-1)


def build(qtype: T, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray | None]:
    """Raw bytes and, if produced by gguf-py quantization, the source data."""
    data = source_data(rng)
    try:
        raw = quants.quantize(data, qtype)
    except NotImplementedError:
        return random_blocks(qtype, rng), None
    return np.ascontiguousarray(raw).view(np.uint8).reshape(-1), data


def write_fixture(qtype: T, raw: np.ndarray, source: np.ndarray | None) -> None:
    dequant = quants.dequantize(raw, qtype).astype(np.float32).reshape(-1)
    assert dequant.size == N_ELEMENTS
    header = np.array([qtype.value, N_ELEMENTS, raw.size], dtype="<u4")
    parts = [header.tobytes(), raw.tobytes(), dequant.astype("<f4").tobytes()]
    parts.append(np.array([source is not None], dtype="<u4").tobytes())
    if source is not None:
        parts.append(source.astype("<f4").tobytes())
    (FIXTURES / f"{qtype.name}.bin").write_bytes(b"".join(parts))


def main() -> None:
    FIXTURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    for qtype in TYPES:
        raw, source = build(qtype, rng)
        write_fixture(qtype, raw, source)
        kind = "quantized" if source is not None else "random blocks"
        print(f"{qtype.name}: {raw.size} bytes ({kind})")


if __name__ == "__main__":
    main()
