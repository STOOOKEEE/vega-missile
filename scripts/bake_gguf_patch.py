"""Bake a `--patch` file into a copy of a (split) GGUF, keeping every tensor's type.

    bake  BASE.gguf PATCH.gguf OUT.gguf   write the patched model (split bases: give part 1 of each)
    check BASE.gguf PATCH.gguf            only print the errors, write nothing

Engines without `--patch` (llama.cpp, llmx) then load the patched model as a plain GGUF, of the same
size and speed as the base. A patched tensor already in the base's type is copied as is; one in
another type is dequantized and requantized to the base's type by ggml's own quantizer, without an
importance matrix, as the base was made. Every part is copied, even one holding no patched tensor:
an engine that resolves a symlink would find the base's other parts beside it.

For each requantized tensor, the relative RMS error against the patch is printed beside the base's
own error against the patch. On a patch of the base's unmodified tensors at a higher precision (a
control), the two must match; on a real patch the second also holds the patch's change.

    PYTHONPATH=$LLAMA_CPP/gguf-py python3 scripts/bake_gguf_patch.py --libggml $LLAMA_CPP/build/bin/libggml-base.so \\
        bake Model-Q4_K_M-00001-of-00003.gguf patch.gguf Model-ablated-Q4_K_M-00001-of-00003.gguf
"""
import argparse
import ctypes
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np

# Rows one quantizer call takes; calls run in parallel (ctypes releases the GIL).
ROWS_PER_TASK = 4096
SPLIT_FIRST = re.compile(r"-00001-of-(\d{5})\.gguf$")


def split_parts(first: Path) -> list[Path]:
    """All parts of a split GGUF named like `name-00001-of-00003.gguf`, or the file alone."""
    match = SPLIT_FIRST.search(first.name)
    if match is None:
        return [first]
    count = int(match.group(1))
    return [first.with_name(first.name.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(1, count + 1)]


class Quantizer:
    """ggml's quantizer (`ggml_quantize_chunk` of libggml-base) over f32 rows."""

    def __init__(self, library: Path):
        self.lib = ctypes.CDLL(str(library))
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool

    def __call__(self, rows: np.ndarray, qtype: gguf.GGMLQuantizationType) -> np.ndarray:
        if self.lib.ggml_quantize_requires_imatrix(int(qtype)):
            sys.exit(f"{qtype.name} needs an importance matrix, which this tool does not take")
        n_rows, n_per_row = rows.shape
        block, type_size = gguf.GGML_QUANT_SIZES[qtype]
        if n_per_row % block:
            sys.exit(f"rows of {n_per_row} values do not split into {qtype.name} blocks of {block}")
        row_size = n_per_row // block * type_size
        src = np.ascontiguousarray(rows, dtype=np.float32)
        out = np.empty(n_rows * row_size, dtype=np.uint8)

        def quantize(first_row: int) -> None:
            count = min(ROWS_PER_TASK, n_rows - first_row)
            written = self.lib.ggml_quantize_chunk(
                int(qtype), src.ctypes.data, out.ctypes.data, first_row * n_per_row, count, n_per_row, None)
            if written != count * row_size:
                raise RuntimeError(f"ggml wrote {written} bytes for {count} rows of {row_size}")

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(quantize, range(0, n_rows, ROWS_PER_TASK)))
        return out


def raw_bytes(tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.data).view(np.uint8).reshape(-1)


def values(data: np.ndarray, qtype: gguf.GGMLQuantizationType, n_per_row: int) -> np.ndarray:
    return gguf.quants.dequantize(data, qtype).astype(np.float32).reshape(-1, n_per_row)


def relative_rms(a: np.ndarray, reference: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - reference) ** 2) / np.mean(reference ** 2)))


def baked_tensor(base, patched, quantize: Quantizer) -> np.ndarray:
    """The patch's tensor in the base's type, as the bytes the base holds for it."""
    if list(base.shape) != list(patched.shape):
        sys.exit(f"{base.name}: shape {list(patched.shape)} in the patch, {list(base.shape)} in the base")
    if patched.tensor_type == base.tensor_type:
        print(f"{base.name}: {base.tensor_type.name} copied", flush=True)
        return raw_bytes(patched)
    n_per_row = int(base.shape[0])
    target = values(raw_bytes(patched), patched.tensor_type, n_per_row)
    data = quantize(target, base.tensor_type)
    error = relative_rms(values(data, base.tensor_type, n_per_row), target)
    base_error = relative_rms(values(raw_bytes(base), base.tensor_type, n_per_row), target)
    print(f"{base.name}: {patched.tensor_type.name} -> {base.tensor_type.name}, "
          f"error {error:.4%} (base's own: {base_error:.4%})", flush=True)
    return data


def bake_part(base_path: Path, out_path: Path | None, patch: dict, quantize: Quantizer) -> int:
    """Patch one part; return how many tensors it held. `out_path` None only checks."""
    hits = [t for t in gguf.GGUFReader(base_path).tensors if t.name in patch]
    if out_path is None:
        for tensor in hits:
            baked_tensor(tensor, patch[tensor.name], quantize)
        return len(hits)
    shutil.copyfile(base_path, out_path)
    print(f"{out_path.name}: copied, {len(hits)} tensors to patch", flush=True)
    with open(out_path, "r+b") as out:
        for tensor in hits:
            data = baked_tensor(tensor, patch[tensor.name], quantize)
            if data.nbytes != tensor.n_bytes:
                sys.exit(f"{tensor.name}: {data.nbytes} bytes baked for {tensor.n_bytes} in the base")
            out.seek(tensor.data_offset)
            out.write(memoryview(data))
    return len(hits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--libggml", type=Path, required=True, help="libggml-base shared library of a llama.cpp build")
    parser.add_argument("command", choices=("bake", "check"))
    parser.add_argument("base", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if (args.command == "bake") != (args.out is not None):
        parser.error("bake takes OUT.gguf, check does not")

    patch = {t.name: t for t in gguf.GGUFReader(args.patch).tensors}
    base_parts = split_parts(args.base)
    out_parts = [None] * len(base_parts) if args.out is None else split_parts(args.out)
    if len(out_parts) != len(base_parts):
        sys.exit(f"the base has {len(base_parts)} parts, the output name {len(out_parts)}")
    for out_path in filter(None, out_parts):
        if out_path.exists():
            sys.exit(f"{out_path} exists")

    quantize = Quantizer(args.libggml)
    found = sum(bake_part(b, o, patch, quantize) for b, o in zip(base_parts, out_parts))
    if found != len(patch):
        sys.exit(f"{len(patch) - found} patch tensors are not in the base")
    print(f"{found} tensors baked" if args.out else f"{found} tensors checked")


if __name__ == "__main__":
    main()
