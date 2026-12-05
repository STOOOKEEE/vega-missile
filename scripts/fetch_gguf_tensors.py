"""Fetch some tensors of a remote GGUF with HTTP range requests, without downloading the file.

    compare URL LOCAL.gguf REGEX   which matching tensors differ from the local model (same type)
    fetch   URL OUT.gguf REGEX     write the matching tensors to a patch file for `--patch`

A patch file holds only tensors: `missile ... --patch OUT.gguf` replaces the model's tensors of the
same name (e.g. the projections an ablation modified) and keeps everything else.

    PYTHONPATH=$REFS/ggml-org_llama.cpp/gguf-py $REFS/pyref/.venv/bin/python scripts/fetch_gguf_tensors.py \
        fetch https://huggingface.co/ORG/REPO/resolve/main/model.gguf patch.gguf 'blk\\.\\d+\\.ffn_down'
"""
import http.client
import re
import struct
import sys
import urllib.request
from pathlib import Path

import gguf
import numpy as np

HEADER_CHUNK = 32 << 20
# A stalled connection is dropped after this many seconds and the range is fetched again.
READ_TIMEOUT_S = 60
RETRIES = 5
DEFAULT_ALIGNMENT = 32
GGUF_MAGIC = 0x46554747
# GGUF metadata value types: fixed-size scalars, then string (8) and array (9).
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


def fetch_range(url: str, start: int, length: int, up_to: bool = False) -> bytes:
    """`length` bytes from `start`; with `up_to`, fewer when the file ends before."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(request, timeout=READ_TIMEOUT_S) as response:
                data = response.read()
            break
        except (OSError, http.client.HTTPException) as e:
            if attempt == RETRIES:
                raise
            print(f"range {start}+{length}: {e}, retry {attempt}/{RETRIES - 1}", file=sys.stderr)
    if len(data) != length and not (up_to and len(data) < length):
        raise RuntimeError(f"range {start}+{length}: got {len(data)} bytes")
    return data


class Header:
    """Tensor infos of a GGUF read from its first bytes (grown until the infos fit)."""

    def __init__(self, url: str):
        size = HEADER_CHUNK
        while True:
            self.data = fetch_range(url, 0, size, up_to=True)
            try:
                self.parse()
                return
            except struct.error:
                if len(self.data) < size:
                    raise
                size *= 2

    def take(self, fmt: str):
        value = struct.unpack_from("<" + fmt, self.data, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return value

    def string(self) -> str:
        n = self.take("Q")
        if self.pos + n > len(self.data):
            raise struct.error("string past the fetched bytes")
        self.pos += n
        return self.data[self.pos - n:self.pos].decode()

    def value(self, ty: int):
        if ty in SCALARS:
            return self.take(SCALARS[ty])
        if ty == STRING:
            return self.string()
        if ty == ARRAY:
            item, n = self.take("I"), self.take("Q")
            return [self.value(item) for _ in range(n)]
        raise ValueError(f"metadata type {ty}")

    def parse(self) -> None:
        self.pos = 0
        if self.take("I") != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        _version, n_tensors, n_kv = self.take("I"), self.take("Q"), self.take("Q")
        meta = {}
        for _ in range(n_kv):
            key = self.string()
            meta[key] = self.value(self.take("I"))
        self.tensors = []
        for _ in range(n_tensors):
            name = self.string()
            dims = [self.take("Q") for _ in range(self.take("I"))]
            ty, offset = self.take("I"), self.take("Q")
            self.tensors.append((name, dims, gguf.GGMLQuantizationType(ty), offset))
        alignment = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
        self.data_start = (self.pos + alignment - 1) // alignment * alignment
        self.architecture = meta.get("general.architecture")


def n_bytes(dims: list[int], ty: gguf.GGMLQuantizationType) -> int:
    block, type_size = gguf.GGML_QUANT_SIZES[ty]
    return int(np.prod(dims)) // block * type_size


def byte_shape(dims: list[int], ty: gguf.GGMLQuantizationType) -> tuple[int, ...]:
    """numpy shape of the raw data: outer dimensions first, the row as bytes last."""
    return (*reversed(dims[1:]), n_bytes(dims[:1], ty))


def matching(header: Header, pattern: str):
    rx = re.compile(pattern)
    found = [t for t in header.tensors if rx.search(t[0])]
    if not found:
        sys.exit(f"no tensor matches {pattern}")
    return found


def compare(url: str, local: Path, pattern: str) -> None:
    header = Header(url)
    parts = sorted(local.parent.glob(re.sub(r"-\d{5}-of-(\d{5})", r"-*-of-\1", local.name)))
    local_tensors = {t.name: t for part in parts for t in gguf.GGUFReader(part).tensors}
    for name, dims, ty, offset in matching(header, pattern):
        mine = local_tensors[name]
        if mine.tensor_type != ty:
            print(f"{name}: type {ty.name} vs local {mine.tensor_type.name}, not comparable")
            continue
        remote = fetch_range(url, header.data_start + offset, n_bytes(dims, ty))
        same = remote == bytes(np.ascontiguousarray(mine.data).view(np.uint8).reshape(-1))
        print(f"{name}: {'identical' if same else 'DIFFERENT'}")


def architecture(url: str, header: Header) -> str:
    """Split parts after the first carry no metadata: read it from part 1."""
    if header.architecture is not None:
        return header.architecture
    first = re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-00001-of-\1.gguf", url)
    if first == url:
        sys.exit("no general.architecture in the file")
    return Header(first).architecture


def fetch(url: str, out: Path, pattern: str) -> None:
    header = Header(url)
    tensors = matching(header, pattern)
    writer = gguf.GGUFWriter(out, architecture(url, header))
    for name, dims, ty, _ in tensors:
        writer.add_tensor_info(name, byte_shape(dims, ty), np.dtype(np.uint8), n_bytes(dims, ty), ty)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    total = 0
    for name, dims, ty, offset in tensors:
        size = n_bytes(dims, ty)
        data = np.frombuffer(fetch_range(url, header.data_start + offset, size), dtype=np.uint8)
        writer.write_tensor_data(data.reshape(byte_shape(dims, ty)))
        total += size
        print(f"{name} {ty.name} {size >> 20} MiB", flush=True)
    writer.close()
    print(f"wrote {len(tensors)} tensors ({total >> 20} MiB) to {out}")


def main() -> None:
    if len(sys.argv) != 5 or sys.argv[1] not in ("compare", "fetch"):
        sys.exit(__doc__)
    command, url, path, pattern = sys.argv[1:]
    (compare if command == "compare" else fetch)(url, Path(path), pattern)


if __name__ == "__main__":
    main()
