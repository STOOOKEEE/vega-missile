"""Copy a GGUF keeping only the first rows of `token_embd` and `output` (small vocabulary).

The emulated GPU tests run every kernel on the CPU, where a 248K-row output projection takes
minutes; the same model with a 4096-token vocabulary keeps every code path. Tokenizer metadata
is dropped (the engine tests feed token ids directly).

    PYTHONPATH=$REFS/ggml-org_llama.cpp/gguf-py $REFS/pyref/.venv/bin/python scripts/shrink_vocab.py IN OUT [ROWS]
"""
import sys

import gguf

DEFAULT_ROWS = 4096
VOCAB_TENSORS = ("token_embd.weight", "output.weight")


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    rows = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_ROWS
    reader = gguf.GGUFReader(src)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(dst, arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith(("GGUF.", "tokenizer.")):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    tensors = []
    for t in reader.tensors:
        data = t.data[:rows] if t.name in VOCAB_TENSORS else t.data
        tensors.append((t, data))
        writer.add_tensor_info(t.name, data.shape, data.dtype, data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t, data in tensors:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    print(f"wrote {dst} with {rows} vocabulary rows")


if __name__ == "__main__":
    main()
