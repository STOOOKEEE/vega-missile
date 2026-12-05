"""Random MTP head (`blk.{n_layer}.*`) for the tiny Qwen4 of make_tiny_qwen4.py.

HF transformers does not implement the Qwen4 MTP block, so there is no HF reference: this file
only lets the GPU engine's MTP path be checked against the CPU reference (`qwen4::mtp`), whose
logic is validated on the real model by its draft acceptance rate.

    PYTHONPATH=$REFS/ggml-org_llama.cpp/gguf-py $REFS/pyref/.venv/bin/python scripts/make_tiny_qwen4_mtp.py
"""
import json
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "tiny-qwen4"
SEED = 4321
WEIGHT_STD = 0.08
GAIN_STD = 0.2


def main() -> None:
    cfg = json.loads((OUT / "hf" / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    n_layer = text["num_hidden_layers"]
    e = text["hidden_size"]
    hc = text["hc_count"]
    low = text["hc_lowrank"]
    heads, kv, d = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    idx_heads, idx_dim = text["indexer_n_heads"], text["indexer_head_dim"]
    n_exp, f, f_sh = text["num_experts"], text["moe_intermediate_size"], text["shared_expert_intermediate_size"]
    rng = np.random.default_rng(SEED)

    def w(*shape):
        return (rng.standard_normal(shape) * WEIGHT_STD).astype(np.float32)

    def gain(n):
        return (1.0 + rng.standard_normal(n) * GAIN_STD).astype(np.float32)

    p = f"blk.{n_layer}"
    tensors = {
        f"{p}.nextn.eh_proj.weight": w(e, 2 * e),
        f"{p}.nextn.enorm.weight": gain(e),
        f"{p}.nextn.hnorm.weight": gain(hc * e),
        f"{p}.nextn.hc_head_norm.weight": gain(hc * e),
        f"{p}.nextn.hc_head_down.weight": w(low, hc * e),
        f"{p}.nextn.hc_head_up.weight": w(hc * e, low),
        f"{p}.attn_q.weight": w(2 * heads * d, e),
        f"{p}.attn_k.weight": w(kv * d, e),
        f"{p}.attn_v.weight": w(kv * d, e),
        f"{p}.attn_output.weight": w(e, heads * d),
        f"{p}.attn_q_norm.weight": gain(d),
        f"{p}.attn_k_norm.weight": gain(d),
        f"{p}.indexer.q_proj.weight": w(idx_heads * idx_dim, e),
        f"{p}.indexer.k_proj.weight": w(idx_dim, e),
        f"{p}.indexer.q_norm.weight": gain(idx_dim),
        f"{p}.indexer.k_norm.weight": gain(idx_dim),
        f"{p}.ffn_gate_inp.weight": w(n_exp, e),
        f"{p}.ffn_gate_exps.weight": w(n_exp, f, e),
        f"{p}.ffn_up_exps.weight": w(n_exp, f, e),
        f"{p}.ffn_down_exps.weight": w(n_exp, e, f),
        f"{p}.ffn_gate_shexp.weight": w(f_sh, e),
        f"{p}.ffn_up_shexp.weight": w(f_sh, e),
        f"{p}.ffn_down_shexp.weight": w(e, f_sh),
        f"{p}.ffn_gate_inp_shexp.weight": w(e),
    }
    for part in ("attn", "ffn"):
        tensors[f"{p}.hc_{part}_norm.weight"] = gain(hc * e)
        tensors[f"{p}.hc_{part}_down_inject.weight"] = w(low + hc, hc * e)
        tensors[f"{p}.hc_{part}_up.weight"] = w(hc * e, low)

    writer = gguf.GGUFWriter(str(OUT / "tiny-qwen4-mtp.gguf"), "qwen4exp")
    writer.add_block_count(n_layer + 1)
    writer.add_uint32("qwen4exp.nextn_predict_layers", 1)
    for name, value in tensors.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {len(tensors)} tensors")


if __name__ == "__main__":
    main()
