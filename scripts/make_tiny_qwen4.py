"""Build a tiny random Qwen4-MoE text model, its HF reference logits and its GGUF.

The model keeps every Qwen4 feature (gated delta net, QSA with an active indexer budget,
4-stream gated residual, PLE n-gram table, routed + shared experts) at toy sizes, so the
Rust CPU reference can be checked against transformers token by token.

Run with the pyref venv (torch + transformers main) and llama.cpp's gguf-py on the path:
    PYTHONPATH=$REFS/ggml-org_llama.cpp/gguf-py $REFS/pyref/.venv/bin/python scripts/make_tiny_qwen4.py [tp]

The `tp` variant (tests/fixtures/tiny-qwen4-tp) has dimensions that split over two GPUs:
32-wide value heads and 64-wide experts, so the tensor-parallel column slices stay 32-aligned.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen4MoeForCausalLM
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT.parent / "refs"
TP_VARIANT = "tp"
TOKENIZER_DIR = REFS / "qwen4-hf" / "tokenizer-compat"
CONVERTER = REFS / "ggml-org_llama.cpp" / "convert_hf_to_gguf.py"

SEED = 1234
WEIGHT_STD = 0.08
NORM_STD = 0.2
EOS_ID = 248044
N_LAYERS = 8
PROMPT_LEN = 41


def tiny_config(tp: bool) -> Qwen4MoeTextConfig:
    layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * (N_LAYERS // 4)
    return Qwen4MoeTextConfig(
        vocab_size=248320,
        hidden_size=64,
        num_hidden_layers=N_LAYERS,
        layer_types=layer_types,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32 if tp else 16,
        linear_conv_kernel_dim=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64 if tp else 32,
        shared_expert_intermediate_size=64 if tp else 32,
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=8,  # many heads: ReLU score ties at zero would make top-k ambiguous
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ngram_size=3,
        ngram_vocab_size_base=1000,
        heads_per_ngram=2,
        split_ngram_parts=4,
        make_ngram_vocab_size_divisible_by=16,
        ple_embed_dim=64,
        ple_layer_ids=[2],
        ple_conv_kernel_size=4,
        partial_rotary_factor=0.25,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
        norm_topk_prob=True,
        eos_token_id=EOS_ID,
        bos_token_id=EOS_ID,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        mtp_num_hidden_layers=0,
    )


def randomize(model: torch.nn.Module) -> None:
    """Replace the (partly zero) default init so no path is silently a no-op."""
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 4.0, generator=gen)))
            elif name.endswith("dt_bias"):
                p.copy_(torch.empty_like(p).uniform_(-1.0, 1.0, generator=gen))
            elif p.ndim == 1 or "norm" in name:
                p.copy_(torch.randn(p.shape, generator=gen) * NORM_STD)
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * WEIGHT_STD)


def prompt_ids() -> list[int]:
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, 248000, PROMPT_LEN).tolist()
    ids[17] = EOS_ID  # exercises the PLE n-gram reset on EOS
    return ids


def reference_logits(model, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Full-prompt logits, then the same prompt fed one token at a time through the cache."""
    x = torch.tensor([ids])
    with torch.no_grad():
        full = model(input_ids=x).logits[0].float().numpy()
        out = model(input_ids=x[:, :1], use_cache=True)
        steps, cache = [out.logits[0, -1]], out.past_key_values
        for i in range(1, len(ids)):
            out = model(input_ids=x[:, i:i + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            steps.append(out.logits[0, -1])
    return full, torch.stack(steps).float().numpy()


def convert(hf_dir: Path, gguf_path: Path, outtype: str) -> None:
    cmd = [sys.executable, str(CONVERTER), str(hf_dir), "--outfile", str(gguf_path), "--outtype", outtype, "--no-mtp"]
    subprocess.run(cmd, check=True)


def main() -> None:
    tp = len(sys.argv) > 1 and sys.argv[1] == TP_VARIANT
    out = ROOT / "tests" / "fixtures" / ("tiny-qwen4-tp" if tp else "tiny-qwen4")
    torch.manual_seed(SEED)
    config = tiny_config(tp)
    config._attn_implementation = "eager"
    model = Qwen4MoeForCausalLM(config).eval()
    randomize(model)

    hf_dir = out / "hf"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    model.save_pretrained(hf_dir)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        shutil.copy(TOKENIZER_DIR / f, hf_dir / f)

    ids = prompt_ids()
    full, steps = reference_logits(model, ids)
    np.save(out / "logits_full.npy", full)
    np.save(out / "logits_steps.npy", steps)
    (out / "prompt.json").write_text(json.dumps({"ids": ids}))
    print("prefill vs step max diff:", float(np.abs(full - steps).max()))

    for outtype in ("f32", "q8_0"):
        convert(hf_dir, out / f"tiny-qwen4-{outtype}.gguf", outtype)


if __name__ == "__main__":
    main()
