"""Build a tiny random Qwen3.5 dense text model (`qwen35`), its HF reference logits and its GGUFs.

The model keeps every Qwen3.5 / Qwen3.8-27B feature (gated delta net with more value heads than
key heads, gated full attention, dense SwiGLU FFN, an MTP block) at toy sizes, so the Rust CPU
reference can be checked against transformers token by token.

HF drops `mtp.*` at load, so the MTP block is a random module added to the checkpoint and its
reference follows llama.cpp's `graph_mtp` (src/models/qwen35.cpp): row j reads the token at
position j and the trunk's row j - 1 after the final norm (a zero row for j = 0).

Run with the pyref venv (torch + transformers main) and llama.cpp's gguf-py on the path:
    PYTHONPATH=$REFS/ggml-org_llama.cpp/gguf-py $REFS/pyref/.venv/bin/python scripts/make_tiny_qwen35.py
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT.parent / "refs"
OUT = ROOT / "tests" / "fixtures" / "tiny-qwen35"
TOKENIZER_DIR = REFS / "qwen4-hf" / "tokenizer-compat"
CONVERTER = REFS / "ggml-org_llama.cpp" / "convert_hf_to_gguf.py"

SEED = 1234
WEIGHT_STD = 0.08
NORM_STD = 0.2
EOS_ID = 248044
N_LAYERS = 8
FULL_ATTENTION_INTERVAL = 4
PROMPT_LEN = 41
SAFETENSORS_NAME = "model.safetensors"


def tiny_config() -> Qwen3_5TextConfig:
    layer_types = ["linear_attention"] * (FULL_ATTENTION_INTERVAL - 1) + ["full_attention"]
    return Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=N_LAYERS,
        layer_types=layer_types * (N_LAYERS // FULL_ATTENTION_INTERVAL),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=6,  # Hv = 3 Hk: a wrong value-head order shows up
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        rms_norm_eps=1e-6,
        eos_token_id=EOS_ID,
        bos_token_id=EOS_ID,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
    )


class TinyMtp(torch.nn.Module):
    """The checkpoint layout of Qwen3.5's MTP block (`mtp.*`)."""

    def __init__(self, config: Qwen3_5TextConfig):
        super().__init__()
        hidden = config.hidden_size
        layer_config = copy.deepcopy(config)
        layer_config.layer_types = ["full_attention"]
        self.fc = torch.nn.Linear(2 * hidden, hidden, bias=False)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)
        self.layers = torch.nn.ModuleList([Qwen3_5DecoderLayer(layer_config, 0)])
        self.norm = Qwen3_5RMSNorm(hidden, eps=config.rms_norm_eps)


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
    return rng.integers(0, 248000, PROMPT_LEN).tolist()


def reference_logits(model, ids: list[int]) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Full-prompt logits, the same prompt fed one token at a time through the cache, and the
    full-prompt rows after the final norm."""
    x = torch.tensor([ids])
    with torch.no_grad():
        hidden = model.model(input_ids=x).last_hidden_state
        full = model.lm_head(hidden)[0].float().numpy()
        out = model(input_ids=x[:, :1], use_cache=True)
        steps, cache = [out.logits[0, -1]], out.past_key_values
        for i in range(1, len(ids)):
            out = model(input_ids=x[:, i:i + 1], past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            steps.append(out.logits[0, -1])
    return full, torch.stack(steps).float().numpy(), hidden


def mtp_reference(model, mtp: TinyMtp, ids: list[int], hidden: torch.Tensor) -> np.ndarray:
    """MTP logits of every row: row j reads token j and the trunk row j - 1 (zero for row 0)."""
    x = torch.tensor([ids])
    n = len(ids)
    with torch.no_grad():
        e = mtp.pre_fc_norm_embedding(model.model.embed_tokens(x))
        h = torch.cat([torch.zeros_like(hidden[:, :1]), hidden[:, :-1]], dim=1)
        u = mtp.fc(torch.cat([e, mtp.pre_fc_norm_hidden(h)], dim=-1))
        positions = torch.arange(n).view(1, 1, -1).expand(3, 1, -1)
        rope = model.model.rotary_emb(u, positions)
        mask = torch.full((n, n), float("-inf")).triu(1).view(1, 1, n, n)
        y = mtp.layers[0](u, position_embeddings=rope, attention_mask=mask)
        return model.lm_head(mtp.norm(y))[0].float().numpy()


def add_mtp_to_checkpoint(hf_dir: Path, mtp: TinyMtp) -> None:
    path = hf_dir / SAFETENSORS_NAME
    tensors = load_file(path)
    tensors.update({f"mtp.{k}": v.contiguous() for k, v in mtp.state_dict().items()})
    save_file(tensors, path, metadata={"format": "pt"})


def convert(hf_dir: Path, gguf_path: Path, outtype: str, with_mtp: bool) -> None:
    cmd = [sys.executable, str(CONVERTER), str(hf_dir), "--outfile", str(gguf_path), "--outtype", outtype]
    if not with_mtp:
        cmd.append("--no-mtp")
    subprocess.run(cmd, check=True)


def main() -> None:
    torch.manual_seed(SEED)
    config = tiny_config()
    config._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(config).eval()
    randomize(model)
    mtp = TinyMtp(config).eval()
    randomize(mtp)

    hf_dir = OUT / "hf"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    model.save_pretrained(hf_dir)
    add_mtp_to_checkpoint(hf_dir, mtp)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt"):
        shutil.copy(TOKENIZER_DIR / f, hf_dir / f)

    ids = prompt_ids()
    full, steps, hidden = reference_logits(model, ids)
    np.save(OUT / "logits_full.npy", full)
    np.save(OUT / "logits_steps.npy", steps)
    np.save(OUT / "logits_mtp.npy", mtp_reference(model, mtp, ids, hidden))
    (OUT / "prompt.json").write_text(json.dumps({"ids": ids}))
    print("prefill vs step max diff:", float(np.abs(full - steps).max()))

    # The f32 file carries the MTP block (the trunk must ignore it); the q8_0 file has none.
    convert(hf_dir, OUT / "tiny-qwen35-f32.gguf", "f32", with_mtp=True)
    convert(hf_dir, OUT / "tiny-qwen35-q8_0.gguf", "q8_0", with_mtp=False)


if __name__ == "__main__":
    main()
