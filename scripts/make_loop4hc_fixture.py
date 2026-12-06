"""Reference outputs of Loop4-HC v3.0 (`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`), checked by
`crates/model/tests/qwen4_loop4hc.rs`.

1. Bridges of the published sidecar: the vLLM plugin's pre-folded modules
   (`vllm-loop4hc/vllm_loop4hc/layers.py`, imported without vLLM) on random 4-stream rows, for
   T = 2 and T = 3, plus LoopCD-Hidden. The training modules (`loop4hc/modules.py`, unfolded
   gates) must agree with them; the sidecar is copied next to the results.
2. The whole looped forward on the tiny random Qwen4 (`scripts/make_tiny_qwen4.py`): a random
   tiny sidecar, then the training wrapper `LoopedQwen4Moe.forward_from_anchor` on top of HF
   transformers' layers over the full prompt, in each inference mode (uniform, prompt split
   through `loop_token_mask`, LoopCD). It saves the core-to-head residual streams per position.

    $REFS/pyref/.venv/bin/python scripts/make_loop4hc_fixture.py \
        $REFS/loop4hc $MODELS/loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "loop4hc"
TINY_HF = ROOT / "tests" / "fixtures" / "tiny-qwen4" / "hf"
TINY_PROMPT = ROOT / "tests" / "fixtures" / "tiny-qwen4" / "prompt.json"
SEED = 2026
EPS = 1e-6
# Stream magnitudes of a residual (the 4 streams of a gated residual differ in scale).
STREAM_SCALES = (0.6, 1.5, 3.0, 8.0)
CD_OMEGA = 0.15
MODULE_AGREEMENT = 1e-5

# Tiny adapter on the 8-layer tiny Qwen4: core L3..6 (QSA L3 + 3 GDN), coda L7.
TINY = dict(core_start=3, core_end=7, mixer_layers=(3, 5), entry_rank=8, mixer_rank=8, query_dim=16, max_trained_passes=4)
TINY_SIDECAR = "loop4hc_tiny_fp32.safetensors"
GATE_STD = 0.5
NORM_STD = 0.2
PROMPT_SPLIT_AT = 20
# name: (passes, prompt split, LoopCD ω)
MODES = {
    "uniform_t2": (2, False, 0.0),
    "uniform_t3": (3, False, 0.0),
    "split_t3": (3, True, 0.0),
    "uniform_t3_cd": (3, False, CD_OMEGA),
    "split_t3_cd": (3, True, CD_OMEGA),
}


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(gen: torch.Generator, hc: int, hidden: int) -> torch.Tensor:
    x = torch.randn(hc, hidden, generator=gen)
    return (x * torch.tensor(STREAM_SCALES)[:, None]).reshape(1, hc * hidden)


def max_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


@torch.no_grad()
def bridges(repo: Path, sidecar: Path, out: Path) -> None:
    vllm_layers = import_file("loop4hc_vllm_layers", repo / "vllm-loop4hc" / "vllm_loop4hc" / "layers.py")
    from loop4hc.modules import DepthAttnResCrossPassMixer, DepthAttnResWorkspaceEntry, apply_loop_cd_hidden

    meta = json.loads(sidecar.with_suffix(".json").read_text())
    hc, hidden, rank, qd = meta["hc_count"], meta["hidden_size"], meta["entry_rank"], meta["query_dim"]
    extra = meta["max_trained_passes"] - 1
    tensors = {k: v.float() for k, v in load_file(str(sidecar)).items()}
    gen = torch.Generator().manual_seed(SEED)
    arrays = {name: rows(gen, hc, hidden) for name in ("anchor", "exit0", "exit1", "x", "tap0", "tap1")}
    exits, taps = [arrays["exit0"], arrays["exit1"]], [arrays["tap0"], arrays["tap1"]]

    entry_ref = DepthAttnResWorkspaceEntry(hc, hidden, rank, qd, max_extra_passes=extra, eps=EPS)
    entry_ref.load_state_dict({k[len("workspace_entry."):]: v for k, v in tensors.items() if k.startswith("workspace_entry.")})
    worst = 0.0
    for passes in (2, 3):
        for p in range(1, passes):
            p_idx, rem_idx = p - 1, passes - 1 - p
            entry = vllm_layers.Loop4HCPreFoldedWorkspaceEntry(hc, hidden, rank, qd, num_candidates=p + 1, eps=EPS)
            entry.load_from_ckpt(tensors, p_idx=p_idx, rem_idx=rem_idx, dev=torch.device("cpu"))
            got = entry(arrays["anchor"], exits[:p])
            worst = max(worst, max_diff(got, entry_ref(arrays["anchor"], exits[:p], p_idx=p_idx, rem_idx=rem_idx)))
            arrays[f"entry_t{passes}_pass{p}"] = got
            for layer in meta["mixer_layers"]:
                prefix = f"cross_pass_mixers.{layer}."
                mixer = vllm_layers.Loop4HCPreFoldedCrossPassMixer(hc, hidden, meta["mixer_rank"], qd, num_candidates=p + 1, eps=EPS)
                mixer.load_from_ckpt(tensors, layer_id=layer, p_idx=p_idx, rem_idx=rem_idx, dev=torch.device("cpu"))
                got = mixer(arrays["x"], taps[:p])
                mixer_ref = DepthAttnResCrossPassMixer(hc, hidden, meta["mixer_rank"], qd, max_extra_passes=extra, eps=EPS)
                mixer_ref.load_state_dict({k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)})
                worst = max(worst, max_diff(got, mixer_ref(arrays["x"], taps[:p], p_idx=p_idx, rem_idx=rem_idx)))
                arrays[f"mixer{layer}_t{passes}_pass{p}"] = got
    print(f"vLLM pre-folded vs training modules: max |diff| {worst:.2e}")
    assert worst < MODULE_AGREEMENT, worst

    cd = vllm_layers.apply_loop_cd_hidden(arrays["exit1"], arrays["exit0"], torch.tensor([CD_OMEGA]), hc_count=hc, eps=EPS)
    assert max_diff(cd, apply_loop_cd_hidden(arrays["exit1"], arrays["exit0"], CD_OMEGA, hc_count=hc, eps=EPS)) < MODULE_AGREEMENT
    arrays["loop_cd"] = cd

    for name, value in arrays.items():
        np.save(out / f"{name}.npy", value.detach().float().numpy().reshape(-1))
    adapter = out / "adapter"
    adapter.mkdir(exist_ok=True)
    for f in (sidecar, sidecar.with_suffix(".json")):
        shutil.copy(f, adapter / f.name)
    print(f"wrote {len(arrays)} bridge arrays and the sidecar to {out}")


def randomize_adapter(looped: torch.nn.Module) -> None:
    """Random gates, embeddings and biases (they are zero at init): every path is live."""
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for module in (looped.workspace_entry, looped.cross_pass_mixers):
            for name, p in module.named_parameters():
                if "norm" in name:
                    p.copy_(torch.randn(p.shape, generator=gen) * NORM_STD)
                elif not any(k in name for k in ("q_proj", "k_proj", "entry_", "mix_a", "mix_b")):
                    p.copy_(torch.randn(p.shape, generator=gen) * GATE_STD)


def prelude(text_model, ids: torch.Tensor, core_start: int):
    """Embedding and layers before the core over the full prompt, as `eval_canary.py` does."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask

    cfg = text_model.config
    embeds = text_model.embed_tokens(ids)
    pos = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
    pos_emb = text_model.rotary_emb(embeds, pos)
    mask_kwargs = {"config": cfg, "inputs_embeds": embeds, "attention_mask": None, "cache": None}
    idx_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)
    ple_ids = ids if conv_mask is None else torch.where(conv_mask.bool(), ids, cfg.eos_token_id)
    h = embeds.repeat(1, 1, cfg.hc_count)
    for lid in range(core_start):
        h = text_model.layers[lid](h, position_embeddings=pos_emb, attention_mask=idx_mask, conv_mask=conv_mask, cache=None, ple_input_ids=ple_ids)
    return h, pos_emb, idx_mask, conv_mask


def tiny_forward(out: Path) -> None:
    from transformers import Qwen4MoeForCausalLM
    from loop4hc.config import Loop4HCConfig
    from loop4hc.model import LoopedQwen4Moe

    model = Qwen4MoeForCausalLM.from_pretrained(TINY_HF, torch_dtype=torch.float32, attn_implementation="eager").eval()
    text = model.model
    c = text.config
    cfg = Loop4HCConfig(
        version="loop4-hc-v3.0-zero-lora", num_hidden_layers=c.num_hidden_layers, hidden_size=c.hidden_size, hc_count=c.hc_count,
        num_experts=c.num_experts, coda_lora_layers=0, lora_rank=0, coda_lora_rank=0, router_lora_rank=0, rms_eps=EPS, **TINY,
    )
    torch.manual_seed(SEED)
    looped = LoopedQwen4Moe(text, model.lm_head, cfg).eval()
    randomize_adapter(looped)
    tiny_dir = out / "tiny"
    tiny_dir.mkdir(exist_ok=True)
    looped.save_adapter(tiny_dir / TINY_SIDECAR)

    ids = torch.tensor([json.loads(TINY_PROMPT.read_text())["ids"]])
    seq = ids.shape[1]
    split_mask = (torch.arange(seq) >= PROMPT_SPLIT_AT).float().view(1, seq, 1)
    with torch.no_grad():
        anchor, pos_emb, idx_mask, conv_mask = prelude(text, ids, cfg.core_start)
        stock = looped.forward_from_anchor(anchor, pos_emb, idx_mask, conv_mask, mode="stock_t1")
        drift = max_diff(model.lm_head(stock.last_hidden_state), model(input_ids=ids).logits)
        print(f"stock path vs the HF model: max |Δlogit| {drift:.2e}")
        assert drift < MODULE_AGREEMENT, drift
        for name, (passes, split, omega) in MODES.items():
            run = looped.forward_from_anchor(
                anchor, pos_emb, idx_mask, conv_mask, num_passes=passes, mode="loop",
                loop_token_mask=split_mask if split else None, loop_cd_omega=omega,
            )
            moved = max_diff(run.final_stream, stock.final_stream)
            print(f"{name}: max |Δstream| from stock {moved:.3f}")
            np.save(tiny_dir / f"{name}.npy", run.final_stream[0].float().numpy())
    (tiny_dir / "modes.json").write_text(json.dumps({"prompt_split_at": PROMPT_SPLIT_AT, "modes": MODES}, indent=1))
    print(f"wrote the tiny sidecar and {len(MODES)} modes to {tiny_dir}")


def main() -> None:
    repo, sidecar = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(repo))
    OUT.mkdir(parents=True, exist_ok=True)
    bridges(repo, sidecar, OUT)
    tiny_forward(OUT)


if __name__ == "__main__":
    main()
