"""Reference outputs of a DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) on synthetic inputs.

Runs the draft math in f32 torch on the real BF16 weights: SGLang's own functions for the
block convolution and the candidate selector (`_grouped_conv`, `_score_edges`, `_follow_maps`,
taken from `python/sglang/srt/models/dflash.py` without their compile decorators), and the
standard pieces (RMSNorm, NeoX RoPE, causal GQA, SwiGLU) as in `DFlashDecoderLayer.forward`.
Inputs: random target features for a few context positions, random anchor / mask embeddings,
and a small synthetic output head (`HEAD_ROWS` rows, formula shared with the Rust test).
`crates/model/tests/dflash.rs` checks the Rust drafter against the results.

    $REFS/pyref/.venv/bin/python scripts/make_dflash_fixture.py \
        $REFS/dflash2/dflash.py $MODELS/qwen4-dflash2
"""
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "dflash2"
SEED = 2026
CONTEXT_START = 100  # first context position: exercises RoPE away from 0
CONTEXT_LEN = 6
ANCHOR = 1234
FEATURE_SCALE = 1.0
EMBED_SCALE = 0.03
HEAD_ROWS = 4096
SGLANG_FUNCTIONS = ("_grouped_conv", "_score_edges", "_follow_maps")


def head_matrix(hidden: int) -> torch.Tensor:
    """Synthetic output head, pseudo-random without near-duplicate rows (no ties in the top-k):
    `(fract(43758.5453 sin(12.9898 i + 78.233 j)) - 0.5) * 0.1`, computed in f64 then rounded."""
    i = torch.arange(HEAD_ROWS, dtype=torch.float64)[:, None]
    j = torch.arange(hidden, dtype=torch.float64)[None, :]
    noise = torch.frac(torch.sin(12.9898 * i + 78.233 * j) * 43758.5453).abs()
    return ((noise - 0.5) * 0.1).float()


def load_sglang_functions(path: Path) -> dict:
    tree = ast.parse(path.read_text())
    namespace = {"torch": torch, "F": F}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in SGLANG_FUNCTIONS:
            node.decorator_list = []
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    missing = [n for n in SGLANG_FUNCTIONS if n not in namespace]
    if missing:
        raise SystemExit(f"{path}: functions {missing} not found")
    return namespace


def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, theta):
    """NeoX rotation of `x` [..., tokens, heads, dim] at positions `pos` [tokens]."""
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    freqs = pos.float()[:, None] * inv_freq[None, :]
    cos, sin = freqs.cos()[:, None, :], freqs.sin()[:, None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Draft:
    def __init__(self, cfg: dict, w: dict, sg: dict):
        self.c, self.w, self.sg = cfg, w, sg
        d = cfg["dflash_config"]
        self.block, self.taps, self.group = d["block_size"], d["conv_kernel_size"], d["conv_group_size"]
        self.eps, self.theta = cfg["rms_norm_eps"], float(cfg["rope_theta"])
        self.heads, self.kv_heads, self.dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.window = cfg["sliding_window"]
        self.hidden = cfg["hidden_size"]

    def lin(self, name, x):
        return x @ self.w[name].T

    def context_kv(self, features, positions):
        g = rms_norm(self.lin("fc.weight", features), self.w["hidden_norm.weight"], self.eps)
        out = []
        for i in range(self.c["num_hidden_layers"]):
            p = f"layers.{i}.self_attn"
            k = self.lin(f"{p}.k_proj.weight", g).view(-1, self.kv_heads, self.dim)
            k = rope(rms_norm(k, self.w[f"{p}.k_norm.weight"], self.eps), positions, self.theta)
            v = self.lin(f"{p}.v_proj.weight", g).view(-1, self.kv_heads, self.dim)
            out.append((k, v))
        return out

    def conv(self, prefix, x):
        """DFlashGroupedConv.prepare: convolved input and the output-side deltas."""
        groups = self.hidden // self.group
        coeff = self.lin(f"{prefix}.kernel_projection.weight", x).reshape(x.shape[0], 2, self.taps, groups)
        base = self.w[f"{prefix}.base_kernel"]
        conv = lambda h, delta, side: self.sg["_grouped_conv"](h, delta, base[side], self.block, groups, self.group, self.taps)
        return conv(x, coeff[:, 0], 0), lambda y: conv(y, coeff[:, 1], 1)

    def attention(self, i, x, ctx, pos0):
        p = f"layers.{i}.self_attn"
        t = x.shape[0]
        positions = torch.arange(pos0, pos0 + t)
        q = rms_norm(self.lin(f"{p}.q_proj.weight", x).view(t, self.heads, self.dim), self.w[f"{p}.q_norm.weight"], self.eps)
        k = rms_norm(self.lin(f"{p}.k_proj.weight", x).view(t, self.kv_heads, self.dim), self.w[f"{p}.k_norm.weight"], self.eps)
        v = self.lin(f"{p}.v_proj.weight", x).view(t, self.kv_heads, self.dim)
        q, k = rope(q, positions, self.theta), rope(k, positions, self.theta)
        ck, cv = ctx
        keys, values = torch.cat([ck, k]), torch.cat([cv, v])
        key_pos = torch.cat([torch.arange(pos0 - ck.shape[0], pos0), positions])
        # Causal, sliding window: q_pos - k_pos in [0, window - 1].
        delta = positions[:, None] - key_pos[None, :]
        allowed = (delta >= 0) & (delta <= self.window - 1)
        group = self.heads // self.kv_heads
        keys, values = keys.repeat_interleave(group, dim=1), values.repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, keys) / math.sqrt(self.dim)
        scores = scores.masked_fill(~allowed[None], float("-inf"))
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values)
        return self.lin(f"{p}.o_proj.weight", out.reshape(t, -1))

    def mlp(self, i, x):
        p = f"layers.{i}.mlp"
        return self.lin(f"{p}.down_proj.weight", F.silu(self.lin(f"{p}.gate_proj.weight", x)) * self.lin(f"{p}.up_proj.weight", x))

    def forward(self, embeddings, ctx, pos0):
        """DFlashDecoderLayer.forward (unfused path) for every layer, then the final norm."""
        residual = embeddings
        h = rms_norm(residual, self.w["layers.0.input_layernorm.weight"], self.eps)
        n = self.c["num_hidden_layers"]
        for i in range(n):
            x, finish = self.conv(f"layers.{i}.attention_conv", h)
            residual = finish(self.attention(i, x, ctx[i], pos0)) + residual
            h = rms_norm(residual, self.w[f"layers.{i}.post_attention_layernorm.weight"], self.eps)
            x, finish = self.conv(f"layers.{i}.mlp_conv", h)
            residual = finish(self.mlp(i, x)) + residual
            norm = f"layers.{i + 1}.input_layernorm.weight" if i + 1 < n else "norm.weight"
            h = rms_norm(residual, self.w[norm], self.eps)
        return h

    def select(self, slots, head):
        """compute_candidates + CandidateSelector.build_lattice + sample_path (greedy)."""
        top_k = self.c["dflash_config"]["selector_top_k"]
        vals, ids = torch.topk(slots @ head.T, top_k, dim=-1)
        hidden = self.lin("candidate_selector.hidden_projection.weight", slots)
        scores = self.sg["_score_edges"](
            predecessor_table=self.w["candidate_selector.predecessor_codebook"],
            successor_table=self.w["candidate_selector.successor_codebook"],
            candidate_ids=ids[None],
            unary_logits=vals[None],
            hidden=hidden[None],
            anchor_token_ids=torch.tensor([ANCHOR]),
            top_k=top_k,
        )
        initial = scores[:, 0, 0].argmax(dim=-1)
        maps = scores[:, 1:].argmax(dim=-1)
        path = self.sg["_follow_maps"](maps, initial, scores.shape[1] - 1)
        drafts = ids[None].gather(-1, path.unsqueeze(-1))[:, :, 0]
        return ids, vals, scores[0], drafts[0]


def save(name: str, x: torch.Tensor) -> None:
    np.save(OUT / f"{name}.npy", x.detach().float().numpy().astype("<f4"))


def main() -> None:
    sglang_dflash, draft_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads((draft_dir / "config.json").read_text())
    weights = {k: v.float() for k, v in load_file(str(draft_dir / "model.safetensors")).items()}
    draft = Draft(cfg, weights, load_sglang_functions(sglang_dflash))
    torch.manual_seed(SEED)
    hidden = cfg["hidden_size"]
    width = len(cfg["dflash_config"]["target_layer_ids"]) * hidden

    features = torch.randn(CONTEXT_LEN, width) * FEATURE_SCALE
    anchor_emb, mask_emb = torch.randn(2, hidden) * EMBED_SCALE
    pos0 = CONTEXT_START + CONTEXT_LEN
    with torch.no_grad():
        ctx = draft.context_kv(features, torch.arange(CONTEXT_START, pos0))
        embeddings = torch.cat([anchor_emb[None], mask_emb[None].expand(draft.block - 1, -1)])
        out = draft.forward(embeddings, [(k, v) for k, v in ctx], pos0)
        ids, vals, scores, drafts = draft.select(out[1:], head_matrix(hidden))

    OUT.mkdir(parents=True, exist_ok=True)
    link = OUT / "draft"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(draft_dir.resolve())
    for name, x in {
        "features": features,
        "anchor_embedding": anchor_emb,
        "mask_embedding": mask_emb,
        "context_k0": ctx[0][0].reshape(CONTEXT_LEN, -1),
        "context_v0": ctx[0][1].reshape(CONTEXT_LEN, -1),
        "hidden": out,
        "candidate_ids": ids.float(),
        "candidate_logits": vals,
        "lattice": scores,
        "drafts": drafts.float(),
    }.items():
        save(name, x)
    (OUT / "meta.json").write_text(json.dumps({"context_start": CONTEXT_START, "anchor": ANCHOR, "head_rows": HEAD_ROWS}))
    print("drafts:", drafts.tolist(), "-> written to", OUT)


if __name__ == "__main__":
    main()
