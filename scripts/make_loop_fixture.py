"""Reference outputs of the Looped-Qwen4-35B-A3B bridges (workspace entry, cross-pass mixers).

Runs the vLLM plugin's own torch modules (`vllm_looped_qwen38/layers.py`, imported without vLLM)
staged from the canonical checkpoint `ckpt_best.safetensors`, on random 4-stream rows, and
copies the `mlx/default_t3` export next to the results: `crates/model/tests/qwen4_loop.rs`
checks that the Rust code, reading the export, gives the same values. This validates both the
math and the folding of the per-pass gates in the export.

    $REFS/pyref/.venv/bin/python scripts/make_loop_fixture.py \
        $REFS/loopedqwen $MODELS/looped-qwen4/ckpt_best.safetensors $MODELS/looped-qwen4/mlx_t3
"""
import importlib.util
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "looped-qwen4"
SEED = 2026
HIDDEN, HC, RANK, EPS = 2048, 4, 128, 1e-6
CORE_START, PASSES = 12, 3
MIXER_LAYERS = (15, 19, 23, 27)
# Stream magnitudes of a residual (the 4 streams of a gated residual differ in scale).
STREAM_SCALES = (0.6, 1.5, 3.0, 8.0)


def load_reference_layers(repo: Path) -> types.ModuleType:
    """Imports layers.py and loop_guards.py as a package without the vLLM-dependent __init__."""
    src = repo / "vllm_looped_qwen38" / "vllm_looped_qwen38"
    package = types.ModuleType("loopref")
    package.__path__ = [str(src)]
    sys.modules["loopref"] = package
    for name in ("loop_guards", "layers"):
        spec = importlib.util.spec_from_file_location(f"loopref.{name}", src / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"loopref.{name}"] = module
        spec.loader.exec_module(module)
    return sys.modules["loopref.layers"]


def rows(gen: torch.Generator) -> torch.Tensor:
    x = torch.randn(HC, HIDDEN, generator=gen)
    return (x * torch.tensor(STREAM_SCALES)[:, None]).reshape(1, HC * HIDDEN)


def main() -> None:
    repo, ckpt_path, export_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    layers = load_reference_layers(repo)
    # The checkpoint keeps per-stream tensors as [..., hc, hidden]; the modules want [..., hc·hidden].
    ckpt = {k: v.flatten(-2) if v.shape[-2:] == (HC, HIDDEN) else v for k, v in load_file(str(ckpt_path)).items()}
    gen = torch.Generator().manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {name: rows(gen) for name in ("anchor", "prev", "x")}

    for p in range(1, PASSES):
        p_idx, rem_idx = p - 1, PASSES - 1 - p
        entry = layers.HCPreFoldedWorkspaceEntry(HIDDEN, HC, RANK, eps=EPS)
        entry.load_from_ckpt(ckpt, p_idx=p_idx, rem_idx=rem_idx, per_pass=True, delta_rms_match=True)
        arrays[f"entry_pass{p}"] = entry(arrays["anchor"], arrays["prev"])
        for layer in MIXER_LAYERS:
            step = layer - CORE_START
            prefix = f"cross_pass_mixers.{layer}."
            tensors = {f"core_steps.{step}.mixer.{k[len(prefix):]}": v for k, v in ckpt.items() if k.startswith(prefix)}
            mixer = layers.HCPreFoldedCrossPassMixer(HIDDEN, HC, RANK, eps=EPS)
            mixer.load_from_ckpt(tensors, step_idx=step, p_idx=p_idx, rem_idx=rem_idx, per_pass=True, delta_rms_match=True)
            arrays[f"mixer{layer}_pass{p}"] = mixer(arrays["x"], arrays["prev"])

    for name, value in arrays.items():
        np.save(OUT / f"{name}.npy", value.detach().float().numpy().reshape(-1))
    adapter = OUT / "adapter"
    adapter.mkdir(exist_ok=True)
    for f in ("loop_adapter_mlx.json", "loop_adapter_mlx.safetensors"):
        shutil.copy(export_dir / f, adapter / f)
    print(f"wrote {len(arrays)} arrays and the adapter to {OUT}")


if __name__ == "__main__":
    main()
