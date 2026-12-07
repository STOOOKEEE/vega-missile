#!/bin/bash
# Benchmarks missile binaries on the real Qwen4 model, one GPU run at a time (flock):
#   scripts/mi50/bench_ab.sh NAME tag=BINARY [tag=BINARY...]   -> ~/bench-logs/NAME/summary.txt
# MTP acceptance is measured on a natural prompt: bench's synthetic prompt (pseudo-random token
# ids) is not representative (docs/RESEARCH.md §12.1).
set -u
G=${G:-/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf}
MTP=${MTP:-/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q8_0.gguf}
QUESTION="Explique en quelques phrases comment fonctionne une pile en informatique, puis donne un exemple en Python."
OUT=~/bench-logs/$1; shift
mkdir -p "$OUT"
run() {  # name binary args...
  local name=$1 bin=$2; shift 2
  echo "=== $name $(date +%T)" | tee -a "$OUT/summary.txt"
  flock /tmp/gpu.lock "$bin" "$@" > "$OUT/$name.log" 2>&1
  echo "exit=$?" >> "$OUT/$name.log"
  grep -iE "prompt:|decode:|^run:|aggregate|loaded|exit=" "$OUT/$name.log" | tail -6 | tee -a "$OUT/summary.txt"
}
for spec in "$@"; do
  tag=${spec%%=*}; bin=${spec#*=}
  run "$tag-answer" "$bin" run "$G" --gpus 0 -p "Quelle est la capitale de la France ? Réponds en une phrase." -n 40
  run "$tag-prefill4096" "$bin" bench "$G" --gpus 0 --prompt-tokens 4096 -n 64
  run "$tag-decode" "$bin" bench "$G" --gpus 0 --prompt-tokens 32 -n 256
  run "$tag-mtp2" "$bin" run "$G" --gpus 0 -p "$QUESTION" -n 256 --mtp "$MTP" --draft 2
  run "$tag-par4" "$bin" bench "$G" --gpus 0 --prompt-tokens 512 -n 64 --parallel 4 --mtp "$MTP" --draft 2
done
echo "=== fin $(date +%T)" | tee -a "$OUT/summary.txt"
