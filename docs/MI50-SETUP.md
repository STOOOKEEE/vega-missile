# Mise en route sur la machine aux 2 MI50

Tout ce qui précède a tourné sur Mac, sans GPU AMD (kernels testés en émulation CPU). Voici l'ordre conseillé quand les cartes sont montées. Les points marqués « source » viennent de retours d'autres utilisateurs de MI50 (voir `RESEARCH.md`) et restent à vérifier sur cette carte mère.

## 1. Matériel et BIOS (X99)

- Les deux cartes sur des slots x16 reliés au CPU (le E5-2680 v4 a 40 lignes PCIe 3.0).
- BIOS : « Above 4G decoding » activé et, si le menu existe, **MMIOH Base sous 16 TiB** (par exemple 4T). Sans ça, le P2P entre MI50 sur X99 ne marche pas ou corrompt les données (source : JeanP00l, DByte308). `missile` refuse le tensor parallelism si `hipDeviceCanAccessPeer` répond non.
- Refroidissement : les MI50 sont passives. Sans flux d'air forcé, elles throttlent en une minute (1725 → 930 MHz).

## 2. Système

- **Proxmox** : le passthrough d'une Vega 20 vers une VM souffre du reset bug. Le plus simple est un **conteneur LXC** qui reçoit `/dev/kfd` et `/dev/dri`, ou ROCm directement sur l'hôte.
- **ROCm** : 7.1/7.2 (ou l'image `mixa3607/rocm-gfx906:7.14-complete`). `missile` n'utilise **que** `libamdhip64.so` (ouverte à l'exécution), pas rocBLAS. Si le runtime refuse la carte : `export HSA_OVERRIDE_GFX_VERSION=9.0.6`.
- Vérifier : `rocminfo | grep gfx906` (deux agents) et `rocm-smi`.

## 3. Compilation

```bash
cargo build --release                                     # le build cherche /opt/rocm/llvm/bin/clang
MISSILE_HIP_CLANG=/opt/rocm/llvm/bin/clang cargo build --release   # si le chemin diffère
scripts/kernel_report.sh                                  # VGPR / occupation de chaque kernel
```

## 4. Validation, dans cet ordre

1. `cargo test -p missile-hip` : les tests GPU ne sont plus ignorés (allocation, copies, graphes).
2. `cargo test -p missile-kernels` : `smoke_gpu` lance un vrai kernel ; à étendre aux autres kernels contre l'émulateur.
3. Un vrai modèle sur une carte, contre la référence CPU :
   ```bash
   M=~/models/qwen4-35b-a3b
   ./target/release/missile generate $M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -p "Capitale de la France ?" -n 16   # référence CPU
   ./target/release/missile run $M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpus 0 -p "Capitale de la France ?" -n 16
   ```
4. Deux cartes : `--gpus 0,1`.
5. MTP : `--mtp $M/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft 2`, puis `--draft-vocab 32768` (brouillon sur les 32K premiers ids, voir RESEARCH.md §5.1).
6. Qwen3.8-27B (dense, `qwen35`) : mêmes commandes avec `Qwen3.8-27B-Q4_K_M.gguf` et `--mtp mtp-Qwen3.8-27B-Q4_0.gguf` (dossier `~/models/qwen3.8-27b`).

## 5. Mesures

```bash
./target/release/missile bench $M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpus 0,1 --prompt-tokens 512 -n 128
./target/release/missile bench $M/... --gpus 0,1 --mtp $M/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft 1   # puis 2, 3
```

Le temps de prefill affiché inclut l'enregistrement du graphe HIP de chaque taille de pas rencontrée (une fois par taille ; durée non mesurée) : sur des prompts courts, il peut peser dans le chiffre.

Ce qu'on attend (estimations de `RESEARCH.md`, rien n'est encore mesuré) : Qwen4-35B-A3B à 130-170 tok/s en TP 2 sans brouillon, 180-250 tok/s avec MTP k=2. Les références publiques font aujourd'hui 70-100 tok/s sur ce modèle. Qwen3.8-27B lit 17,4 Gio par token : plafond de bande passante ~86 tok/s en TP 2 sans brouillon (réaliste 55-65) ; comme il est dense, vérifier 3 tokens coûte presque le prix d'un seul, donc le MTP y rapporte plus (estimation ×2).

## 6. Mémoire

- `--context` réserve le cache des 10 couches QSA et de l'indexeur (32K par défaut) : environ 0,4 Go par carte à 32K en TP 2.
- La table n-gram reste en RAM hôte (mmap du GGUF) : 4,9 Go en IQ4_NL (ggml-org Q4_K_M), 21,8 Go en Q8_0 (mxxm-t).
