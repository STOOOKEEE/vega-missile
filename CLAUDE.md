# Vega Missile — moteur d'inférence Rust + HIP pour 2× AMD MI50

État courant du projet. Historique et décisions : [`docs/DEVLOG.md`](docs/DEVLOG.md). Analyse matériel/modèles : [`docs/RESEARCH.md`](docs/RESEARCH.md). Contrats entre crates : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## But

Décodage le plus rapide possible (objectif > 100 tok/s par requête, rêve 300) avec la meilleure qualité sur 2× MI50 32 Go (gfx906, X99, PCIe 3.0) pour Qwen4-35B-A3B, Qwen3.8-27B et Qwen3.8-Flash-Next. Base d'inspiration : llmx (C++, MIT), réécrit en Rust pour l'hôte ; kernels HIP faits main.

## Stack

- Rust (workspace Cargo, édition 2021), `rayon` pour la référence CPU, `libloading` pour ouvrir `libamdhip64.so` à l'exécution.
- Kernels HIP C++ dans `kernels/`, compilés en un code object gfx906 par n'importe quel clang AMDGPU (Homebrew LLVM sur Mac, `/opt/rocm/llvm` sur la machine GPU). Aucune lib ROCm liée, pas de rocBLAS.
- Format de poids : GGUF (llama.cpp ggml-org/unsloth, et llmx mxxm-t), arch `qwen4exp` / `qwen35`.

## Structure

```
crates/gguf        lecture GGUF mmap, fichiers découpés
crates/quant       formats de blocs ggml (déquant, dot) sur CPU
crates/tokenizer   BPE Qwen (pré-tokenizer qwen35/qwen4)
crates/model       configs + forward de référence CPU (oracle des kernels)
crates/hip         runtime HIP dynamique + RAII
crates/kernels     build.rs → code object gfx906 embarqué
crates/engine      exécution GPU : arch.rs (Qwen4 / Qwen3.8 dense), hybrid/ (poids, kernels, pas, MTP, génération)
crates/cli         binaire `missile`
kernels/           sources HIP (.hip) + include/gfx906.h
scripts/           génération des fixtures (petits Qwen4 / Qwen3.5 aléatoires + logits HF)
docs/              RESEARCH, ARCHITECTURE, DEVLOG
```

## Commandes

```bash
cargo build --release                      # tout (le code object gfx906 est compilé si un clang AMDGPU est trouvé)
cargo test                                 # tests (certains attendent les fixtures ci-dessous)
MISSILE_HIP_CLANG=/opt/rocm/llvm/bin/clang cargo build --release   # sur la machine MI50
scripts/kernel_report.sh                   # VGPR/SGPR/occupation de chaque kernel, sans GPU
scripts/mi50/bench_ab.sh NOM tag=BINAIRE…  # sur la MI50 : réponse, lecture 4096, génération, MTP sur vrai texte, 4 requêtes (verrou /tmp/gpu.lock)
scripts/mi50/profile.sh NOM BINAIRE ARGS…  # profil rocprofv3 par kernel (+ gemv_rows.py : temps GEMV par taille de matrice)

# fixtures (HF transformers main + convertisseur llama.cpp), avec PY="PYTHONPATH=../refs/ggml-org_llama.cpp/gguf-py ../refs/pyref/.venv/bin/python" :
$PY scripts/make_tiny_qwen4.py [tp]        # petit Qwen4 aléatoire + logits HF (tp : dims qui se coupent en 2)
$PY scripts/make_tiny_qwen4_mtp.py         # tête MTP aléatoire
$PY scripts/make_tiny_qwen35.py            # petit Qwen3.8-27B (qwen35)
$PY scripts/make_loop_fixture.py REFS/loopedqwen CKPT MLX_DIR   # sorties de référence des ponts Looped-Qwen4
$PY scripts/make_loop4hc_fixture.py REFS/loop4hc MODELS/loop4hc/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors   # références Loop4-HC v3.0
$PY scripts/make_dflash_fixture.py REFS/dflash2/dflash.py MODELS/qwen4-dflash2   # références du drafter DFlash2 (fonctions de SGLang)
$PY scripts/shrink_vocab.py IN OUT         # vocabulaire réduit à 4096 → fichiers *-v4k.gguf des tests émulés

# CPU (référence) et GPU :
missile inspect MODEL.gguf                                      # types, octets lus par token
missile generate MODEL.gguf -p "..." [--mtp MTP.gguf --draft 2 --lookup --draft-vocab 32768]  # référence CPU
missile generate QWEN4.gguf -p "..." --loop ADAPTER_DIR             # boucle L12..27 × T (Titus ou Loop4-HC, format reconnu), référence CPU ; `missile run/bench --loop` : Titus seulement
missile generate QWEN4.gguf -p "..." --dflash DFLASH_DIR --draft 7 [--lookup] [--draft-vocab N]   # drafter DFlash2, référence CPU
missile score MODEL.gguf --file TEXTE [--loop DIR] [--patch P.gguf]   # NLL moyen d'un texte (tests/score/*.txt)
missile needle MODEL.gguf --gpus 0,1 --context 1048576 --lengths 32768,262144,1000000   # rappel long contexte (3 aiguilles + calcul) et vitesse
missile needle MODEL.gguf --lengths 600 --save-prompts DIR --prompts-only   # écrit les prompts (pour `generate --raw` ou un autre moteur)
# --patch P.gguf (generate/score/run/bench/needle) : remplace des tenseurs par nom (ex. version « abliterated »)
$PY scripts/fetch_gguf_tensors.py fetch URL P.gguf REGEX      # télécharge seulement certains tenseurs d'un GGUF distant
$PY scripts/fetch_gguf_tensors.py compare URL LOCAL.gguf REGEX   # quels tenseurs diffèrent du modèle local
python3 scripts/bake_gguf_patch.py --libggml LLAMA/build/bin/libggml-base.so bake BASE.gguf P.gguf OUT.gguf   # patch cuit dans une copie, types de la base (pour llama.cpp / llmx)
missile run MODEL.gguf --gpus 0,1 -p "..." [--mtp MTP.gguf]      # MI50 (TP 2 cartes)
missile bench MODEL.gguf --gpus 0,1 [--mtp MTP.gguf] [--parallel 8]   # prefill + décodage tok/s (débit total avec N requêtes à la fois)
missile serve MODEL.gguf --gpus 0,1 --parallel 8 --context 32768 --api-keys keys.txt   # API OpenAI (docs/API.md) ; --cpu = référence CPU
cargo test -p missile-engine --release --test qwen4_emulated -- --test-threads=1    # moteur émulé, Qwen4 (~15 min)
cargo test -p missile-engine --release --test qwen35_emulated -- --test-threads=1   # moteur émulé, Qwen3.8 (~8 min)
cargo test -p missile-engine --release --test qwen4_loop_emulated -- --test-threads=1  # moteur émulé, Looped-Qwen4
cargo test -p missile-engine --release --test batch_emulated -- --test-threads=1   # moteur émulé, plusieurs séquences par pas
```

Mise en route sur la machine MI50 : [`docs/MI50-SETUP.md`](docs/MI50-SETUP.md).

## Conventions

- Une crate = une responsabilité ; modules courts ; constantes nommées ; aucune erreur avalée.
- Toute ressource GPU passe par un type RAII de `missile-hip`.
- Chaque kernel GPU a un équivalent dans la référence CPU et un test qui compare les deux (sur la machine GPU).
- Pas de commit sans demande explicite ; branche de travail `feat/rust-engine`.

## Où on en est

- **Référence CPU** : Qwen4 (`qwen4exp`) et Qwen3.8-27B (`qwen35`) collent à HF (max |Δlogit| 2e-4 et 7e-6) ; les vrais Qwen4-35B-A3B et Qwen3.8-27B (Q4_K_M) répondent juste (27B + MTP k=2 : 6/6 brouillons gardés sur une réponse courte). Mesures MTP / lookup / brouillon réduit dans `docs/RESEARCH.md` §5.1. **Drafter DFlash2** (§5.2) : 7 brouillons par passe, 6,89 tokens/passe sur du code contre 2,70 pour MTP k=2 ; référence CPU seulement, GPU à faire.
- **Kernels gfx906** : pas de 1 à 64 tokens ; GEMV pour le décodage (lignes longues W8/F16/F32 partagées entre les waves d'un bloc), GEMM en tuiles, MoE groupé par expert et attention `vm_attn_prefill` pour les pas de plus de 8 tokens ; chacun testé en émulation contre la référence CPU, aucun scratch.
- **Moteur GPU** (`hybrid`) : Qwen4-35B-A3B et Qwen3.8-27B, 1 ou 2 cartes (TP), prefill par pas de 64, vérification spéculative (MTP, lookup) avec retour arrière GDN, brouillon à vocabulaire réduit, graphes HIP, échantillonnage ; **batching continu** (`hybrid/batch`, jusqu'à 16 séquences par pas, `--parallel`, RESEARCH §11) ; tout testé en émulation (référence CPU + moteur contre lui-même). Les poids sont convertis et envoyés couche par couche (la RAM ne tient jamais tout le modèle).
- **Sur une vraie MI50** (RESEARCH §12 à §12.2, `docs/MI50-SETUP.md`) : sur les mêmes textes, Vega Missile est derrière `llmx` et llama.cpp en lecture du prompt (343 contre ~1 000 tok/s), en MTP (70,8 contre 108,6 pour `llmx`), au 2e tour d'une conversation (pas de cache de préfixe GPU : 14 s contre 0,5-2 s) et à 4 requêtes (128 contre 188) ; à égalité avec llama.cpp en génération simple (64 tok/s), `llmx` faisant 84. Petit modèle identique à la référence CPU, vrai modèle juste. Sprint en cours (`docs/PLAN.md` §4) : cache de préfixe GPU, kernels du prefill, MoE groupé et batching. L'acceptation MTP se mesure sur du texte naturel : le prompt synthétique de `bench` (identifiants pseudo-aléatoires) n'est pas représentatif.
- **Serveur** : `missile serve`, API OpenAI (streaming, outils, réflexion, clés par personne) sur le moteur GPU par lots ou la référence CPU ; voir `docs/API.md`. **L'API en production est servie par `llmx`** avec le modèle OBLITERATED cuit (service systemd `llmx` du conteneur `ia`, `http://192.168.1.32:8080/v1`, int8, `lookup` + MTP à 6 brouillons, 8 séquences, 128K par requête sur une réserve KV partagée de ~160K tokens, cache de conversation ; sert aussi l'agent Hermes `defi-alpha`, clés dans `/etc/llmx/keys.txt`) : `docs/MI50-SETUP.md` §7. Le service `vega-missile` reste installé mais désactivé.
- **Cache de préfixe** (`docs/CACHE.md`) : instantanés en fin de prompt et de réponse, séparés par clé, reprise exacte ; fait dans la référence CPU (`serve --cpu`, `--prefix-cache-mib`), **pas encore sur GPU** (plan dans CACHE.md : garder les slots du batching).
- **Looped-Qwen4** : référence CPU et moteur GPU (`--loop`), ponts validés contre le plugin vLLM, MTP compatible (mesuré) ; voir `docs/RESEARCH.md` §8. **Loop4-HC v3.0** (§8.1) : référence CPU seulement (modes uniforme, Prompt-Split, LoopCD), −0,03 nat sur une réponse de code ; GPU à faire.
- **Variantes et long contexte** : `--patch` applique les tenseurs modifiés d'une version « abliterated » ; `scripts/bake_gguf_patch.py` les cuit dans une copie aux types de la base pour les autres moteurs. À précision égale, l'ablation est neutre sur code et maths et coûte ~1,5-2 % de perplexité sur la prose (§9). Contexte jusqu'à 1M en Q4_K_M (§10), test de rappel `missile needle`.
- **Dépôt** : https://github.com/STOOOKEEE/vega-missile (branche `feat/rust-engine`, où les branches `feat/prefix-cache`, `feat/loop4-hc` et `feat/dflash2` sont fusionnées). Binaire `missile`, crates `missile-*`, kernels préfixés `vm_` / `VM_`.
- **Prochaines étapes GPU** (plans dans CACHE.md, RESEARCH §5.2 et §8.1) : cache de préfixe sur les slots du batching, DFlash2 en kernels, Loop4-HC (attention de profondeur, Prompt-Split par séquence).
- **Pas encore fait** : MoE groupé sur les petits pas (décodage par lots : son ordre de sommation fait dériver un test de `batch_emulated`), pipeline par couches pour le prefill, Qwen3.8-Flash-Next (il faut des kernels IQ2/IQ3 ou des experts sur CPU pour tenir en 64 Go).
- **Machine** : Proxmox sur ASUS B550-F + Ryzen 9 5900X + 32 Go, alimentation Corsair RM850x ; une MI50 dans le slot du bas (PCIe 3.0 x4 par le chipset), démarrage sans GT 710 ; la 2e MI50 attend ses câbles PCIe Corsair. Conteneur LXC `ia` (n° 130, `192.168.1.32`, utilisateur `armand`, dépôt dans `~/vega-missile`, modèles dans `/models`), VM Debian à 16 Go (`192.168.1.51`). Sur l'hôte : `vm-fan-control` (ventilateurs des MI50, canaux 3 et 4) et le gardien thermique `gpu-guard` (arrêt des calculs à 97 °C / 88 °C). Redémarrage brutal le 7 décembre (Machine Check, piste RAM ou réglage d'alimentation : `docs/MI50-SETUP.md`). Open WebUI dans la VM (`/opt/stacks/open-webui`, port 3080, joignable par Tailscale seulement : le pare-feu `docker-fw-lan` de la VM bloque le réseau local).
