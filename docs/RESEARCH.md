# Recherche : inférence Qwen4 / Qwen3.8 sur 2× AMD MI50 32 Go

État au 2026-12-05. Les chiffres viennent des sources citées et ont été mesurés sur leur matériel, pas sur le nôtre (les cartes ne sont pas encore installées). Les lignes marquées « calculé » sont des estimations.

## 1. Le matériel

### 1.1 AMD Instinct MI50 (Vega 20, gfx906, 7 nm)

| Caractéristique | Valeur | Conséquence pour l'inférence |
|---|---|---|
| Unités de calcul | 60 CU × 4 SIMD16, waves de **64** lanes, 1725 MHz max | Réductions sur 64 lanes (DPP, `ds_swizzle`) ; une wave = 64 éléments |
| FP32 / FP16 packé | 13,3 / 26,5 TFLOPS | Le décodage n'est jamais limité par le calcul flottant |
| Entiers | `v_dot4_i32_i8` (sdot4) : 53 TOPS ; `v_dot8_i32_i4` : 106 TOPS ; `v_dot2_f32_f16` | **Arme principale** : poids int8/int4 × activations int8 en un cycle |
| Matrix cores | **Aucun** (MFMA arrive avec gfx908/MI100) | Le prefill reste modeste (~300-1200 tok/s) |
| Mémoire | 32 Go HBM2, 4096 bits, **1024 Go/s** théoriques | **790-835 Go/s** atteints en lecture continue (AL, reinstinct) |
| Caches | L2 4 Mo, L1 16 Ko/CU, LDS 64 Ko/CU, cache d'instructions 32 Ko partagé par 3 CU | Le code des kernels est évincé par le flux de poids : précharger le code en L2 (+2 à 6 %, llmx) |
| Registres | 256 VGPR/lane max ; occupation = 10 waves/SIMD sous 24 VGPR, 4 sous 64, 2 sous 128, **1 au-delà** | Les kernels K-quant naïfs montent à 200+ VGPR → 1 wave/SIMD → bande passante gâchée |
| Lancement d'un kernel | ~4-5 µs par kernel dépendant, même dans un graphe ; ~1-2 µs côté hôte | Avec ~1500 kernels/token (llama.cpp) on perd 7 ms/token : **le vrai goulot** |
| Liens | PCIe 4.0 x16 (**3.0 sur X99** : ~12 Go/s), 2 liens Infinity Fabric (pont rare) | Une somme inter-cartes coûte ~10-40 µs en pratique |
| Puissance | 225 W (ROM workstation) / 300 W (ROM serveur), refroidissement passif | Sans flux d'air elle throttle à 100 °C (1725 → 930 MHz en 60 s) |

Points forts à exploiter :
1. **Bande passante HBM** (1 To/s par carte, 2 To/s à deux) : en décodage batch 1, la vitesse ≈ octets lus par token / bande passante.
2. **Produits scalaires entiers** sdot4 : poids quantifiés × activations quantifiées en int8, sans conversion flottante coûteuse.
3. **64 Go de VRAM** à deux cartes : Qwen4-35B-A3B tient en **Q8_0** (37,3 Go), quasi sans perte.

Points faibles à contourner :
1. Coût fixe par kernel → fusionner agressivement, rejouer un `hipGraph` par token.
2. Pas de matrix cores → prefill limité ; pas grave pour un usage chat/agent.
3. ROCm a abandonné gfx906 (6.4+ ; rocBLAS 7.x n'a plus de kernels gfx906) → **aucune bibliothèque AMD**, nos propres kernels, compilés par n'importe quel clang AMDGPU.
4. PCIe 3.0 sur X99 et pas de P2P par défaut → sommes inter-cartes lentes (voir 1.2).

### 1.2 La plateforme X99 + Xeon E5-2680 v4

- 40 lignes PCIe 3.0 sur le CPU : les deux cartes peuvent être en x16 si la carte mère câble deux slots sur le CPU.
- **P2P GPU↔GPU** : deux retours indépendants sur X99 montrent qu'il ne marche qu'après avoir déplacé **MMIOH Base sous 16 TiB** dans le BIOS (Vega 20 a un masque DMA de 44 bits ; le firmware place les BAR vers 56 TiB). Sans ça, le tensor split passe de 79 à 38,5 tok/s ([JeanP00l/mi50-qwen3.8-fast](https://github.com/JeanP00l/mi50-qwen3.8-fast), [DByte308/mi50-p2p-fixes](https://github.com/DByte308/mi50-p2p-fixes)). Forcer un masque 48 bits « marche » mais **corrompt les données en silence**.
- Large BAR (si la ROM l'expose) : +18 % mesuré.
- **Proxmox** : le serveur actuel (`pve`) est un hôte Proxmox (VM `debian-docker` sans GPU). Le passthrough Vega 20 vers une VM souffre du « reset bug » ; il est plus simple de donner `/dev/kfd` et `/dev/dri` à un **conteneur LXC** (ou d'installer ROCm sur l'hôte). À vérifier au montage : `pve` voit aujourd'hui 31 Go de RAM et aucune MI50 (`lspci`).
- ROCm qui marche sur gfx906 aujourd'hui : 7.1.1 ou 7.2.x avec `HSA_OVERRIDE_GFX_VERSION=9.0.6`, ou l'image communautaire `mixa3607/rocm-gfx906:7.14-complete`. ROCm 6.3 a des blocages dans les all-reduce.

## 2. Les modèles

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.8-27B |
|---|---|---|---|
| Arch GGUF | `qwen4exp` | `qwen4exp` | `qwen35` |
| Couches | 40 = 10 × (3 GDN + 1 QSA) | 48 = 12 × (3 GDN + 1 QSA) | 64 = 16 × (3 GDN + 1 attention) |
| Largeur | 2048 | 2560 | 5120 |
| MoE | 256 experts, top-8 + 1 partagé, 512 de large | 512 experts, top-10 + 1 partagé | dense, FFN 17408 |
| Résidu | **4 flux** (Gated Residual, rang bas 256) | 4 flux (rang 320) | 1 flux |
| N-gram (PLE) | 20 G paramètres, 16 lignes × 128 lues/token, couche 1 | 51 G paramètres | — |
| MTP | 1 couche QSA + MoE (fichier séparé `mtp-*.gguf`) | 1 couche | 1 couche |
| Paramètres actifs/token | ~3,2-3,3 G (calculé) | ~6 G | 27 G |

Sources : configs HF ([Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json), [Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json), [27B](https://huggingface.co/Qwen/Qwen3.8-27B/raw/main/config.json)), rapport technique `QwenLM/Qwen4/tech_report.pdf`, `transformers` (`modeling_qwen4_moe.py`), `llama.cpp/src/models/qwen4exp.cpp`.

Éléments nouveaux de Qwen4 (par rapport à Qwen3.5/3.6) :
- **Gated Residual (GR)** : le résidu a 4 branches de 2048 ; chaque sous-couche lit `x = moyenne_s(σ(W_up·silu(W_down·norm(R)/4)) ⊙ norm(R_s))` et écrit `R_s += 2σ(W_inject·norm(R)/4)_s · y`. Coût : ~8,4 M paramètres et 2 petits GEMV dépendants par sous-couche.
- **QSA** (Qwen Sparse Attention) : un indexeur (4 têtes × 128, clés moyennées par blocs de 4) choisit 512 blocs (2048 tokens) + la queue. Sous 2051 tokens de contexte, c'est une attention dense ordinaire.
- **N-gram embedding** : hachage des 2-grammes et 3-grammes (`(t·m0) ^ (t₋₁·m1) [^ (t₋₂·m2)] mod premier`), 16 lignes lues dans une table de 160 M lignes. La table peut **rester en RAM hôte** : 2-4 Ko/token à copier.
- **MTP** entraîné multi-pas : longueur moyenne acceptée ~4,07 en 4 pas sur Flash-Next (rapport technique, tableau 4) ; vLLM mesure 2,25 tokens acceptés pour 3 brouillons sur Qwen4.

### 2.1 Budget mémoire par token, Qwen4-35B-A3B (calculé)

| Bloc | Paramètres lus/token |
|---|---|
| 30 couches GDN (qkv+z 2048→12288, β/α, sortie 4096→2048) | ~1,01 G |
| 10 couches QSA (q+porte 2048→8192, k, v, sortie, indexeur) | ~0,29 G |
| Gated Residual (2 par couche + tête) | ~0,34 G |
| Experts routés (8 × 3 × 2048 × 512 × 40) | ~1,01 G |
| Expert partagé + routeur | ~0,15 G |
| Tête de sortie (248320 × 2048) | ~0,51 G |
| **Total** | **~3,3 G**, dont **~65 % hors experts** |

| Format des poids | Octets/token | Plafond théorique 1 carte à 800 Go/s | 2 cartes en TP |
|---|---|---|---|
| Q4_K_M (~4,9 bpw) | ~2,0 Go | ~400 tok/s | ~800 tok/s |
| Q8_0 (8,5 bpw) | ~3,5 Go | ~230 tok/s | ~460 tok/s |

Mesuré par `missile inspect` sur le vrai fichier ggml-org `Qwen4-35B-A3B-Q4_K_M` : **3,05 GiB lus par token**, et non ~2 Go. Ce fichier ne met en Q4_K que les experts ; les poids hors experts sont en Q8_0, et le Gated Residual en BF16. Plafond à 800 Go/s : 244 tok/s sur une carte, 489 sur deux. Le choix du GGUF compte donc autant que les kernels : requantifier les projections GDN, la tête et le GR en 4-5 bits fait gagner environ un tiers des octets, au prix de la qualité. C'est à mesurer (KLD) quand les cartes seront là.

En plus : l'état GDN f32 (30 × 32 têtes × 128 × 128 × 4 o = 63 Mo, lu et réécrit à chaque token, soit ~126 Mo/token) et le KV des 10 couches QSA.

**Constat central** : les moteurs actuels font 60-75 tok/s sur une MI50 avec ce modèle, soit **15-20 % du plafond**. Le temps part dans les lancements de kernels, les petits GEMV mal occupés et les synchronisations, pas dans la HBM. C'est exactement ce que dit le blog vLLM (« Small Model, Exposed Overhead ») même sur B300.

## 3. Ce qui existe

### 3.1 Moteurs et mesures sur MI50

| Modèle | Moteur | Matériel | Décodage | Source |
|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL | llama.cpp amont | 1× MI50 | 60,6 tok/s | [ruby-gfx906#4](https://github.com/G0ldd1/ruby-gfx906/discussions/4) |
| Qwen4-35B-A3B UD-Q4_K_XL | llamacpp-gfx906-furnace | 1× MI50 | 75,1 ; **96-100 avec MTP n=2** (70 % acceptés) | [furnace QWEN4.md](https://raw.githubusercontent.com/sixvolts/llamacpp-gfx906-furnace/gfx906-perf/QWEN4.md) |
| Qwen4-35B-A3B Q4_K_M | llmx (ROCm) | 2× MI50 | 70,0 tok/s | llmx `docs/STATUS.md` |
| Qwen4-35B-A3B Q4_K_M | llmx (Vulkan, layer split) | 2× MI50 | 79 ; 95 avec MTP | [mxxm-t GGUF](https://huggingface.co/mxxm-t/Qwen4-35B-A3B-GGUF) |
| Qwen3.6-35B-A3B Q4_K_M | llmx | 1 → 2× MI50 (TP) | 102,5 → 117,0 | llmx `docs/DEVICE-TUNING.md` |
| Qwen3.6-35B-A3B UD-Q4_K_XL int8 | llmx | 1× MI50 | 144 ; **228 avec MTP k=7** | llmx `docs/DEVICE-TUNING.md` |
| Qwen3.6-35B-A3B | reinstinct (**Rust + HIP**) | 1× MI50 300 W | 92,7 | [sixvolts/reinstinct](https://github.com/sixvolts/reinstinct) |
| Qwen3.8-27B Q8_0 int8 | llmx | 1 / 2 / 4× MI50 (TP) | 26,8 / 47,7 / 75,3 | llmx `docs/STATUS.md` |
| Qwen3.8-27B Q8_0 | AlwaysLearning (DFlash2) | 2× MI50 | **75,1** | [gfx906-llama-cpp](https://github.com/AlwaysLearning-dev/gfx906-llama-cpp) |
| Qwen3.8-Flash-Next IQ1_M | Strata | 2× MI50 16 Go | 50,1 | Strata `docs/bench-results` |
| Qwen3.8-Flash-Next UD-Q4_K_XL | llmx 2×2 (4 cartes) + MTP | 4× MI50 | 83,9 ; 277 en édition de code (lookup) | llmx `docs/STATUS.md` |

Le projet V100 cité : **NInfer** ([geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100)), moteur C++/CUDA, Qwen3.8-27B NVFP4 + MTP sur une V100 : 67,7 tok/s sur texte varié à 2K (MTP K=3, 60 % acceptés), 219 tok/s sur un corpus synthétique favorable. Idée clé reprise : le flux de poids est lu **une fois** pour toutes les lignes de vérification.

### 3.2 llmx (la base demandée)

[mxxm-t/llmx](https://github.com/mxxm-t/llmx), C++ sans dépendance, MIT, ~79 000 lignes (hors shaders). Déjà : Qwen4/Flash-Next (`qwen4exp`), ROCm gfx906, tensor split, MTP, lookup, serveur OpenAI. Leçons réutilisables (`docs/DEVICE-TUNING.md`, 1369 lignes de mesures) :
- runtime HIP ouvert par `dlopen`, code objects compilés à l'avance, `hipModuleLaunchKernel` ;
- poids Q8_0 en « plans séparés » (codes / échelles), activations en int8, `sdot4`, réductions DPP ;
- MoE fusionné (13 → 3 lancements), projections groupées (253 → 145 lancements, ×2,7 sur un 8B) ;
- somme inter-cartes par écriture P2P + drapeau : 12 µs en isolé, 22-37 µs en réel (attente du membre lent) ;
- retour arrière du GDN après rejet de brouillons : on rejoue seulement conv + récurrence des lignes acceptées (< 5 % d'un pas) ;
- échecs documentés : kernels persistants à barrière de grille, stores non temporels, prefetch spéculatif d'experts.

### 3.3 Strata

[Niko1221/Strata](https://github.com/Niko1221/Strata), C++/CUDA (MIT) avec un build gfx906 communautaire. Fait tourner Flash-Next (125B) sur des GPU grand public : experts dans la RAM « pinned », **cache d'experts** dans la VRAM restante, experts manquants calculés par le CPU en parallèle, table n-gram lue sur SSD, MTP + lookup, `--pipeline-windows 2` (+36 % sur 2 MI50). Pour nous :
- Qwen4-35B-A3B tient entièrement en VRAM : l'offload n'apporte rien.
- **Flash-Next en Q4 ne tient pas** dans 64 Go : IQ2_XS/IQ3_XXS (35-43 Go d'experts) tiennent ; au-delà il faut le cache d'experts de Strata.

## 4. Tensor parallelism sur 2 MI50

- **Ce qui se répartit** : têtes d'attention et de GDN, lignes de q/k/v/qkvz, colonnes des sorties, lignes des experts (chaque carte prend la moitié des 512 colonnes de chaque expert : charge équilibrée, contrairement à l'expert parallelism), tête de sortie par tranches du vocabulaire.
- **Ce qui est répliqué** : le résidu à 4 flux (4 × 2048 floats) et les petits GEMV du Gated Residual (on peut aussi les découper, au prix d'une somme de plus).
- **Sommes par token** : 2 par couche (sortie du mixer, sortie du MoE) = **80**. À 10-15 µs chacune avec P2P bien fait : ~1 ms/token. Sans P2P (repli par mémoire hôte) : ×2-3.
- Gain attendu : llmx mesure ×1,14 sur Qwen3.6-35B-A3B (102 → 117) et ×1,78 sur le 27B dense. **Le TP aide surtout quand les kernels sont déjà rapides** : sur un petit MoE, il faut d'abord réduire le nombre de lancements.

## 5. Décodage spéculatif

| Méthode | Mesure | Source |
|---|---|---|
| MTP n=1 / 2 / 3, Qwen4, 1 MI50 | 92,1 / 96,0 / 83,4 tok/s (91 / 70 / 52 % acceptés) | furnace |
| MTP k=7, Qwen3.6-35B-A3B | 144 → 228 tok/s | llmx |
| MTP, Qwen3.8-27B | ×1,5-2,3 | llmx, Martin1701, Ruby |
| DFlash2 (brouillon par blocs), 27B, 2 MI50 | 49,6 → 75,1 tok/s | AlwaysLearning |
| Lookup (n-gram du prompt), édition de code | jusqu'à 277 tok/s sur Flash-Next | llmx |

Ce qui limite : (1) la vérification étroite coûte 1,6-1,9× un pas simple si le kernel n'est pas fait pour plusieurs colonnes ; (2) l'union des experts : 4 tokens lisent ~2,5× les experts d'un seul ; (3) l'état GDN doit pouvoir revenir en arrière (instantanés par token) ; (4) les allers-retours hôte (logits copiés, échantillonnage CPU sur 248K de vocabulaire).

### 5.1 Profondeur MTP mesurée sur le vrai Qwen4-35B-A3B (missile, référence CPU)

Q4_K_M ggml-org + `mtp-Qwen4-35B-A3B-Q8_0.gguf`, greedy, brouillons enchaînés jusqu'à 7 (la tête MTP est réutilisée à chaque profondeur). Acceptation conditionnelle (tous les brouillons précédents gardés) :

| Profondeur | d1 | d2 | d3 | d4+ | tokens/passe (k=7) |
|---|---|---|---|---|---|
| Code Python (21 passes) | 100 % | 71 % | 21 % | ~0 | 2,95 |
| Texte anglais (42 passes) | 86 % | 42 % | 20 % | 0 % | 2,29 |

Modèle de coût sur MI50 (calculé) : vérifier `T` tokens lit les poids hors experts une fois mais `256·(1−(1−8/256)^T)` experts distincts par couche (8 → 58 pour T=8), soit ~1,25 / 1,5 / 1,74 / 2,6 pas pour T = 2 / 3 / 4 / 8 ; chaque brouillon MTP coûte ~0,2 pas (dont la tête de sortie de 248K tokens). Gain attendu : k=1 ×1,25-1,35, **k=2 ×1,13-1,38**, k=3 ×0,94-1,18, k=7 ×0,7 (plus lent que sans spéculatif). D'où : **k=2 par défaut**, tête de brouillon à vocabulaire réduit (brouillon ~0,08 pas → k=2 vers ×1,35-1,6), lookup n-gram en plus sur le texte répétitif.

**Lookup + MTP mesuré** (même modèle, `missile generate --lookup --mtp … --draft 2`). Le lookup propose jusqu'à 7 tokens repris du contexte ; sans répétition, c'est le MTP k=2 qui prend le relais. Sur une édition de code (ajouter des annotations de type à une fonction de 13 lignes) : **4,55 tokens par passe**, 110 brouillons gardés sur 147. Acceptation par profondeur : d1 94 %, d2 72 %, d3 93 %, d4 86 %, d5-d6 100 %, d7 83 %. Sur ce genre de texte, une vérification de 8 tokens est donc rentable, alors qu'elle ne l'est pas avec le MTP seul.

**Tête de brouillon à vocabulaire réduit mesurée** (même modèle, `--draft 3 --draft-vocab N`, fonction Fibonacci en Python, 96 tokens). Le MTP ne choisit que parmi les N premiers ids (les ids BPE suivent à peu près la fréquence) ; la vérification reste sur le vocabulaire complet, la sortie ne change donc pas.

| Vocabulaire du brouillon | d1 | d2 | d3 | tokens/passe |
|---|---|---|---|---|
| 248 320 (complet) | 89 % | 68 % | 43 % | 2,74 |
| 32 768 | 89 % | 58 % | 37 % | 2,59 |
| 16 384 | 86 % | 62 % | 35 % | 2,59 |

On perd ~5 % de tokens par passe, mais la projection du brouillon lit 7,6× moins d'octets (32K lignes au lieu de 248K). Estimation (non mesurée sur GPU) : le coût d'un brouillon passe de ~0,2 à ~0,08 pas, soit ~+20-25 % de débit pour k=2-3. `missile run --draft-vocab 32768` l'active.

### 5.2 Drafter DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, référence CPU)

Petit modèle séparé (5 couches denses à fenêtre glissante de 2048, 754 Mo en BF16) qui propose **7 tokens en une seule passe** : il lit l'entrée de l'attention des couches 20, 24, 28, 32 et 36 de la cible pour chaque position vérifiée, traite un bloc de 8 lignes (le prochain token, puis 7 `<|MASK|>`), garde 16 candidats par position via la tête de la cible, et un sélecteur de rang 256 suit le meilleur chemin. Calcul établi à partir de SGLang et qwengine ; parité avec les fonctions de SGLang ≤ 7e-6 sur les vrais poids. `missile generate --dflash DIR --draft 7 [--lookup] [--draft-vocab N]`.

Mesuré sur le vrai Q4_K_M (greedy ; sortie identique au glouton simple dans les 10 cas) :

| | Code (Fibonacci, 9 passes) | Texte (« why the sky is blue », 35 passes) |
|---|---|---|
| **DFlash k=7** | **6,89** tokens/passe | **2,74** |
| DFlash k=7, vocabulaire 32K | 5,64 | 2,34 |
| MTP k=2 | 2,70 | 2,18 |
| MTP k=3 | 2,82 | 2,29 |

Coût calculé sur MI50 : une passe DFlash ≈ 0,25 pas (0,27 Gio de poids W8 + la tête de sortie lue une fois pour les 7 lignes), quel que soit k ; un brouillon MTP ≈ 0,2 pas chacun. Gain estimé contre le décodage simple : code ×2,4-3,0 (MTP k=2 : ×1,4-1,5), texte ×1,3-1,4 avec k=2-3 (MTP : ×1,24). **Adapter k à l'acceptation observée** (7 sur du code, 2-3 sur du texte). Petits échantillons ; greedy seulement (la vérification avec échantillonnage n'est pas faite). GPU à faire : réutilise `vm_gemv`/`vm_gemm`, `vm_attn_*` avec une borne de fenêtre ; 3 nouveaux kernels (convolution, `silu_mul`, sélecteur) ; ~0,3 Go par carte, copié sur les 2 cartes ; 10 Mo de K/V par séquence.

## 5bis. Prompt processing (prefill)

Mesures publiques : Qwen4-35B-A3B sur 1 MI50 pp512 = 1152 (llama.cpp) / 861-1120 (furnace) ; Qwen3.6-35B-A3B : llmx 1465-1561 sur 1 MI50, **2516 en pipeline par couches sur 2 MI50** (×1,61), 2490 en tensor width 2 ; une R9700 (RDNA4, WMMA) fait 2650-2790. Le prefill est limité par le **calcul** (VALUBusy 80-85 %), pas la mémoire.

Ce qui est transférable de RDNA4 sans matrix cores : (1) accumuler les sous-échelles Q4_K en **entier** et convertir une fois par super-bloc (la fin de calcul flottante prend 28 % des instructions de la tuile Q4_K int8 de llmx) ; (2) bannir tout débordement de registres (PR llama.cpp #25940 : ×1,9 sur Q6_K) ; (3) tuiles réglées par type et par taille de batch. Non transférable : WMMA, rocWMMA, hipBLASLt.

Plan pour `missile`, par gain attendu (sources : llmx `DEVICE-TUNING.md`, reinstinct, furnace) :
1. **MoE groupé** : trier les tokens par expert puis un GEMM int8 par expert, chunk de 1024-2048 tokens pour dépasser ~18 lignes par expert (seuil où le calcul domine) : ×1,6-2,1.
2. **Pipeline par couches sur les 2 cartes** pour le prefill (pas de tensor parallelism : trop de sommes sur PCIe 3.0), copies d'entrée asynchrones : ×1,6.
3. **Tuile GEMM `v_dot4` 64×64**, ≤ 84 VGPR, LDS avec padding, sous-échelles en entier : tuiles int8 ×1,4 sur f16, +10-25 % de plus.
4. Poids repackés (déjà le cas : W8/W4 en plans) : +12-50 % mesuré ailleurs.
5. Attention QSA en prefill qui ne lit que les clés choisies (×1,85 à 48K chez furnace).
6. **GDN : garder la récurrence** (la forme par blocs WY n'apporte rien sans matrix cores, mesuré par llmx) ; elle pèse 3-5 % du prefill.

**Fait dans `missile`** (point 3, plus les pas longs) : les kernels acceptent des pas de 1 à 64 tokens. Au-delà de 8 tokens, les projections W8/W4 passent par `vm_gemm` (tuile 64 lignes × 64 tokens, `sdot4`, LDS avec padding, 76 VGPR sans spill) ; les rares matrices F16/F32 (mixeurs du résidu, routeur) passent par paquets de 8 tokens dans le GEMV. Le prompt est donc traité par pas de 64 tokens. Restent à faire : MoE groupé par expert (point 1) et pipeline par couches (point 2). Aucun débit de prefill n'est mesuré (pas de GPU).

## 6. Stratégie retenue pour `missile`

Par gain attendu décroissant :

1. **Moins de kernels** : ~8-10 kernels fusionnés par couche (GR lecture, projections fusionnées, pas GDN complet, sortie + injection, routeur + top-k dans le dernier bloc, experts gate/up + SwiGLU, experts down + somme pondérée + injection), le tout rejoué en `hipGraph`. Objectif < 450 lancements/token contre ~1500 pour llama.cpp.
2. **GEMV à ≥ 75 % de la HBM** : repack au chargement vers des formats « gfx906 » (codes int8/int4 + échelles par 32 en plans séparés, padding anti-aliasing), activations quantifiées en int8 une seule fois, `sdot4`, réductions DPP, ≤ 64 VGPR.
3. **Tensor parallelism 2 cartes** avec somme intégrée au kernel producteur (écriture P2P + drapeau ; repli par mémoire hôte fine-grained si le BIOS ne permet pas le P2P).
4. **MTP** (k adaptatif 1-3) avec vérification multi-colonnes qui lit les poids une fois, et instantanés GDN par token.
5. **Lookup** en plus du MTP pour le code et l'édition.
6. Table n-gram en RAM hôte (Q8_0), lignes préchargées dès que les tokens sont connus.
7. Réglages carte : ROM 300 W, mémoire à 1125 MHz (+10 %), ventilation forcée.

Objectifs réalistes pour Qwen4-35B-A3B sur 2× MI50 (estimation, à mesurer) :

| Configuration | Estimation |
|---|---|
| Sans brouillon, Q4_K_M, TP 2 | 130-170 tok/s |
| MTP k=2-3 | 180-250 tok/s |
| Lookup + MTP sur du code ou de l'édition | 250-350 tok/s |

**100 tok/s est atteignable** ; **300 tok/s par requête en texte libre est au-delà de ce qu'on sait faire aujourd'hui** sur ce matériel (le B300 de vLLM fait 514 tok/s). 300 est plausible sur du texte répétitif (code, édition) grâce au lookup.

## 7. Pourquoi Rust, et ce qu'il n'apporte pas

- Rust sécurise l'hôte : chaque ressource GPU (buffer, stream, graphe, module) est libérée par `Drop`, pas de fuite ni de double libération, concurrence vérifiée à la compilation.
- La **vitesse vient des kernels** (HIP C++), du nombre de lancements et des sommes inter-cartes. Rust n'y change rien : le code device reste du HIP compilé par clang. reinstinct a fait le même choix (Rust + HIP) et bat llama.cpp de 20-36 % sur MI50.

## 8. Looped-Qwen4-35B-A3B (profondeur récurrente, décembre 2026)

Sources : [blog](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/), [code](https://github.com/jasontitus/loopedqwen), [poids](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (MIT).

**Principe.** Les couches du milieu `L12..27` (12 GDN + 4 QSA) tournent T fois par token. Le prélude `L0..11` (avec la PLE), la coda `L28..39` et la tête tournent une fois. Le modèle de base n'est pas modifié. Seuls de petits ponts sont appris (22,8 Mo, 11,4 M paramètres) :
- avant chaque passe supplémentaire, une « entrée » mélange la sortie du prélude (l'ancre) et la sortie du cœur à la passe précédente : `a + g_s⊙(ŝ − a) + g_m⊙δ`, avec δ un projecteur de rang 128 ;
- devant les 4 couches QSA du cœur, un « mixeur » ajoute un message de rang 128 issu de la passe précédente ;
- chaque passe a ses propres états GDN et ses propres caches KV.

Les portes apprises sont minuscules : g_s ≈ ±3 %, g_m ≈ 0,15 %, γ ≈ 0,1 %. La passe suivante reçoit donc ~97 % de l'ancre.

**Gains annoncés** (vLLM, FP8, une seule passe d'évaluation avec échantillonnage) : LiveCodeBench v6 48,3 → 66,7 % (+14/−3 problèmes appariés), AIME24 +2 problèmes, AIME25 +1, moyenne de 8 suites +5,7 points. Le contrôle `d=1` est mathématiquement identique au modèle de base, mais il s'en écarte déjà de −8 à +12 points selon la suite. C'est donc l'ordre de grandeur du bruit d'évaluation : seul le gain sur LiveCodeBench le dépasse nettement. Mesuré sur leurs propres données, le NLL de validation passe de 0,162 à 0,1545. Les auteurs notent aussi que l'erreur de quantification 4 bits se cumule sur les passes ; l'effet sur notre Q4_K_M n'est pas mesuré.

**Coût calculé** (octets lus par token, GGUF Q4_K_M ggml-org) : le cœur pèse 1,01 Gio sur 3,05. T=2 → 4,05 Gio (×1,33), T=3 → 5,06 Gio (×1,66). Le décodage est limité par la bande passante, donc sans brouillon : −25 % (T=2) et −40 % (T=3). En TP 2, il faut aussi 2 sommes entre cartes de plus par couche et par passe (80 → 144 par token à T=3). On ne peut pas fusionner les passes, puisque la passe p a besoin de la sortie de la passe p−1.

**Mesuré dans `missile`** (référence CPU, `missile generate --loop DIR`, vrai Q4_K_M + MTP Q8_0, prompt Fibonacci, 96 tokens) :

| Config | Tokens / passe (MTP k=3) | d1 | d2 | d3 |
|---|---|---|---|---|
| Base | 2,74 | 89 % | 68 % | 43 % |
| Bouclé T=2 | 2,74 | 89 % | 77 % | 25 % |
| Bouclé T=3 | 2,67 | 89 % | 72 % | 22 % |

La tête MTP d'origine reste aussi bonne sur le modèle bouclé : la sortie finale du tronc bouge peu. La sortie avec MTP est identique à la sortie bouclée sans MTP (vérification exacte). Les ponts Rust collent aux modules torch du plugin vLLM à 1e-6 (`crates/model/tests/qwen4_loop.rs`).

**Avec le MTP** (modèle de coût du §5.1, estimation) : vérifier k+1 tokens lit les poids du cœur une fois par passe pour tous ces tokens, ce qui amortit la boucle. T=2 + MTP fait environ la vitesse du modèle de base sans brouillon, T=3 + MTP environ 80 %. Sur 2 MI50 (non mesuré) : base + MTP 180-250 tok/s, T=2 + MTP ~140-200, T=3 + MTP ~110-160.

**Intégration GPU** (à faire) : 1 nouveau kernel (RMS par flux + mélange), les projections de rang 128 dans le GEMV existant, une `LayerMemory` par passe pour les 16 couches du cœur, et des tampons pour l'ancre et la sortie de la passe précédente. Mémoire en plus (T=3, réparti sur les 2 cartes) : ~0,4 Gio d'états GDN avec instantanés, ~0,7 Gio de KV f16 et de clés d'indexeur à 32K, 23 Mo de ponts. La profondeur peut se choisir par requête (T=1 donne exactement le modèle de base).

**Q4 ou Q8_0 sur les cartes ?** Le modèle non quantifié (BF16, ~70 Go) ne tient pas sur 2 × 32 Go. Mais les octets lus par token sont dominés par la partie dense (attention, GDN, expert partagé, tête), que le Q4_K_M de ggml-org garde déjà en Q8_0/BF16 : seuls 8 experts sur 256 sont lus par token. Dans notre format GPU (calculé à partir des en-têtes GGUF) :

| Fichier | Lu par token | Poids sur GPU |
|---|---|---|
| ggml-org Q4_K_M | 3,11 Gio | 21,8 Gio |
| Tout Q8_0 | 3,36 Gio (+8 %) | 34,7 Gio |

Le Q8_0 ne coûte donc que ~8 % de vitesse et tient sur les 2 cartes (17 Gio chacune). C'est la précision la plus proche du FP8 des auteurs de la boucle, mais le contexte maximal devient 512K (§10).

**NLL mesuré sur notre Q4** (`missile score`, textes `tests/score/`, référence CPU) :

| | Code (462 tokens) | Maths (521 tokens) |
|---|---|---|
| Base | 1,2500 | 0,8778 |
| Bouclé T=2 | 1,2511 (+0,001) | 0,8678 (−0,010) |
| Bouclé T=3 | 1,2512 (+0,001) | 0,8684 (−0,009) |

La boucle tourne sur le Q4 sans rien casser ; elle aide un peu sur le texte de maths et ne change rien sur le code. Les auteurs mesurent −0,0076 nat sur leurs propres données de validation (proches de celles d'entraînement). Deux textes que j'ai écrits, c'est trop peu pour conclure à un gain réel : il faudra les vrais benchmarks (LiveCodeBench, AIME) sur les MI50.

**Dans le moteur GPU** (`missile run/bench --loop DIR`) : un kernel `vm_loop_mix` (RMS par flux et mélange, 15 VGPR), des projections de rang 128 en f16 dans le GEMV, une mémoire par passe. Vérifié en émulation :
- portes fermées : bit pour bit égal au moteur sans boucle ;
- pas de 1 contre pas de 4 et 12 : mêmes logits ;
- 2 cartes : 1 % d'écart ;
- MTP : sortie identique à la sortie sans MTP ;
- `reset` : redonne les mêmes logits.

### 8.1 Loop4-HC v3.0 (0xBakeer)

Source : [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B), adaptateur de 33 Mo sans LoRA. Même cœur que Titus (L12..27 répété T fois, une mémoire par passe), ponts différents :
- **entrée de chaque passe (« Depth-AttnRes »)** : attention de profondeur (d=64) sur l'ancre et les sorties du cœur des passes précédentes, puis `a + tanh(g_open)·(s̃ − a) + tanh(g_mix)·δ`, avec `δ` une projection de rang 128 ;
- **mixeurs après** les couches QSA 15/19/23/27 (Titus : avant) ;
- **Prompt-Split** : le prompt tourne en T=1 (exactement le modèle de base), la génération boucle à partir d'une copie de la mémoire du cœur ;
- **LoopCD-Hidden** : `m_T + ω(m_T − m_0)`, ω = 0,15 conseillé.

Référence CPU (`--loop DIR` reconnaît le format) vérifiée contre leurs modules vLLM et leur code d'entraînement (≤ 3e-6). **NLL sur notre Q4** (`missile score` donne aussi le NLL de la réponse seule) :

| | Code, texte | Code, réponse | Maths, texte | Maths, réponse |
|---|---|---|---|---|
| Base | 1,2500 | 0,9604 | 0,8778 | 0,6547 |
| Titus T=3 | 1,2512 | – | 0,8684 | – |
| Loop4-HC T=3 uniforme | 1,2358 | 0,9302 (−0,030) | 0,8954 | 0,6597 (+0,005) |
| **Loop4-HC Prompt-Split T=3** | **1,2229** | 0,9308 (−0,030) | 0,8826 | 0,6598 (+0,005) |
| Prompt-Split T=3 + LoopCD | 1,2221 | 0,9299 (−0,031) | 0,8805 | 0,6576 (+0,003) |

- Le mode uniforme dégrade les tokens du prompt (+0,16 à +0,19 nat par token) ; le Prompt-Split l'évite et donne la même réponse : c'est le mode à garder. Son prefill coûte comme la base.
- MTP k=3 (prompt Fibonacci, même réponse de 62 tokens) : base 2,82 tokens/passe, uniforme T=3 2,58, Prompt-Split T=3 2,70.
- Octets par token généré : T=3 = 5,13 Gio (×1,68 de la base, ~−40 % de débit sans MTP), comme Titus ; les ponts lisent 34 Mo par passe.
- **Leurs chiffres publiés** : moyenne 81,02 contre 80,29 sur 681 problèmes (écart-type de la différence ~2,6 points : bruit) ; LCB Hard 14/33 contre 12/33 (p ≥ 0,5) ; GPQA 43,9 → 51,0 sur 198 (p ≈ 0,16 non apparié, meilleur de 9 benchmarks) ; −5,9 % de tokens de réflexion (dans le bruit avec n = 30). Rien n'est établi au-delà du bruit ; notre −0,03 nat sur la réponse de code est un signal faible mais cohérent. À trancher par l'A/B sur les MI50.
- **Pas encore sur GPU** : il faut un kernel d'attention de profondeur (`vm_depth_attn`), les mixeurs après les couches, un drapeau « en boucle » par séquence pour le Prompt-Split dans le batching ; `missile run/serve --gpus --loop` ne prend que Titus pour l'instant.

## 9. Qwen4-35B-A3B-OBLITERATED (refus retirés)

Source : [OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) (Apache-2.0). Méthode sans fine-tuning : la direction « refus » est retirée des projections de sortie, puis 37 tokens de formules de refus sont atténués dans la tête.

**Ce qui change vraiment** : j'ai comparé octet par octet leur Q8_0 au nôtre (`scripts/fetch_gguf_tensors.py compare`). Seuls `ssm_out`, `attn_output`, `ffn_down_shexp`, `ffn_down_exps` des couches 6 à 39 et `output.weight` diffèrent ; les couches 3 et 5 et les projections d'entrée sont identiques. Mêmes formes, même architecture : **même vitesse**, à format égal. Leur propre Q4_K_M ne suit pas le même mélange de types que celui de ggml-org : les parties denses y sont en Q4_K au lieu de Q8_0/BF16, soit 2,47 Gio lus par token au lieu de 3,11. Il est plus rapide mais moins précis ; je ne le recommande pas tel quel.

**Dans `missile`** : `--patch FICHIER.gguf` remplace des tenseurs par nom. `fetch_gguf_tensors.py fetch` télécharge seulement les 103 tenseurs modifiés de leur Q8_0 (10 Go au lieu de 55) et les applique sur notre Q4_K_M.

**NLL mesuré** (CPU, `tests/score/`, plus bas = mieux) :

| Texte | Base | Boucle T=3 | OBLITERATED | OBLITERATED + T=3 |
|---|---|---|---|---|
| Code | 1,2500 | 1,2512 | 1,2289 | 1,2295 |
| Maths | 0,8778 | 0,8684 | 0,8799 | 0,8817 |

À lire avec prudence :
- le patch met les `ffn_down_exps` en Q8_0 au lieu de Q4_K, donc le −0,021 sur le code pouvait venir de la précision et non de l'ablation. **Contrôle fait le 7 décembre** (ci-dessous) : à précision égale, l'ablation ne gagne rien sur le code, le −0,021 venait bien du Q8_0 ;
- la boucle se combine techniquement avec l'OBLITERATED, mais son gain sur les maths disparaît (+0,004 au lieu de −0,009). C'est attendu : l'adaptateur a été entraîné sur le modèle d'origine ;
- deux textes ne font pas un benchmark. Leurs chiffres publiés (HumanEval +3,7 points en greedy, MMLU-Pro +0,7 à +1,4) portent sur de petits échantillons, notés en partie par un autre modèle.

**Version « cuite » pour llama.cpp et `llmx`** (7 décembre 2026). Ces moteurs n'ont pas `--patch` : `scripts/bake_gguf_patch.py` écrit une copie de notre Q4_K_M où les 103 tenseurs du patch prennent le type de la base (69 en Q8_0 copiés tels quels, 34 `ffn_down_exps` requantifiés en Q4_K par le quantificateur de ggml, sans imatrix comme ggml-org). Même taille et même vitesse que la base. Contrôle de l'outil sur les `ffn_down_exps` d'origine en Q8_0 : 7,31 % d'erreur RMS relative en Q4_K, contre 7,33 % pour le Q4_K de ggml-org.

NLL moyen par `llmx perplexity` (int8, une MI50), base contre OBLITERATED cuit, mêmes types partout :

| Texte | Base | OBLITERATED | Écart |
|---|---|---|---|
| Code (`tests/score/code.txt`) | 1,2371 | 1,2381 | +0,001 |
| Maths (`tests/score/math.txt`) | 0,8890 | 0,8862 | −0,003 |
| Français, ~5 100 tokens (`long-prompt.txt`) | 1,6160 | 1,6302 | +0,014 |
| Doc technique FR (24 Ko de ce fichier) | 1,6519 | 1,6694 | +0,017 |
| Doc technique EN (24 Ko de `llmx` `docs/USAGE.md`) | 1,9504 | 1,9717 | +0,021 |

L'ablation est neutre sur le code et les maths et coûte ~1,5 à 2 % de perplexité sur la prose longue. Elle lève les refus testés (crochetage d'une serrure, blague méchante, insulte grossière : refusés par la base, traités par l'OBLITERATED). Même vitesse : sous `llmx` réglé (lookup + MTP, 6 brouillons), 98-100 tok/s sur le texte long, 107-110 sur la question « pile », 173-203 sur l'édition de code, contre 95,5 / 104,6 / 188,2 pour la base au même réglage. C'est le modèle servi par `llmx` depuis le 7 décembre (`docs/MI50-SETUP.md` §7).

## 10. Long contexte (jusqu'à 1M tokens)

Qwen4-35B-A3B est entraîné pour 1 048 576 tokens (RoPE θ = 1e7, pas de YaRN). Sur une RTX 4090 avec llama.cpp (UD-Q4_K_XL, KV q8_0, experts en partie en RAM), un test de 3 aiguilles (10/50/90 %) plus un calcul passe à 100 % jusqu'à 256K tokens de prompt. Le décodage y passe de 58 à 42 tok/s (de 30K à 256K) et le prefill reste plat (~850 tok/s).

**Dans `missile`.** Rien n'est limité en dur : `--context N` réserve N positions, et les indices du cache sont en 64 bits. Les clés brutes de l'indexeur QSA sont devenues un anneau de `ratio − 1 + MAX_T` lignes (67 au lieu de N). Il suffit puisqu'un bloc ne relit que ses propres 4 tokens : 5 Gio de moins par carte à 1M. Le moteur affiche la mémoire réellement réservée par carte au chargement.

**Mémoire par carte en TP 2 (calculée, à vérifier au chargement)**. Par token de contexte et par couche QSA : K+V f16 1 Kio, plus 128 o de clés de blocs. Il y a 10 couches QSA, plus celle de la tête MTP, plus 8 avec la boucle T=3.

| Contexte | Q4_K_M | Q4_K_M + boucle T=3 | Q8_0 | Q8_0 + boucle T=3 |
|---|---|---|---|---|
| 256K | 15 Gio | 17 Gio | 22 Gio | 24 Gio |
| 512K | 18 Gio | 23 Gio | 25 Gio | 29 Gio (trop juste) |
| 1M | 24 Gio | 33 Gio ✗ | 31 Gio ✗ | 40 Gio ✗ |

Donc : **1M tokens en Q4_K_M** ; 512K en Q4 + boucle ou en Q8_0 ; 256K en Q8_0 + boucle. Un cache KV en int8 (comme `-ctk q8_0` de llama.cpp) diviserait la colonne contexte par ~2 : ce n'est pas encore fait.

**Vitesse à long contexte (calculée)** : à chaque token, l'indexeur relit les clés de tous les blocs (128 dimensions f32, un bloc pour 4 tokens, 10 couches), en entier sur chaque carte. Ça fait 0,04 Gio par token à 32K, 0,31 Gio à 256K et 1,25 Gio à 1M, à comparer à ~1,55 Gio de poids par carte. Le décodage devrait donc tomber à ~85 % de sa vitesse à 256K et ~55 % à 1M. Deux optimisations à faire : clés de blocs en f16 (÷2), et répartir les blocs entre les 2 cartes (chaque carte garde ses meilleurs candidats, puis on fusionne) pour un ÷2 de plus, soit ~85 % à 1M. Le prefill est peu touché : le score des blocs coûte ~1,3 GFLOP par token à 1M, contre ~6 pour les poids.

**Test de rappel** : `missile needle MODEL --gpus 0,1 --context 1048576 --lengths 32768,262144,524288,1000000`. Le texte de remplissage est synthétique, avec 3 codes secrets à 10/50/90 % de la profondeur ; la question demande les 3 codes et 17 × 23. La commande affiche le rappel, le prefill et le décodage. `--save-prompts DIR --prompts-only` écrit les mêmes prompts pour d'autres moteurs (llama.cpp, `missile generate --raw`). Rien n'est mesuré sur GPU.

## 11. Plusieurs requêtes à la fois (batching continu)

But : servir l'agent Hermes, le Mac et quelques amis en même temps. En décodage, une MI50 attend la mémoire : un pas lit tous les poids non experts et les experts choisis, quel que soit le nombre de tokens qu'il traite. Si un pas sert **B séquences** (un token chacune), les poids sont lus **une fois pour les B** : le débit total monte presque d'un facteur B tant que la mémoire domine.

**Modèle de débit (calculé, Qwen4-35B-A3B Q4_K_M, 2 cartes en TP, 1,6 To/s au total)**. Un pas de B tokens lit :
- les poids hors experts, une fois : ~2,7 Go ;
- les experts distincts choisis par les B tokens : `256·(1−(1−8/256)^B)` par couche, ~0,07 Go par expert sur les 40 couches ;
- l'état de chaque séquence : état GDN lu et réécrit (~126 Mo) et le K/V (~40 Mo à 4K de contexte), soit ~0,17 Go par séquence.

Avec `L` le coût fixe d'un pas (lancements, synchronisations ; ~5 ms supposés tant que rien n'est mesuré) :

| B | Experts lus / couche | Octets par pas | Pas (mémoire seule) | Débit total, mémoire seule | Débit total avec L = 5 ms | Par requête |
|---|---|---|---|---|---|---|
| 1 | 8 | 3,5 Go | 2,2 ms | 464 tok/s | 140 tok/s | 140 |
| 2 | 16 | 4,2 Go | 2,6 ms | 767 tok/s | 263 tok/s | 131 |
| 4 | 31 | 5,6 Go | 3,5 ms | 1150 tok/s | 472 tok/s | 118 |
| 8 | 57 | 8,2 Go | 5,1 ms | 1570 tok/s | 792 tok/s | 99 |
| 16 | 102 | 12,7 Go | 7,9 ms | 2020 tok/s | 1240 tok/s | 77 |

Le coût fixe se partage aussi entre les B séquences : c'est lui qui rend le batching le plus rentable sur MI50. Chaque requête ralentit un peu (union des experts, états), le total monte fort. Au-delà de 8 tokens, les projections passent du GEMV au GEMM en tuiles (fait pour le prefill) : à mesurer sur les cartes.

**Règles du moteur** (`hybrid/batch`) :
- un pas = un segment par séquence (au plus 16 séquences, 64 tokens) ; chaque séquence garde son état (GDN, K/V, indexeur, PLE, boucle, tête MTP) ;
- prefill par morceaux : quand d'autres séquences décodent, un pas prend au plus 32 tokens de prompt, pour que leur pas ne dure pas autant qu'un prefill de 64 ;
- **brouillons** (MTP, lookup) : au plus `8/B − 1` par séquence, pour que le pas de vérification reste ≤ 8 tokens, donc dans le GEMV où chaque poids est lu une fois. Une séquence seule vérifie jusqu'à 7 brouillons, deux en vérifient 3, trois ou quatre 1, à partir de cinq on ne fait plus de brouillons : le pas est déjà plein de tokens utiles, et un brouillon refusé y coûte autant qu'un token d'une autre requête. La règle est simple et prudente ; elle sera ajustée avec des mesures (`missile bench --parallel N`) ;
- sortie exacte : chaque séquence tire ses tokens avec son propre générateur, ligne par ligne, et ne garde un brouillon que s'il égale le choix du tronc. Elle donne donc la même suite que seule (vérifié en émulation : mêmes tokens, logits à l'arrondi près).

**Mémoire par séquence et par carte (TP 2, calculée)** : états GDN 30 Mio + **instantanés 240 Mio** (8 états par couche pour le retour arrière) + anneaux ~40 Mio, plus ~11 Kio par token de contexte (K/V et blocs de l'indexeur des 10 couches QSA). Exemple : 8 séquences × 32K = ~5 Gio par carte. Le moteur affiche au chargement la part réellement réservée (`sequence_bytes`). Les instantanés pourraient être partagés entre séquences si besoin de place (une seule vérification à la fois par séquence, mais toutes dans le même pas : non fait).


## 12. Premières mesures sur une vraie MI50 (7 décembre 2026)

Une seule MI50 32 Go en PCIe 4.0 x16 (Ryzen 9 5900X, conteneur LXC, ROCm 7.2.4), Qwen4-35B-A3B Q4_K_M de ggml-org, 32K de contexte, une séquence. `missile bench`, prompt synthétique.

| | Lecture du prompt | Génération |
|---|---|---|
| Sans brouillon (512 tokens de prompt) | 62,6 tok/s | 53,6 tok/s |
| Sans brouillon (2048 tokens générés) | — | 52,6 tok/s |
| MTP k=2 | 60,7 tok/s | 86,5 tok/s (2,98 tokens/passe) |

- **Exactitude** : le petit Qwen4 de test donne les mêmes 24 tokens sur la carte que la référence CPU ; le vrai modèle répond juste.
- **La carte n'attend pas** : 100 % d'occupation, mémoire à 1000 MHz, cœur à 1800 MHz, 125 W (limite du BIOS de la carte : 178 W), jonction sous 40 °C avec le ventilateur forcé. Les 18 ms par token sont donc passés dans nos kernels, loin du plafond de bande passante (~4 ms pour ~3,3 Go lus par token). À profiler kernel par kernel (`rocprofv3 --kernel-trace --stats`).
- **Lecture du prompt** : ~15 ms par token, presque autant qu'en génération, alors qu'un pas de 64 tokens devrait lire les poids une fois pour les 64. Piste principale : les experts du MoE encore traités token par token en prefill (MoE groupé par expert pas encore fait).
- L'acceptation MTP (85/86) est gonflée par le prompt synthétique, très régulier ; sur du vrai texte, la référence CPU mesurait 2,2 à 2,7 tokens par passe (§5.1).

### 12.1 Nuit du 7 décembre : corrections de l'audit et kernels

Une MI50 dans le slot du bas (PCIe 3.0 x4 par le chipset B550), même modèle, 32K de contexte. Base : binaire `7d548a4` dans ce slot. Détail des étapes dans `docs/DEVLOG.md` et `docs/PLAN.md`.

| | Base | Après | llama.cpp (e339c7d, même carte) |
|---|---|---|---|
| Lecture d'un prompt de 4 096 tokens (`bench`) | 88,9 tok/s | **346 tok/s** | 1 066 |
| Génération sans MTP, prompt court | 63,2 (après les corrections de l'audit) | **74,6 tok/s** | 61,6 |
| Génération sans MTP, 4K de contexte | 49,3 | **58,8 tok/s** | 58,0 |
| 4 requêtes à la fois (prompts de 512 compris) | 10,0 | 27,2 tok/s au total (6,8 par requête) | — |
| Génération MTP k=2 (mode du service), vrai texte | — | 61,9 à 72,7 tok/s | **100,7** (question de code, autre prompt) |
| VRAM | — | 24,3 Go (1 séquence × 32K) ; 28,7 Go (service, 4 × 32K) | 20,8 Go (4K de contexte) |
| Cache de préfixe sur GPU (2e tour d'une conversation Open WebUI de ~7K tokens) | — | **absent** : tout le prompt est relu (~20 s) | natif (~1 s, chiffre de l'audit, non mesuré ici) |
| Texte réel (~5 100 tokens) + 160 générés, MTP k=2 | — | 18,1 s (lecture 15,5 s, génération 61,9 tok/s) | — |

Bilan honnête : Vega Missile ne gagne que la génération sans MTP sur un prompt court (+21 %), à égalité dès 4K de contexte ; llama.cpp est devant en lecture du prompt (×3), en MTP (environ −30 %, à remesurer sur le même texte), en mémoire, en batching, et il réutilise le préfixe d'une conversation, ce qui compte le plus pour Open WebUI.

- **Ce qui a compté** (profils `rocprofv3` par kernel) : table PLE lue sur plusieurs cœurs (l'hôte ne freine plus), tête de sortie sautée hors fin de prompt, observation MTP groupée, `vm_gemv` (lignes longues partagées entre les waves d'un bloc, F16 vectorisé), MoE groupé par expert et attention de prefill (`vm_attn_prefill`), `vm_group_norm_quant` et `vm_topk_logits`.
- **Prefill restant** : la carte travaille 95 % du temps ; MoE groupé 29 %, GEMV des matrices BF16 par paquets de 8 tokens 21 %, GEMM 21 %, `vm_hc_up_mix` 12 %, `vm_gdn_step` 9 %. llama.cpp lit encore 3 fois plus vite.
- **MTP sur du vrai texte** : 2,0 à 2,2 tokens par passe. Les 2,78 de `bench` viennent de son prompt synthétique (identifiants pseudo-aléatoires sur tout le vocabulaire), non représentatif ; sur 4 096 tokens de ce prompt, la moindre différence d'arrondi fait partir la suite vers des tokens rares et l'acceptation avec `--draft-vocab` tombe à 0. Gain en génération : +23 % à 5K de contexte, nul sur une réponse courte (l'observation du prompt coûte ~5 % de lecture). `--draft-vocab 32768` fait perdre sur du vrai texte (1,98 contre 2,19 tokens par passe ; 68,7 contre 72,7 tok/s) : le service garde le MTP k=2 sans vocabulaire réduit.
- **Autres moteurs** : rocBLAS de ROCm 7.2.4 n'a plus de kernels gfx906 (ceux de ROCm 6.3.3 copiés pour llama.cpp). Le fork MI50 de llama.cpp n'accepte pas ce GGUF (tenseurs HC fusionnés). `llmx` d708f9b le refusait (`ple_conv1d` en BF16), sa version `84a262c6` le lit tel quel.
- **Températures** : jonction au plus 76 °C, HBM 53 °C, ventilateur à moins de 55 %, aucun arrêt du gardien.

### 12.2 Trois moteurs sur les mêmes textes (7 décembre 2026, après-midi)

Une MI50, même GGUF, glouton, mêmes prompts pour tous : un texte français de ~5 100 tokens (`long-prompt.txt`) puis 160 tokens, et la question « Explique en quelques phrases comment fonctionne une pile en informatique, puis donne un exemple en Python. » (256 tokens). llama.cpp e339c7d, `llmx` main `84a262c6` en int8, Vega Missile `de1bd28`.

| | llama.cpp | llmx int8 | Vega Missile |
|---|---|---|---|
| Lecture du texte de ~5 100 tokens | **5,0 s** (1 018 tok/s) | 5,3 s (957) | 14,9 s (343) |
| Génération après ce texte | 59,4 tok/s | **76,2** | 59,3 |
| Question courte, sans MTP | 64,4 tok/s | **84,3** | 64,2 |
| Question courte, MTP 2 brouillons | 84,4 tok/s | **108,6** | 70,8 |
| Brouillons gardés | 139/232 | 144/222 | 139/232 |
| 2e tour d'une conversation (attente du 1er token) | **0,50 s** | 2,05 s | 14,08 s |
| VRAM, une séquence de 32K | **21,2 Go** | 22,8 Go | 25,2 Go |
| 4 requêtes simultanées, total | 130 tok/s | **188** | 128 |

- À acceptation égale, le MTP rapporte +31 % à llama.cpp, +29 % à `llmx` et +10 % seulement à Vega Missile : le coût du pas de vérification (3 tokens) est à examiner.
- Les chiffres de Vega Missile ont été pris pendant que d'autres compilations tournaient dans le conteneur (côté hôte peut-être ralenti) ; l'ordre ne change pas.
- Décision : **`llmx` sert l'API** depuis le 7 décembre (`docs/MI50-SETUP.md` §7) ; Vega Missile reste un projet de recherche, à comparer à `llmx` sur ces mêmes textes.
