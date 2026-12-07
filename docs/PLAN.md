# Plan d'optimisation et de mesures (nuit du 7 décembre 2026)

Carte de test : une MI50 dans le slot du bas (PCIe 3.0 x4 par le chipset B550), ROCm 7.2.4, limite 178 W.
Modèle : `/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (+ `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
L'état d'avancement est coché au fil de l'eau ; les résultats vont dans `docs/RESEARCH.md` §12 et `docs/DEVLOG.md`.

## 0. Sécurité de la carte (fait)

- [x] Ventilateurs des MI50 pilotés sur les canaux nct6798 3 et 4 (`vm-fan-control` sur `pve`) : 32 % au repos
  (~1 800 tr/min), montée de 70 à 95 °C (puce) et de 75 à 90 °C (HBM).
- [x] Gardien thermique `gpu-guard` sur `pve` (service activé au démarrage) : journal `/var/log/gpu-guard.log`
  toutes les 10 s, arrêt de `missile` / `llama-*` / `llmx` à 97 °C puce ou 88 °C HBM (limites de la carte : 105 et 94 °C).
- [x] Toute commande GPU passe par `flock /tmp/gpu.lock` dans le conteneur : une seule mesure à la fois.

## 1. Corrections de l'audit

| # | Problème | Correction | État |
|---|---|---|---|
| 1 | MTP : un appel de tête par token du prompt | lecture groupée (16 tokens par appel, sans projection des brouillons) ; `--draft-vocab 32768` au service | fait, mesuré |
| 2 | tête de sortie (248K) sur toutes les lignes du prefill | `prefill_step` sans projection quand aucun prompt ne se termine | fait, mesuré |
| 3 | MoE : experts relus pour chaque token | kernels MoE groupés par expert (agent `MoeGrouped`, branche `feat/moe-grouped`) | en cours |
| 4 | table PLE (10,7 Gio) relue depuis le NVMe, un seul cœur | `madvise(RANDOM + WILLNEED)` et lignes calculées en parallèle (rayon) ; doc corrigée | fait, mesuré |

Corrections 1 + 2 + 4 ensemble (prompt de 4096 tokens) : lecture 88,9 → 175 tok/s ; décodage MTP k=2 + vocabulaire
réduit 73,7 → 90,3 tok/s ; sans MTP inchangé (50) ; 4 requêtes 10 → 18,3 tok/s au total (détail dans DEVLOG).

Validation de chaque correction :
- [x] `cargo clippy --all-targets -D warnings`, tests unitaires.
- [x] Petit modèle : prompt court identique à la référence CPU ; nouveau binaire GPU identique à l'ancien (prompt long, avec et sans MTP).
- [ ] Suites émulées : `qwen4_emulated` 7/7 ; `batch_emulated`, `qwen35_emulated`, `qwen4_loop_emulated` en cours.
- [x] Vrai modèle : même réponse qu'avant (« La capitale de la France est Paris. »), mêmes brouillons acceptés (41/45, 42/44).

## 2. Mesures (même protocole pour tous les moteurs)

| Mesure | Détail |
|---|---|
| pp512, pp4096 | lecture du prompt, tok/s |
| tg128 | décodage après un prompt court, tok/s |
| tg128 @ 4096 | décodage après 4096 tokens de contexte |
| MTP | k = 2, `--draft-vocab 32768`, tokens par passe |
| lots | `--parallel 4`, débit total |
| autres | temps de chargement, VRAM, température max (journal du gardien) |

- [x] Vega Missile avant les corrections (binaire `7d548a4`, slot du bas) : prefill 88,9 tok/s, décodage 49,3 (MTP 71,9).
- [x] Vega Missile après les corrections 1 + 2 + 4 (voir plus haut).
- [ ] Profil `rocprofv3` séparé prefill / décodage après corrections (en cours, avec `vm_hc_up_mix` revu).

## 3. Comparaison avec les autres moteurs (même GGUF, même carte)

- [x] `llama.cpp` officiel (e339c7d, HIP gfx906, flash attention) : **pp512 1 004, pp4096 1 066, tg128 61,6,
  tg128 à 4K 58,0 tok/s ; MTP 2 brouillons 100,7 tok/s** (65,5 sans MTP sur le même prompt de code). 20,8 Go de VRAM.
  rocBLAS de ROCm 7.2.4 n'a plus de kernels gfx906 : ceux de ROCm 6.3.3 copiés dans `~/baselines/rocblas-gfx906`
  (`ROCBLAS_TENSILE_LIBPATH`).
- [x] Fork MI50 (092c138) : compilé, mais refuse ce GGUF (pré-tokenizer `qwen4` inconnu, puis tenseurs HC fusionnés
  `hc_attn_down_inject` au lieu de séparés).
- [x] `llmx` (d708f9b) : compilé, mais refuse ce GGUF (`ple_conv1d` en BF16, il le veut en F32) ; son Q4_K_M fait
  40,3 Gio, trop gros pour le disque et pour la carte.
- [ ] Tableau final : Vega Missile contre `llama.cpp`, écart et cause probable (rapport de l'agent : `local://baselines.md`).

## 4. Améliorations suivantes (ordre selon le profil après corrections)

1. `vm_hc_up_mix` (17 % du prefill avant corrections) : fait, à mesurer. Un bloc par paquet de 8 tokens
   (le prefill a 8 fois plus de blocs) et blocs de 1 024 fils (une passe sur les 128 lignes de portes au
   lieu de 4, pour le décodage). Registres : 33 VGPR au lieu de 45, 2 SGPR déversés au lieu de 59,
   occupation 6 vagues au lieu de 4. Tests `core_kernels` verts.
2. Profils séparés prefill / décodage pour classer la suite (le profil d'avant mélangeait les deux).
3. Matrices BF16 (0,35 Gio : `hc_ffn_down_inject`, `hc_ffn_up`, indexeur, `ssm_beta_alpha`) : en
   prefill elles passent par le GEMV en paquets de 8 tokens ; piste : un GEMM F16, ou W8 au chargement
   (à valider par le NLL de `missile score`).
4. Attention en prefill : seul un kernel de décodage existe (2,25 ms par appel à 64 tokens) ; un kernel
   qui partage la lecture des clés entre les tokens d'un pas (attention à la sélection QSA par token).
5. Gain réel du batching continu (3 requêtes = 55 tok/s au total avant corrections).
6. Comparer kernel par kernel avec le meilleur moteur de la section 3 et reprendre ses idées.

## 5. Plus tard (pas cette nuit)

- Cache de préfixe sur GPU (plan dans `docs/CACHE.md`), utile pour Open WebUI (prompts de 7K tokens).
- DFlash2 et Loop4-HC en kernels.
- 2ᵉ MI50 : câbles Corsair, test P2P et TP par le slot x4 du chipset.

## 6. Remise en service

- [ ] Docs (`CLAUDE.md`, `docs/DEVLOG.md`, `docs/RESEARCH.md` §12, `docs/MI50-SETUP.md`), commit, push.
- [ ] Service `vega-missile` relancé avec le nouveau binaire et `--draft-vocab 32768`.
