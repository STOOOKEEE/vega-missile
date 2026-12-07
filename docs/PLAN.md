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
- [x] Tableau final : Vega Missile contre `llama.cpp` dans `docs/RESEARCH.md` §12.1 (lecture 346 contre 1 066 tok/s ;
  génération 74,6 contre 61,6 tok/s sur prompt court, 58,8 contre 58,0 à 4K de contexte).

## 4. Améliorations suivantes (ordre selon les profils après corrections)

Profils séparés (prompt de 4096 tokens / décodage de 256 tokens) : en prefill la carte travaille 95 % du temps
(MoE 41 %, attention 21 %, GEMV des matrices BF16 13 %, GEMM 11 %) ; en décodage, `vm_gemv` 40 %,
`vm_hc_up_mix` 16 %, MoE 15 %, `vm_gdn_step` 7 %, `vm_group_norm_quant` 6 %, `vm_topk_logits` 4 %.

1. `vm_hc_up_mix` : gardé en version « un bloc par paquet de 8 tokens, blocs de 1 024 fils » (prefill
   198 tok/s, décodage 53,4). Essais écartés, mesurés :
   - en 3 kernels (`vm_hc_low` → GEMV/GEMM → `vm_hc_gate_mix`) : le GEMV traite mal des lignes de 256 colonnes
     (17,6 µs par appel), 2 lancements de plus par mélange, et l'arrondi A8 de l'entrée a changé l'acceptation
     MTP (96,7 → 82 tok/s). Patch gardé : `~/vm-patches/hc-3kernels-plus-norm.patch` (Mac).
   - poids chargés par paquets de 8 : 38,6 µs par appel au lieu de 34 (plus de registres, moins de vagues).
2. `vm_group_norm_quant` en blocs de 1 024 fils : 12,3 → 6,7 µs par appel au décodage (4 blocs seulement).
3. `vm_gemv` : fait. Les projections `hc_*_down_inject` (260 lignes × 8 192 colonnes, 49 % du temps GEMV au
   décodage) passent de 27 à 9 µs : lignes W8/F16/F32 ≥ 4 096 colonnes réparties sur les 4 waves d'un bloc,
   chemin F16/F32 par 4 éléments. Décodage sur prompt court 63,2 → 75,5 tok/s.
4. `vm_topk_logits` : fait, tri bitonique en LDS pour k > 4 (mêmes candidats, vérifié en échantillonnage).
5. Attention en prefill : fait (agent `AttnPrefill`), `vm_attn_prefill` : 6,25 → 0,49 ms par appel.
6. MoE groupé en prefill : fait (agent `MoeGrouped`), pas de plus de 8 tokens ; lecture 201,7 → 264 tok/s
   avant l'attention. Sur les petits pas, à mesurer (dérive d'un test de `batch_emulated`).
7. Matrices BF16 en prefill (GEMV par paquets de 8 tokens) : un GEMM F16, ou W8 au chargement (à valider
   par le NLL de `missile score`).
8. Gain réel du batching continu (4 requêtes : 24,4 tok/s au total, lecture des prompts comprise).
9. MTP sur du vrai texte : ~2,1 tokens par tour seulement (2,78 sur le prompt synthétique de `bench`, qui
   n'est pas représentatif) ; mesurer l'acceptation sur des textes réels avant d'optimiser le MTP.
10. `vm_gdn_step` (7 % du décodage) : 32 blocs seulement (un par tête) ; répartir les colonnes d'une tête.

## 5. Plus tard (pas cette nuit)

- Cache de préfixe sur GPU (plan dans `docs/CACHE.md`), utile pour Open WebUI (prompts de 7K tokens).
- DFlash2 et Loop4-HC en kernels.
- 2ᵉ MI50 : câbles Corsair, test P2P et TP par le slot x4 du chipset.

## 6. Remise en service

- [x] Docs (`CLAUDE.md`, `docs/DEVLOG.md`, `docs/RESEARCH.md` §12.1, `docs/MI50-SETUP.md`, `docs/KERNELS.md`), scripts de
  mesure (`scripts/mi50/`), commits `941043c` et `96d71a0` poussés.
- [x] Service `vega-missile` relancé sur `96d71a0` (MTP k=2, **sans** `--draft-vocab` : sur du vrai texte il fait perdre,
  1,98 contre 2,19 tokens par passe) ; chat testé par l'API (« La capitale de l'Italie est Rome. »).
- [ ] Suites émulées sur le code complet : `qwen4_emulated` 7/7 avant l'attention ; `batch_emulated`, `qwen35_emulated`,
  `qwen4_loop_emulated` et `qwen4_emulated` complet en cours.
