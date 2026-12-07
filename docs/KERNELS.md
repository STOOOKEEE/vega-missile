# Contrat des kernels GPU (gfx906)

Source de vérité pour les kernels de `kernels/` et leur appel depuis `missile-engine`. Chaque kernel a un équivalent exact dans la référence CPU (`crates/model`) et **doit** être testé contre elle en émulation CPU (voir § Émulation) avant d'être utilisé.

## Conventions

- Un kernel = `VM_KERNEL void vm_<nom>(const <Nom>Args a)` ; la structure d'arguments est définie **une seule fois** dans `kernels/include/vm_args.h` et recopiée en `#[repr(C)]` dans `crates/kernels/src/args.rs` (test de taille + offsets).
- Les valeurs qui changent à chaque pas (positions, nombre de tokens, ids, séquences) sont lues dans une structure `StepInfo` en mémoire device, **jamais** passées par argument : un pas est rejoué tel quel en `hipGraph`.
- Un pas sert **plusieurs séquences** (batching continu) : c'est une liste de segments, un par séquence présente (au plus une fois), chacun avec ses tokens contigus et dans l'ordre. `T` = nombre total de tokens du pas (1 par séquence en décodage, 2-8 par séquence en vérification spéculative, jusqu'à 64 en prefill), `T ≤ VM_MAX_T = 64`, au plus `VM_MAX_SEQS = 16` segments. Les tampons d'activations sont `[T][n]`, ligne `t` à l'offset `t * n` (alloués pour `VM_MAX_T` lignes). Tout kernel accepte `1 ≤ T ≤ 64`, sauf `vm_gemv` (`T ≤ GEMV_MAX_T = 8`) ; les kernels qui gardent des données par token en LDS ou en registres les traitent par tuiles de tokens (LDS indépendante de `VM_MAX_T`).
- Les kernels qui ne font que transformer des lignes (GEMV, GEMM, MoE, normes, mélange/injection du résidu, quantification, argmax/top-k, boucle) voient la liste plate des tokens. Ceux qui touchent l'état d'une séquence lisent son segment (`vm_gdn_step`, `vm_qsa_index`) ou les tableaux par token (`vm_attn_prep`, `vm_qsa_select`, `vm_attn_decode`, `vm_attn_prefill`, `vm_ple_mix`).
- Mémoire par séquence : un seul tampon par couche, les régions des séquences bout à bout (séquence `s` à `s ×` taille d'une séquence) : états GDN, anneaux de conv, instantanés, caches K/V (`seq_slots` = places d'une séquence), clés brutes et blocs de l'indexeur, anneau PLE.
- Géométrie : `Kernel::launch_dims()` vaut pour n'importe quel pas ; `Kernel::launch_dims_for(T)` ne lance que les `T` lignes de tokens des kernels dont la grille a une dimension par token (quantize, norm, embed, inject, argmax/topk, attn prep/select/decode/prefill/merge, moe route, gemm), et `min(T, VM_MAX_SEQS)` lignes de segments pour `vm_gdn_step` et `vm_qsa_index` (les blocs au-delà de `n_segments` sortent tout de suite). La grille ne dépend donc que de `T` : un graphe enregistré pour `T` tokens sert pour toute répartition de ces tokens entre séquences. En émulation : `emu::run_tokens(device, &args, T)`.
- Tous les calculs internes en f32. Pas de `-ffp-contract` implicite : `fmaf` explicite si voulu.
- Les poids sont **repackés au chargement** (crate `missile-engine`, module `repack`) dans les formats device ci-dessous.

```c
#define VM_MAX_T 64             // tokens par pas (prefill)
#define VM_MAX_SNAPSHOTS 8      // tokens d'une séquence avec instantanés GDN (vérification spéculative)
#define VM_QBLOCK 32            // éléments par bloc de quantification
#define VM_MAX_SEQS 16          // séquences servies à la fois = segments d'un pas
struct Segment {                // les tokens d'une séquence dans le pas
    int32_t first;              // ligne du pas de son premier token
    int32_t n_tokens;
    int32_t sequence;
    int32_t pos0;               // position rotary de son premier token
    int32_t slot0;              // place de cache de son premier token (= pos0 pour le tronc)
};
struct StepInfo {
    int32_t n_tokens;           // T, tous segments confondus
    int32_t n_segments;
    uint32_t epoch;             // compteur de pas (drapeaux entre cartes)
    int32_t pad;
    int32_t tokens[VM_MAX_T];
    int32_t pos[VM_MAX_T];      // par token : position rotary,
    int32_t slot[VM_MAX_T];     //             place dans le cache de sa séquence,
    int32_t sequence[VM_MAX_T]; //             séquence
    Segment segments[VM_MAX_SEQS];
};
```

## Formats device

| Format | Contenu | Valeur |
|---|---|---|
| `W8` | `codes: int8[rows][stride]`, `scales: f16[rows][cols/32]` | `w = d · q` (repack exact de Q8_0) |
| `W4` | `codes: uint8[rows][stride/2]` (octet `j` d'un bloc = élément `j` en bits bas, `j+16` en bits hauts, comme ggml), `scales: f16[rows][cols/32]`, `mins: f16[rows][cols/32]` | `w = d · q − m` (repack exact de Q4_K à l'arrondi f16 près) |
| `F16` | `half[rows][cols]` | depuis BF16/F16 |
| `F32` | `float[rows][cols]` | routeur, petits tenseurs |
| `A8` (activations) | `q: int8[T][n]`, `d: float[T][n/32]`, `s: float[T][n/32]` avec `s = d · Σq` | `x ≈ d · q` (quantif. symétrique par 32, comme Q8_1) |

`stride` (octets de codes par ligne pour W8, éléments pour W4) ≥ `cols`, multiple de 32 ; le repack ajoute 32 si `cols` est un multiple de 1024 (anti-aliasing des canaux HBM, mesuré ×3 par reinstinct).

Matrice : `struct Mat { const void* codes; const uint16_t* scales; const uint16_t* mins; int32_t rows, cols, stride, format; }` avec `format` ∈ `{W8=0, W4=1, F16=2, F32=3}`.

## Kernels

Notation : `R` = flux résiduels `[T][hc·E]`, `E` = `n_embd`, `hc` = 4.

### Génériques

| Kernel | Entrées → sorties | Référence CPU |
|---|---|---|
| `vm_quantize_a8` | `x: float[T][n]` → `A8` | quantif. Q8 par 32 |
| `vm_gemv` | `Mat W`, `A8 x` (W8/W4) ou `float x` (F16/F32) → `y[t][y_off + r] (= ou +=) W[r]·x[t]` pour `r < rows` ; options `y_stride`, `accumulate` ; `T ≤ GEMV_MAX_T = 8` | `Matrix::matvec` |
| `vm_gemm` | même contrat que `vm_gemv` pour W8/W4 uniquement (`GemmArgs` = `GemvArgs` sans `xf`), `1 ≤ T ≤ 64` : le moteur l'utilise quand `T > 8` | `Matrix::matvec` |
| `vm_group_norm_quant` | `x: float[T][G·g]`, `gain[G·g]` → `xn: float` et `A8` ; RMS par groupe de `g` ; un bloc de 1 024 fils par (groupe, token) : au décodage il n'y a que `G` blocs (4 pour Qwen4), des blocs larges gardent plus de lectures en vol (12,3 → 6,7 µs par appel) | `ops::group_rms_norm` |
| `vm_argmax` | `logits[T][V]` → `int32[T]` | `ops::argmax` |
| `vm_topk_logits` | `logits[T][V]`, `k ≤ 64` → valeurs/ids triés `[T][k]` (échantillonnage côté hôte). Ordre (valeur décroissante, indice croissant) ; pour `k > 4`, chaque morceau de 4 096 logits puis la fusion des candidats sont triés en LDS (tri bitonique, log² n étapes parallèles) au lieu de `k` tours de réduction de bloc ; `vm_argmax` (k = 1) garde les tours | tri |

`vm_gemv` est **le** kernel critique du décodage : une wave par ligne, activations des `T` tokens lues en L1/L2, poids lus une seule fois pour les `T` tokens, `sdot4` pour W8/W4, réduction DPP. Grille : `ceil(rows / 4)`, sauf pour les lignes W8/F16/F32 d'au moins 4 096 colonnes : un bloc par ligne, ses 4 waves lisent des tranches entrelacées de la ligne et additionnent leurs sommes en LDS. Une matrice de peu de lignes longues remplit ainsi la carte : les projections `hc_*_down_inject` (260 lignes × 8 192 colonnes, 121 appels par token) passent de 27 à 9 µs. Les lignes W4 ne sont pas partagées : les longues matrices W4 de Qwen4 ont 2 048 lignes, déjà assez de blocs, et le partage n'y est pas mesuré (un premier essai qui l'accusait de sommes fausses était un artefact du prompt synthétique de `bench`). F16/F32 : 4 éléments par lane et par pas (8 octets en f16) quand `cols % 4 == 0`, sinon un élément. 48 VGPR, 5 waves/SIMD.

`vm_gemm` (prefill) : tuile de 64 lignes × 64 tokens par workgroup de 256 threads, 4 lignes × 4 tokens par thread (lignes `rg + 16i`, tokens `tg + 16j` : une wave lit 16 lignes de poids distinctes et diffuse 4 lignes d'activations). Boucle K par paquets de 4 blocs de 32 : poids (W4 dépliés en octets 0-15) et activations copiés en LDS (chargements `int4` coalescés, lignes complétées de 16 octets contre les conflits de banques), produits `sdot4` sommés en int32 par bloc puis un seul FMA flottant `d_w·d_x` (W4 : moins `m_w·s_x`). 76 VGPR, pas de scratch, 21,5 Ko de LDS : 3 waves/SIMD. Grille : `(ceil(rows / 64), ceil(T / 64))`.

### Gated Residual (Qwen4)

| Kernel | Rôle |
|---|---|
| `vm_hc_up_mix` | entrées : `lo[T][lo_stride]` (sortie du GEMV down/inject : `r` valeurs bas rang puis `hc` logits d'injection), `Mat up [hc·E × r]`, `xn[T][hc·E]` ; sorties : `x[T][E]` = `(1/hc) Σ_s σ(up·silu(lo/hc))[s·E+c] · xn[s·E+c]` + son `A8`, et si `inject_out` non nul `inject_out[T][hc] = 2σ(lo[r+s]/hc)`. Chaque bloc calcule une tranche de canaux pour les 4 flux. |
| `vm_hc_inject` | `R[t][s·E+c] += inject[t][s] · y[t][c]` |
| `vm_embed` | `Mat` W8 de l'embedding, `StepInfo.tokens` → `R[t]` = ligne copiée dans les `hc` flux (`hc = 1` pour qwen35) |

Le mélange complet d'une sous-couche = `vm_group_norm_quant(R)` → `vm_gemv(down_inject)` → `vm_hc_up_mix`. Référence : `qwen4::hyper::{mix, inject}`.

### Gated DeltaNet

`vm_gdn_step` — grille `(v_heads, min(T, VM_MAX_SEQS))` blocs × 512 threads, un bloc par (tête, segment) (état d'une tête en registres, 4 threads par colonne) ; traite les tokens du segment **dans l'ordre**, avec l'état de sa séquence.
- Entrées : `proj[T][proj_stride]` = sortie du GEMV fusionné `[q k v (C canaux) | z (Hv·Dv) | β (Hv) | α (Hv)]`, `conv_w: float[C][K]`, `a[Hv]`, `dt_bias[Hv]`, `norm[Dv]`, `gate` (0 sigmoïde, 1 SiLU).
- Les tokens sont préparés en LDS (conv, portes, normalisation) par tuiles de 8 ; l'état reste en registres d'une tuile à l'autre.
- État, par séquence : `conv_ring: float[seqs][conv_slots][C]` avec `conv_slots = K − 1 + VM_MAX_T` (`gdn_conv_slots`, 67 slots pour K = 4), en anneau indexé par position (`pos % conv_slots` reçoit l'entrée brute du token) ; les entrées des tokens du pas courant sont lues dans `proj`, l'historique dans l'anneau — aucun bloc n'écrase un slot qu'un autre bloc (même tête k, même séquence) lit encore ; `state: float[seqs][Hv][Dk][Dv]`.
- Retour arrière : si `snapshots` non nul, après le `j`-ième token d'un segment d'au plus `VM_MAX_SNAPSHOTS = 8` tokens (vérification spéculative), le bloc écrit son état de tête dans `snapshots[seq][j][Hv][Dk][Dv]` ; un segment plus long (morceau de prompt) n'en écrit pas.
- Sortie : `o[T][Hv·Dv]` = `RMSNorm(Sᵀq)·norm·gate(z)` et son `A8`.
- Tête v `j` lit la tête k `j % Hk` ; `q` normalisé L2 puis × `1/√Dk`, `k` normalisé L2, `decay = exp(a·softplus(α+dt))`, `β = σ(β)`.
- Référence : `gdn::step`.

### Attention (QSA Qwen4, pleine pour qwen35)

| Kernel | Rôle |
|---|---|
| `vm_attn_prep` | `qkv[T][…]` (sortie GEMV : par tête `[q | gate]`, puis k, v) → RMS q/k par tête, RoPE partielle NeoX (`rope_dim`, `theta`) à `pos[t]`, écrit K et V en f16 dans le cache de la séquence `sequence[t]` à la place `slot[t]` (caches `[seqs][seq_slots][Hkv][D]`), q (f32) et gate dans un tampon |
| `vm_qsa_index` | grille (tuiles de blocs, segments). Indexeur : `iq` RMS + RoPE, `ik` brut stocké dans l'anneau de la séquence `float[seqs][r − 1 + VM_MAX_T][Di]` (ligne `slot % lignes` : un bloc ne relit que ses `r` tokens, donc un pas, même annulé, n'écrase jamais une clé encore utile) ; quand `(slot+1) % r == 0`, bloc compressé = RoPE(RMS(moyenne des `r` clés brutes)) à la position du 1er token du bloc → `blocks[seq][b][Di]` (par paquets de 4 blocs, relus ensuite depuis `blocks`) ; scores `Σ_h relu(iq_h·kb)/√Di` pour chaque bloc complet de la séquence, requêtes par tuiles de 8 tokens |
| `vm_qsa_select` | si blocs complets > `budget/r` (à la place `slot[t]`) : top `budget/r` blocs → liste de places `[T][budget + r]` (−1 en fin) ; sinon `n_sel = −1` (attention dense) |
| `vm_attn_decode` | pas de 1 à `GEMV_MAX_T` (8) tokens : flash-decoding découpé sur la longueur (`n_split` partiels `(m, l, acc)` par tête) sur les places choisies ou `0..slot[t]`, dans le cache de la séquence du token seulement |
| `vm_attn_prefill` | pas de plus de 8 tokens : mêmes arguments, même grille et mêmes partiels que `vm_attn_decode`, avec `ATTN_PREFILL_SPLIT` = 8 parts (moins si les partiels sont plus petits). Groupe = (token, tête KV, part) : tuiles de 64 clés chargées une fois en LDS (f16, morceaux de 16 o permutés contre les conflits de banques, tuile suivante préchargée en registres) ; chaque vague note la tuile pour 2 têtes q (une clé par lane, q lu en scalaires uniformes, `v_fma_mix_f32`), softmax en ligne, probabilités écrites en LDS à la place des clés ; puis chaque vague somme les valeurs de 4 têtes × 2 dims par lane (chaque valeur lue 2 fois par groupe). Limites : `head_dim` puissance de 2 dans [32, 256], ≤ 8 têtes q par tête KV (sinon `vm_attn_decode`) |
| `vm_attn_merge` | fusion des `n_split` partiels du kernel précédent, `· σ(gate)` → `o[T][Hq·D]` + `A8` |

Référence : `qwen4::qsa::step` (sélection, puis attention GQA). Sur la MI50 (Qwen4-35B-A3B, prompt de 4096 tokens en pas de 64) : `vm_attn_prefill` 0,49 ms par appel contre 6,25 ms pour `vm_attn_decode` sur les mêmes pas.

### MoE

| Kernel | Rôle |
|---|---|
| `vm_moe_route` | `logits[T][n_exp + 1]` (routeur + porte du partagé en dernière ligne) → softmax, top-k, renormalisation → `ids: int32[T][k]`, `w: float[T][k+1]` (dernier = `σ(porte partagé)`) |
| `vm_moe_gate_up` | pour chaque `(t, j ≤ k)` (j = k : expert partagé) : `h = silu(G_e·x)⊙(U_e·x)` → `float[T][k+1][F]` + `A8` ; tokens par tuiles de 32, ceux d'une tuile qui partagent un expert lisent ses poids ensemble |
| `vm_moe_down` | `y[t][c] = Σ_j w[t][j] · (D_e(j)·h[t][j])[c]` |

Experts stockés `[n_exp][rows][stride]` : `Mat.rows` = lignes **par expert**, l'expert `e` commence à la ligne `e·rows`. Experts en W8 ou W4 uniquement (le moteur requantifie les autres formats). `h_stride = moe_h_stride(F, F_partagé)`. Référence : `qwen4::moe::forward`.

**MoE groupé par expert** (`moe_group.hip`, pas de plus de 8 tokens, ceux qui passent aussi par le GEMM : les morceaux de prompt ; les pas de décodage et de vérification spéculative gardent `vm_moe_gate_up` / `vm_moe_down` tant que le chemin groupé n'y est pas mesuré : son ordre de sommation a fait dériver un test de retour arrière de `batch_emulated` au-delà de sa tolérance) :

| Kernel | Rôle |
|---|---|
| `vm_moe_sort` | un bloc : regroupe les affectations `(t, j)` par expert (masque de tokens par expert en LDS, rang = popcount) → `assign[T][k+1]` (codes `t·(k+1)+j`), `items` = paquets d'au plus `MOE_GROUP_TOKENS = 8` affectations d'un expert (experts croissants, tokens dans l'ordre, puis l'expert partagé pour tous les tokens), `n_items` |
| `vm_moe_group_gate_up` | grille `(h_stride/64, moe_max_items(T))`, un bloc par (tuile de 64 lignes, paquet) ; même `h`/`A8` que `vm_moe_gate_up` (mêmes produits de blocs dans le même ordre : identiques en émulation) ; les blocs au-delà de `n_items` sortent |
| `vm_moe_group_down` | grille `(ceil(E/64), moe_max_items(T))`, 16 lanes par ligne de sortie → `y_slots[T][k+1][E]` = `D_e·h` sans poids |
| `vm_moe_combine` | `y[t] = Σ_j w[t][j] · y_slots[t][j]`, emplacements dans l'ordre |

Chaque ligne de poids d'un expert est lue une fois par paquet (une fois depuis la HBM, les passes suivantes de 2 tokens pour gate/up et 4 pour down la relisent dans le cache), au lieu d'une fois par token. La grille ne dépend que de `T` (`moe_max_items(T, k, n_exp) = ⌊(T·k + min(n_exp, T·k)·7)/8⌋ + ⌈T/8⌉`, 296 pour T = 64) : rien n'est relu par l'hôte, le pas reste rejouable en graphe. 60 et 56 VGPR, 4 waves/SIMD, sans scratch.

### N-gram (PLE)

Les 16 lignes sont lues et déquantifiées **sur l'hôte** (table en RAM), copiées dans `emb[T][P]`. Puis `vm_quantize_a8(emb)` → `vm_gemv(key|value)` → `vm_ple_mix` : RMS par flux de la clé et de `R` (requête), porte `σ(sgn(s)√max(|s|,1e-6))`, valeur portée, RMS conv, convolution dilatée (noyau 4, dilatation 3) sur l'anneau d'historique de la séquence du token `float[seqs][PLE_RING_ROWS][hc·E]` (`3·3 + VM_MAX_T` = 73 lignes : portée de la convolution plus un pas complet, pour qu'un pas spéculatif annulé n'écrase jamais l'historique lu ensuite) indexé par position `pos[t]`, `R += porte + silu(conv)`. Un bloc par flux traite tous les tokens du pas dans l'ordre. Référence : `qwen4::ple::apply`.

### Tensor parallelism (2 cartes)

`vm_allreduce2` : chaque carte écrit sa somme partielle `y[T][n]` dans le tampon miroir de l'autre (`[2][VM_MAX_T][n]`) (pointeur pair), lève un drapeau système (`flag_store_release`, valeur = `epoch` du pas × appels par pas + rang de l'appel), attend celui du pair (`flag_load_acquire`), additionne dans l'ordre (carte 0 + carte 1) pour des bits identiques sur les deux cartes. Repli sans P2P : tampons et drapeaux en mémoire hôte « fine-grained ».

### Profondeur récurrente (Looped-Qwen4)

`vm_loop_mix` (grille `(hc, T)`, 256 threads, 15 VGPR) : par flux, avec `ρ = rms(base)` et `d = delta·ρ/rms(delta)`, `out = scale·base + g_state·(state·ρ − base) + g_delta·d`. Les entrées optionnelles nulles retirent leur terme ; tout à nul, c'est une copie. Le moteur l'utilise pour l'entrée d'une passe (base = ancre, state = norm_s(sortie précédente)), pour les mixeurs (base = R, en place, scale = 1+κ) et pour copier l'ancre ou la sortie d'une passe. Les projections de rang 128 passent par `vm_gemv` en f16 (`accumulate` pour additionner les deux moitiés de l'entrée). Référence : `qwen4::loop_adapter`.

## Émulation CPU

Les mêmes sources se compilent pour l'hôte avec `-DOPTI_EMULATE` (en-tête `kernels/include/emu.h` à la place de `gfx906.h`, via `kernels/include/vm.h`) : blocs exécutés l'un après l'autre, threads d'un bloc en fibres sur le thread appelant, opérations de wave émulées, une copie des kernels par GPU émulé (0 et 1, qui peuvent tourner en parallèle pour émuler deux cartes qui s'attendent). `missile-kernels` expose `emu::run(&args)` / `emu::run_on(device, &args)` ; `missile-engine` (feature `emu`) fait tourner tout un pas de modèle ainsi. Contraintes pour que l'émulation marche : les opérations de wave sont appelées par les 64 lanes (pas sous une branche divergente), pas d'assembleur en ligne hors `gfx906.h`.
