# Architecture de Vega Missile

Moteur d'inférence Rust + kernels HIP écrits à la main pour **2× AMD MI50 32 Go (gfx906)**.
Hôte en Rust (sûreté mémoire, RAII sur toutes les ressources GPU), device en HIP C++ compilé hors ligne.
Cibles : Qwen4-35B-A3B, Qwen3.8-Flash-Next (arch GGUF `qwen4exp`) et Qwen3.8-27B (arch `qwen35`).

## Principes

- **Une référence CPU exacte d'abord** (`missile-model`), validée contre HF transformers ; elle sert d'oracle pour chaque kernel GPU.
- **Kernels spécialisés par modèle, peu nombreux et fusionnés** : à 3 B paramètres actifs, le temps part en lancements et en synchronisations, pas en bande passante HBM.
- **Aucune dépendance ROCm à l'édition de liens** : `libamdhip64.so` est ouverte à l'exécution (`dlopen`), les kernels sont un code object gfx906 embarqué, compilé par n'importe quel clang ≥ 17 avec la cible AMDGPU (Homebrew LLVM sur macOS, ou `/opt/rocm/llvm`). Pas de rocBLAS (plus de kernels gfx906 dans ROCm 7).
- **Formats GGUF de llama.cpp** (ggml-org, unsloth) et de llmx (mxxm-t) : mêmes clés `qwen4exp.*`, tenseurs fusionnés ou séparés.

## Crates

| Crate | Rôle | Dépend de |
|---|---|---|
| `missile-gguf` | Lecture GGUF mmap (fichiers découpés `-0000N-of-0000M`), métadonnées typées, index des tenseurs | — |
| `missile-quant` | Formats de blocs ggml : déquantification et produit scalaire de référence sur CPU | `missile-gguf` (pour `GgmlType`) |
| `missile-tokenizer` | BPE octet Qwen (pré-tokenizer `qwen35`/`qwen4`), lu depuis les métadonnées GGUF | `missile-gguf` |
| `missile-model` | Configs des architectures + passe forward de référence CPU (f32) + états (KV, récurrent, PLE) | gguf, quant |
| `missile-hip` | Runtime HIP chargé dynamiquement, wrappers RAII (device, buffers, streams, events, modules, graphes, peer) | — |
| `missile-kernels` | Sources HIP gfx906 (`/kernels`), compilation en code object par `build.rs`, structures d'arguments `#[repr(C)]` | — |
| `missile-engine` | Exécution GPU : placement des poids, tensor parallelism 2 cartes, décodage, MTP spéculatif, échantillonnage | model, hip, kernels |
| `missile-cli` | Binaire `missile` : `inspect`, `generate`, `run`, `bench` (`--parallel N`), `needle` | tout |

## Contrats d'API (stables, à respecter entre crates)

### `missile-gguf`

```rust
pub enum GgmlType { F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
                    IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, I8, I16, I32, I64, F64,
                    IQ1_M, BF16, TQ1_0, TQ2_0, MXFP4 }          // discriminants = ids ggml
impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self>;
    pub fn block_len(self) -> usize;      // éléments par bloc (1 pour F32/F16/BF16)
    pub fn block_bytes(self) -> usize;    // octets par bloc
    pub fn row_bytes(self, n: usize) -> usize; // n multiple de block_len
}
pub enum MetaValue { U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), U64(u64), I64(i64),
                     F32(f32), F64(f64), Bool(bool), Str(String), Array(Vec<MetaValue>) }
pub struct TensorInfo { pub name: String, pub dims: Vec<u64>, pub ty: GgmlType, /* privé : fichier + offset */ }
// dims dans l'ordre ggml : dims[0] = longueur d'une ligne (contiguë), dims[1] = nombre de lignes, dims[2] = experts.
impl TensorInfo { pub fn n_elements(&self) -> u64; pub fn n_rows(&self) -> u64; pub fn row_len(&self) -> usize; pub fn n_bytes(&self) -> usize; }
pub struct GgufModel { /* mmaps + métadonnées fusionnées + tenseurs */ }
impl GgufModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self>;   // ouvre toutes les parties d'un fichier découpé
    pub fn meta(&self, key: &str) -> Option<&MetaValue>;
    pub fn get_u64(&self, key: &str) -> Result<u64>;       // accepte tout entier non signé/signé ≥ 0
    pub fn get_f32(&self, key: &str) -> Result<f32>;
    pub fn get_bool(&self, key: &str) -> Result<bool>;
    pub fn get_str(&self, key: &str) -> Result<&str>;
    pub fn get_u64_array(&self, key: &str) -> Result<Vec<u64>>;
    pub fn get_bool_array(&self, key: &str) -> Result<Vec<bool>>;
    pub fn get_str_array(&self, key: &str) -> Result<Vec<&str>>;
    pub fn architecture(&self) -> Result<&str>;            // general.architecture
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo>;
    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo>;
    pub fn data(&self, t: &TensorInfo) -> &[u8];           // octets bruts du tenseur (mmap)
}
```

### `missile-quant`

```rust
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()>; // dst.len() = nb d'éléments
pub fn dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32;                      // une ligne quantifiée · x
pub fn matvec(ty: GgmlType, w: &[u8], n_rows: usize, x: &[f32], y: &mut [f32]); // rayon, y[r] = ligne r · x
pub fn quantize_q8_0(src: &[f32], dst: &mut Vec<u8>);                         // utilitaire de test
pub fn supported(ty: GgmlType) -> bool;
```
Types à couvrir en priorité (fichiers Qwen4 publiés) : F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS ; puis Q2_K, Q3_K, Q5_0, Q5_1, Q4_1, MXFP4.

### `missile-tokenizer`

```rust
pub struct Tokenizer;
impl Tokenizer {
    pub fn from_gguf(m: &GgufModel) -> Result<Self>;  // tokenizer.ggml.{model,pre,tokens,merges,token_type,eos_token_id}
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32>;
    pub fn decode(&self, ids: &[u32]) -> String;       // UTF-8 avec remplacement
    pub fn token_bytes(&self, id: u32) -> &[u8];       // octets exacts (pour un affichage en flux)
    pub fn eos_id(&self) -> u32;
    pub fn token_id(&self, text: &str) -> Option<u32>; // jeton spécial, ex. "<|im_end|>"
    pub fn vocab_size(&self) -> usize;
}
```

### `missile-hip`

```rust
pub struct Hip;                                   // table de fonctions chargée une fois (libloading)
pub fn hip() -> Result<&'static Hip>;             // dlopen libamdhip64.so(.7|.6|.5) ; erreur claire si absent
pub fn device_count() -> Result<usize>;
pub fn set_device(id: usize) -> Result<()>;
pub struct DeviceBuffer { /* ptr, octets, device */ }   // Drop → hipFree
impl DeviceBuffer { pub fn alloc(device: usize, bytes: usize) -> Result<Self>; pub fn ptr(&self) -> *mut c_void;
                    pub fn len(&self) -> usize; pub fn upload(&mut self, src: &[u8], stream: &Stream) -> Result<()>;
                    pub fn download(&self, dst: &mut [u8], stream: &Stream) -> Result<()>; }
pub struct PinnedHost { /* hipHostMalloc */ }            // Drop → hipHostFree ; as_slice / as_mut_slice
pub struct Stream; pub struct Event; pub struct Module; pub struct Function; pub struct Graph; pub struct GraphExec;
impl Module { pub fn load(device: usize, code_object: &[u8]) -> Result<Self>; pub fn function(&self, name: &str) -> Result<Function>; }
impl Function { pub fn launch<A: Copy>(&self, grid: [u32; 3], block: [u32; 3], shared: u32, stream: &Stream, args: &A) -> Result<()>; }
// launch passe `args` (#[repr(C)]) via HIP_LAUNCH_PARAM_BUFFER_POINTER.
pub fn enable_peer_access(a: usize, b: usize) -> Result<bool>; // false si P2P indisponible
```

### `missile-kernels`

- Sources dans `/kernels/*.hip`, en-tête autonome `/kernels/include/gfx906.h` (pas d'en-tête ROCm : `__global__`, indices de thread, barrières, `sdot4`, DPP via builtins clang).
- `build.rs` compile tout en **un** code object `gfx906` (`clang -x hip --offload-arch=gfx906 --cuda-device-only -nogpulib -nogpuinc -O3`) ; compilateur trouvé via `MISSILE_HIP_CLANG`, puis `/opt/rocm/llvm/bin/clang`, puis Homebrew. Sans compilateur : la crate compile quand même et `CODE_OBJECT` vaut `None`.
- `pub static CODE_OBJECT: Option<&[u8]>;` et, par kernel, une structure d'arguments `#[repr(C)]` identique à la structure C.

## Référence CPU (`missile-model`)

- `Qwen4Config::from_gguf`, `Qwen35Config::from_gguf` (clés `qwen4exp.*` / `qwen35.*`).
- `Weights` : vue sur les tenseurs GGUF, accepte les variantes fusionnées (llama.cpp : `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) et séparées (llmx).
- `State` : résidu hc (4 × E), états conv + récurrents GDN, KV par couche QSA, clés d'indexeur compressées, contexte PLE (2 derniers ids + queue de conv).
- `forward(tokens, pos) -> logits` en f32. Validée contre HF sur un petit modèle aléatoire converti par le convertisseur llama.cpp (`scripts/make_tiny_qwen4.py`).

## Exécution GPU (`missile-engine`)

- `arch::ArchDims` : ce que le moteur doit savoir d'un hybride GDN, construit depuis `Qwen4Config` (`qwen4exp` : résidu à 4 flux, QSA, MoE, PLE) ou `Qwen35Config` (`qwen35`, Qwen3.8-27B : pré-norme à 1 flux, attention dense, FFN dense). Un seul moteur `hybrid::HybridEngine` sert les deux familles.
- `hybrid/weights.rs` → `upload.rs` : poids d'une carte (lecture du bloc `Gated`/`Norm`, mixer `Linear`/`Attention` avec indexeur optionnel, FFN `Moe`/`Dense`). La FFN dense passe par les kernels d'experts comme un expert partagé seul (k = 0, poids 1).
- `hybrid/blocks.rs` : séquences de kernels (projection, lecture du résidu, GDN, attention, MoE/SwiGLU, PLE, tête) ; `shard.rs` : tampons, tête MTP, lectures ; `step.rs` : description du pas en mémoire device ; `engine.rs` : 1 ou 2 cartes, pas multi-séquences, retour arrière par séquence ; `batch/` : batching continu ; `generate.rs` : une requête seule (le même `Batch` avec une séquence).
- **Plusieurs séquences à la fois** (`Slots { sequences, capacity }`, au plus `MAX_SEQS = 16`, `capacity` positions chacune) : `HybridEngine::step(&[SegmentInput { sequence, tokens }], snapshots)` fait un pas où chaque séquence apporte ses tokens (décodage, brouillons à vérifier ou morceau de prompt) ; les poids sont lus une fois pour toutes. `prefill_step` fait le même pas sans la projection sur le vocabulaire (248K lignes), pour les morceaux de prompt dont personne ne lit la sortie : le lot ne demande la tête que si une séquence décode ou si un prompt se termine dans le pas. Chaque séquence a sa mémoire (états et instantanés GDN, anneaux, caches K/V, clés de l'indexeur, anneau PLE, fenêtre n-gram côté hôte, mémoire des passes de la boucle, cache de la tête MTP). `rows(seq)` donne ses lignes dans le pas, `rollback(seq, keep)` ne touche qu'elle, `reset_sequence(seq)` réutilise ses tampons. La tête MTP fait un appel par profondeur de brouillon pour toutes les séquences (`mtp_draft`) ; pour les tokens vérifiés (`mtp_observe`), elle prend jusqu'à `MAX_T / hc` tokens consécutifs par appel (16 pour Qwen4) et saute la projection des brouillons, qu'on jetterait. Ses entrées `h` sont copiées dans un tampon avant l'appel, une copie par suite de lignes consécutives.
- `batch::Batch` : à chaque pas, le jeton suivant (et les brouillons) de chaque séquence qui décode, puis des morceaux de prompt des séquences en prefill (au plus `prefill_chunk` = 32 tokens quand d'autres décodent, pour borner leur latence ; 64 sinon). Chaque séquence a son générateur aléatoire, ses arrêts, `max_new`, son lookup ; un brouillon n'est gardé que s'il égale le choix du tronc, tiré ligne par ligne : la sortie ne dépend pas des autres séquences. Brouillons par séquence limités pour que le pas de vérification reste ≤ 8 tokens (règle dans `docs/RESEARCH.md` §11).
- `batch::server` : `batch_generator(engine, options)` donne un `BatchGenerator` (implémente `missile_model::generate::Generator`, à partager entre threads) et la `StepLoop` qui possède le moteur (`run()` sur le thread du moteur). Une requête attend dans une file qu'une place se libère. Elle est annulée quand `on_token` renvoie `false` ou quand son `CancelFlag` est levé (le serveur le lève dès que le client se déconnecte) : vérifié à chaque pas, pour les requêtes en file comme en cours, ce qui libère la place.
- Poids répartis sur 2 cartes en **tensor parallelism** (têtes d'attention/GDN, largeur des experts ou de la FFN dense, lignes de la tête) ; résidu répliqué. 2 sommes par couche faites dans le kernel producteur par écriture pair-à-pair + drapeau (P2P obligatoire, pas de repli par mémoire hôte).
- Pas de 1 à 64 tokens. `project` choisit le GEMV (≤ 8 tokens), le GEMM en tuiles (W8/W4 au-delà de 8) ou des paquets de 8 tokens dans le GEMV (matrices F16/F32). Instantanés GDN pour les pas de vérification de ≤ 8 tokens.
- Un pas = un `hipGraph` rejoué, une clé par taille de pas `T`, avec ou sans tête de sortie et avec ou sans instantanés : les grilles ne dépendent que de `T`, la répartition entre séquences est lue en mémoire device. La tête MTP : une clé par nombre de lignes de l'appel, avec ou sans projection des brouillons.
- Table n-gram (PLE) en RAM hôte, par mmap du GGUF : 10,7 Gio en IQ4_NL (Q4_K_M de ggml-org), 21,8 Go en Q8_0 (mxxm-t). 16 lignes par token, lues et déquantifiées en parallèle (rayon) avant la couche 1. Au chargement, `madvise(RANDOM + WILLNEED)` fait lire la table en arrière-plan, sans lecture anticipée autour de chaque ligne.
- `reset()` / `reset_sequence(seq)` repartent à la position 0 sans recharger (états GDN, anneaux de conv et PLE remis à zéro ; les caches d'attention n'en ont pas besoin, une case est toujours écrite avant d'être lue). `device_bytes()` donne la mémoire réservée par carte, `sequence_bytes()` la part des séquences (`sequences × capacity`).
- Correctifs de poids : `GgufModel::apply_patch(fichier)` remplace des tenseurs par nom (même forme, type libre) ; la CLI l'expose en `--patch` (ex. les projections modifiées d'une version « abliterated », téléchargées seules par `scripts/fetch_gguf_tensors.py`).
- Profondeur récurrente (Looped-Qwen4, `hybrid/recurrence.rs`) : `attach_loop(adapter)` avant le premier pas. Le cœur `L12..27` tourne T fois ; chaque passe supplémentaire a sa propre `LayerMemory` (états GDN, instantanés, KV). Les ponts (rang 128, f16) sont répliqués sur les 2 cartes et passent par `vm_loop_mix` + GEMV ; le nombre de sommes entre cartes par pas (`sums_per_step`) compte les passes en plus.
- MTP (Qwen4) : tête `blk.40` (fichier `mtp-*.gguf`), vocabulaire de brouillon réductible, vérification de k brouillons en un pas, retour arrière de l'état GDN par instantanés (par séquence). Le MTP de Qwen3.8-27B tourne sur la référence CPU, pas encore sur le GPU.
