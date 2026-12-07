# DEVLOG

Journal append-only des décisions et des bugs non triviaux.

## 2026-12-05 — Démarrage, recherche et choix d'architecture

**Quoi.** Recherche sur l'état de l'art MI50 (llmx, reinstinct, furnace, Strata, AlwaysLearning, NInfer V100), analyse de Qwen4-35B-A3B (sorti le 2026-12-04) et choix d'architecture du moteur. Rapport : `docs/RESEARCH.md`.

**Pourquoi.** L'objectif est la vitesse de décodage par requête. À 3 G paramètres actifs, les moteurs existants n'utilisent que 15-20 % de la bande passante HBM : le temps part dans les ~1500 lancements de kernels par token et dans les synchronisations. La stratégie vise donc d'abord le nombre de kernels et leur occupation, puis le tensor parallelism et le MTP.

**Cheminement.**
- Base demandée : llmx (C++). Réécriture de l'**hôte** en Rust ; les kernels restent en HIP C++ (Rust ne cible pas proprement amdgcn). reinstinct a fait le même choix.
- Écarté : rocBLAS / bibliothèques ROCm (plus de kernels gfx906 dans ROCm 7), hipRTC (compilation au démarrage), kernels persistants à barrière de grille (échec mesuré par llmx).
- Écarté pour Qwen4-35B : l'offload d'experts façon Strata (tout tient dans 64 Go) ; l'expert parallelism (charge déséquilibrée, résidu GR répliqué de toute façon).
- Compilation des kernels sans ROCm : en-tête maison `kernels/include/gfx906.h` + clang Homebrew (cible AMDGPU incluse) → on vérifie registres et occupation sur le Mac.
- Oracle de correction : petit Qwen4 aléatoire (toutes les briques, tailles jouets) créé avec `transformers` main, converti par le convertisseur llama.cpp, logits HF sauvegardés (`scripts/make_tiny_qwen4.py`).

**Bugs & fix.**
- Premier petit modèle : l'indexeur QSA avec 2 têtes donnait des scores ReLU nuls en égalité → top-k ambigu, logits HF différents entre prefill et pas-à-pas à partir du token 27. Fix : 8 têtes d'indexeur, les deux chemins HF sont alors identiques.
- Le convertisseur llama.cpp exige des couches MTP pour Qwen4 : `--no-mtp` pour le petit modèle (HF n'implémente pas le MTP).

## 2026-12-05 — Référence CPU validée, kernels gfx906, moteur GPU émulé

**Quoi.**
- Crates `opti-gguf`, `opti-quant` (16 formats, bit-exact avec gguf-py), `opti-tokenizer` (identique à HF sur 34 cas + 3000 chaînes aléatoires), `opti-hip` (runtime HIP par `dlopen`, RAII), `opti-kernels` (code object gfx906 compilé par le clang Homebrew + émulateur CPU des mêmes sources), `opti-model` (référence CPU Qwen4 et Qwen3.8-27B), `opti-engine` (repack, placement TP, runner par carte, moteur 1-2 cartes), `opti-cli` (`inspect`, `generate`).
- Référence CPU Qwen4 : écart max 2e-4 avec HF sur 41 pas (petit modèle aléatoire). Sur le **vrai Qwen4-35B-A3B Q4_K_M**, elle répond correctement, et le MTP donne 2,82-2,95 tokens par passe sur du code.
- 25 kernels gfx906 écrits et testés en émulation contre la référence. Aucun scratch ; au plus 84 VGPR.

**Pourquoi.** Sans MI50 sous la main, chaque kernel doit être vérifié autrement. D'où le choix : la référence CPU est validée contre HF, puis chaque kernel est validé contre la référence en émulation, et enfin le pas complet du moteur en émulation.

**Cheminement.**
- Kernels sans en-têtes ROCm (`gfx906.h` maison) : la compilation marche sur Mac et ne dépend pas de la version de ROCm installée.
- Émulateur à fibres : `__shared__`, barrières et opérations de wave fonctionnent. Deux GPU émulés peuvent tourner en parallèle, ce qui permet de tester le all-reduce à drapeaux.
- Valeurs variables (position, tokens) dans un `StepInfo` en mémoire device, pour qu'un pas puisse être rejoué en `hipGraph`.
- MTP : profondeur mesurée (voir RESEARCH §5.1). k=2 est le bon réglage ; 5 ou 7 serait plus lent à cause de l'union des experts en vérification.

**Bugs & fix.**
- Le convertisseur llama.cpp réordonne les têtes V du GDN (ordre « tiled ») : la tête v `j` lit la tête k `j % Hk`. La référence suit l'ordre GGUF, ce qui donne le bon résultat du premier coup contre HF.
- Les kernels MoE ne lisent que du W8/W4 : le moteur requantifie les experts en flottant (le petit modèle f32 faisait planter l'émulateur).
- Anneau de conv du GDN : `K−1+MAX_T` emplacements. Sinon, avec T>1, deux blocs qui partagent une tête k s'écrasent mutuellement l'historique.

## 2026-12-05 — Moteur complet en émulation : TP 2 cartes, MTP, retour arrière

**Quoi.** `opti-engine` fait maintenant tourner un pas Qwen4 complet, sur 1 ou 2 GPU :
- PLE avec les lignes de la table lues côté hôte, Gated Residual, GDN, QSA, MoE et tête de sortie ;
- sommes entre cartes par drapeaux ;
- tête MTP, vérification spéculative avec instantanés GDN et retour arrière ;
- graphes HIP rejoués, échantillonnage sur les meilleurs candidats calculés sur le GPU.

Tests émulés contre la référence CPU (`crates/engine/tests/qwen4_emulated.rs`) : 1 carte ~2 % d'écart RMS relatif, ce qui correspond au bruit de quantification A8/W8. 2 cartes : ~1 %. La tête MTP colle aussi. Le spéculatif donne exactement la même sortie que le décodage simple.

**Pourquoi.** C'est le chemin complet qu'on lancera sur les MI50. L'émulation valide la logique (indices, états, ordre des kernels, échanges entre cartes) ; il ne restera à mesurer que la vitesse et le comportement mémoire réel.

**Cheminement.**
- Le modèle de test a un vocabulaire réduit à 4096 (`scripts/shrink_vocab.py`) : en émulation, la tête de 248K lignes prenait plusieurs minutes par pas.
- Une variante `tp` du petit modèle (têtes v de 32, experts de 64) se découpe proprement en 2 : sinon les tranches de colonnes ne sont pas alignées sur 32.
- Les experts sont toujours requantifiés en W8/W4 : les kernels MoE ne lisent que des entiers.

**Bugs & fix.**
- **Anneau PLE trop court** : 10 lignes, indexées par position. Une étape de vérification rejetée réécrivait la ligne que lit le token suivant (position p−9 et p+1 tombent sur le même emplacement) ; après retour arrière, l'écart montait à 12-26 %. Fix : `(noyau−1)·dilatation + MAX_T` = 17 lignes, la même règle que l'anneau de conv du GDN.
- **Somme entre cartes au premier pas** : l'epoch vaut `seq·stride + offset` et un appel attend `drapeau ≥ epoch`. Avec `seq = 0` et des drapeaux à 0, le premier appel n'attendait pas le pair et lisait des données périmées (écart de 30-60 %). Fix : `seq` démarre à 1.

## 2026-12-05 — Prefill par pas de 64, moteur commun Qwen4 / Qwen3.8-27B, brouillon réduit

**Quoi.**
- Kernels : pas de 1 à 64 tokens (`MAX_T` 8 → 64), nouveau `opti_gemm` (tuile 64 lignes × 64 tokens, `sdot4`, 76 VGPR sans spill) ; le GEMV reste le chemin du décodage (≤ 8 tokens). Instantanés GDN limités aux 8 premiers tokens (`MAX_SNAPSHOTS`).
- Moteur : `opti_engine::qwen4` devient `hybrid` + `arch::ArchDims`. Le même moteur charge `qwen4exp` (Qwen4-35B-A3B) et `qwen35` (Qwen3.8-27B dense) : lecture du bloc `Gated`/`Norm`, indexeur QSA optionnel, FFN `Moe`/`Dense`. La FFN dense passe par les kernels d'experts comme un expert partagé seul. La tête MTP marche pour les deux familles.
- `shard.rs` découpé : `blocks.rs` (séquences de kernels), `exchange.rs` (somme entre cartes). `project()` choisit GEMV, GEMM ou paquets de 8 tokens (matrices F16/F32).
- Mesuré sur le vrai Qwen4-35B-A3B (CPU) : brouillon MTP limité aux 32K premiers ids → 2,59 tokens/passe au lieu de 2,74, pour une tête 7,6× plus légère.
- Vrai Qwen3.8-27B Q4_K_M sur la référence CPU : « The capital of France is Paris. », MTP Q4_0 k=2 → 3 tokens/passe (6/6). Très lent sur le Mac (18 Gio de poids pour 24 Go de RAM : 0,01 tok/s), mais juste.

**Pourquoi.** Le prefill était à 8 tokens par pas avec les kernels de décodage ; les GEMM en tuiles sont la base de tout prefill rapide sur gfx906. Qwen3.8-27B partage 90 % des briques de Qwen4 (GDN, attention à porte, mêmes tenseurs GGUF) : un moteur commun évite de dupliquer 1500 lignes.

**Cheminement.**
- GEMV qui boucle au-delà de 8 tokens : essayé par l'agent kernels, 41-121 VGPR au lieu de 36 → gardé tel quel, GEMM à part.
- Moteur `qwen35` séparé : écarté (duplication). Les différences tiennent dans 3 enums.
- Le MTP de Qwen3.5 lit la ligne finale **normée** du tronc (pas le résidu brut comme Qwen4) : tampon `normed` dédié, sinon l'appel MTP écrase `x` avant que `mtp_observe` ne le relise.

**Bugs & fix.**
- Écart de 5 % entre le moteur émulé et la référence CPU sur le petit Qwen3.5 : ce n'est pas un bug. La référence CPU bouge déjà de 3-12 % (Qwen3.5) et jusqu'à 24 % (Qwen4) entre poids f32 et Q8_0 : ces modèles aléatoires amplifient le bruit int8. Ajout d'un test plus strict, moteur contre lui-même : pas de 30 tokens contre 30 pas de 1 → 1e-7 ; retour arrière → 0,0.
- Petit Qwen4 en Q8_0 : un pas de 24 tokens colle au décodage token par token jusqu'au token 12 (1e-7), puis saute à 6 % au token 13 et reste à ~1 %. Ce n'est pas un bug d'indexation, deux vérifications le montrent. (1) Avec un autre découpage ([4,20,16]), le saut tombe sur le même token absolu, pas sur la même place dans la tuile. (2) Avec des pas ≤ 8 (GEMV seul), l'égalité est bit à bit ; en f32 (sans GEMM), tous les chemins T>8 restent sous 2e-3 sur 40 tokens. Cause probable, non vérifiée directement : le GEMM somme les blocs dans un autre ordre, et cet écart de 1e-7 suffit à changer un choix discret (expert du MoE) au token 13. Le test strict de Qwen4 utilise donc le fixture f32 ; le GEMM est vérifié à 1e-7 sur le Qwen3.5 dense.

## 2026-12-05 — Looped-Qwen4 (profondeur récurrente) dans la référence CPU

**Quoi.** `opti generate --loop DIR` charge l'adaptateur Looped-Qwen4-35B-A3B (export `mlx/default_t{2,3}`) : le cœur `L12..27` tourne T fois, avec un état GDN et un cache KV par passe. Fichiers : `opti-model::safetensors` (lecteur minimal), `qwen4/loop_adapter.rs` (ponts), `qwen4/looped.rs` (modèle bouclé ; la tête MTP de base sert de brouillon). `Qwen4Model::run_layers` factorise le pas.

**Pourquoi.** Gain annoncé de +18 points sur LiveCodeBench sans toucher aux poids. Il fallait savoir combien ça coûte sur nos cartes et si le MTP reste utilisable.

**Cheminement.**
- Référence de la maths : le plugin vLLM (`layers.py`), qui a produit les scores publiés. `scripts/make_loop_fixture.py` lance ses modules torch sur le checkpoint canonique ; le Rust qui lit l'export MLX donne les mêmes valeurs à 1e-6. Ça valide aussi le pliage des portes par passe (`p_idx = p−1`, `rem_idx = T−1−p`).
- Test d'invariant : avec les portes fermées, chaque passe recalcule le cœur sur l'ancre avec sa propre mémoire, donc on retrouve exactement le modèle de base.
- Mesuré sur le vrai modèle : avec MTP k=3, 2,67 (T=3) et 2,74 (T=2) tokens par passe, contre 2,74 sans boucle. La tête MTP d'origine suffit.

**Bugs & fix.** Le checkpoint canonique range les tenseurs par flux en `[4, 2048]`, alors que les modules vLLM attendent `[8192]` : il faut les aplatir dans le script de référence.

## 2026-12-05 — Boucle sur GPU, versions « abliterated », contexte 1M

**Quoi.**
- Looped-Qwen4 dans le moteur GPU (`hybrid/recurrence.rs`, kernel `opti_loop_mix`) : une mémoire par passe, des ponts de rang 128 en f16 dans le GEMV. Ça marche sur 2 cartes, avec le MTP, le retour arrière et le prefill. `HybridEngine::reset()` repart à zéro sans recharger.
- `opti score` (NLL d'un texte, `tests/score/`), `--patch` (remplacer des tenseurs par nom), `scripts/fetch_gguf_tensors.py` (télécharger ou comparer quelques tenseurs d'un GGUF distant).
- Contexte 1M : clés brutes de l'indexeur QSA en anneau (`ratio − 1 + MAX_T` lignes au lieu de N : −5 Gio par carte à 1M), mémoire réservée affichée au chargement, `opti needle` (3 aiguilles à 10/50/90 % + un calcul, avec mesure de vitesse).

**Pourquoi.** Armand voulait savoir si la boucle améliore vraiment le modèle sur nos cartes, si la version OBLITERATED est meilleure à vitesse égale, et si le contexte d'1M tokens tient sans dégradation.

**Cheminement.**
- Q8_0 complet : seulement +8 % d'octets lus par token par rapport au Q4_K_M de ggml-org, qui garde déjà les parties denses en 8 bits. Il tient sur 2 cartes, mais le contexte maximal tombe à 512K.
- OBLITERATED : plutôt que télécharger 55 Go, comparaison octet par octet du Q8_0 distant (requêtes HTTP partielles). Seules les projections de sortie des couches 6 à 39 et la tête changent, d'où le format « patch ».
- Mesures NLL (RESEARCH §8 et §9) : la boucle aide un peu sur les maths, ne change rien sur le code ; l'OBLITERATED fait mieux sur le code, mais peut-être grâce au Q8_0 du patch (contrôle à mesurer).

**Bugs & fix.**
- Le test « moteur bouclé contre référence CPU » échouait (médiane 4,6 %, pic 26 %), avec des portes 10 fois plus ouvertes que les vraies : les 3 passes amplifient le bruit A8. Pour séparer bruit et bug, ajout de deux tests exacts : portes fermées = moteur sans boucle (0,0), et pas multiples = pas de 1 (4e-7). Le test contre le CPU garde une borne adaptée (médiane 8 %).
- Le téléchargement par plages restait bloqué sans erreur sur une connexion figée : délai de 60 s et 5 essais.
- Le 1er fichier d'un GGUF découpé de ggml-org fait 11 Mo, moins que le premier morceau lu : on accepte une réponse plus courte en fin de fichier, et l'architecture est lue dans la partie 1.

## 2026-12-05 — Le projet s'appelle Vega Missile

**Quoi.** `opti` devient **Vega Missile** (dépôt https://github.com/STOOOKEEE/vega-missile) :
- binaire `missile` (`missile run`, `missile bench`, `missile needle`…) ;
- crates `missile-*` ;
- kernels et macros préfixés `vm_` / `VM_` (en-têtes `kernels/include/vm.h`, `vm_args.h`) ;
- variable `MISSILE_HIP_CLANG` (ex-`OPTI_HIP_CLANG`).

Les entrées précédentes de ce journal gardent l'ancien nom (`opti`).

**Pourquoi.** La puce des MI50 s'appelle Vega 20, et Vega est aussi la fusée de l'ESA. Le nom est libre sur crates.io et sur GitHub.

**Cheminement.** Remplacements à frontière de mot (`\bopti\b`, `opti_`, `OPTI_`) pour ne pas toucher `Option` ni `optimal`. Les identifiants de crates (`opti_model`…) sont traités avant le préfixe des kernels. Contrôles : le code object gfx906 contient bien les 23 kernels `vm_*`, clippy est propre et les tests passent.

## 2026-12-06 — API compatible OpenAI (`missile serve`)

**Quoi.** `missile serve` expose `/v1/models` et `/v1/chat/completions`, en streaming SSE ou non, avec l'usage des tokens. Le serveur prend en charge les appels d'outils (format XML de Qwen4, converti en `tool_calls` OpenAI), la séparation réflexion (`reasoning_content`) / réponse, `reasoning_effort`, les chaînes `stop`, une clé par personne (`--api-keys`, comparaison en temps constant) et une limite de requêtes simultanées par clé. Il écrit un log par requête sans le contenu des messages, et envoie un battement toutes les 15 s pour que Cloudflare ne coupe pas les longues réponses. Le backend CPU (`--cpu`) marche sur le vrai Qwen4 ; le backend GPU se branche via le trait `Generator` (`crates/model/src/generate.rs`). Doc : `docs/API.md`.

**Pourquoi.** Servir Hermes, le Mac et quelques amis depuis le même serveur, avec n'importe quel client OpenAI.

**Cheminement.**
- Template de chat porté depuis la référence Python de Qwen (`encoding_qwen4.py`) et vérifié octet par octet sur 17 conversations : outils, résultats d'outils, chaque niveau d'effort, historique de réflexion.
- Le serveur ne sérialise rien : chaque requête tourne sur son propre thread, et c'est le générateur qui regroupe les requêtes (batching continu dans le moteur GPU).
- axum + tokio, parce que le streaming SSE et l'annulation à la déconnexion du client y sont simples à faire proprement.

**Bugs & fix.** Le template exige l'ordre des clés JSON de Python : `serde_json` passe en `preserve_order` dans tout le workspace.

## 2026-12-06 — Plusieurs requêtes à la fois (batching continu), `missile serve` sur GPU

**Quoi.**
- Le moteur GPU sert jusqu'à 16 séquences dans le même pas. `StepInfo` décrit un pas comme une liste de segments (un par séquence) ; chaque kernel lit l'état de la séquence de son token (GDN, K/V, indexeur, PLE, boucle, tête MTP).
- `hybrid/batch` : admission, prefill par morceaux de 32 tokens à côté des décodages, brouillons MTP / lookup par séquence (au plus `8/B − 1`), annulation, file d'attente. `BatchGenerator` implémente `Generator`.
- `missile run/bench/serve --parallel N --context C` ; `bench --parallel N` mesure le débit total.
- `missile serve` tourne sur le GPU par défaut, avec les mêmes options que `missile run` ; `--cpu` pour la référence.

**Pourquoi.** En décodage, la MI50 attend la mémoire : un pas qui sert B requêtes lit les poids une seule fois pour toutes. Calculé (RESEARCH §11) : ~140 tok/s pour une requête seule, ~790 tok/s au total pour 8.

**Cheminement.**
- Les grilles des kernels ne dépendent que du nombre de tokens du pas : les graphes HIP restent indexés par (tokens, instantanés), pas par la composition du lot.
- Brouillons limités pour que le pas de vérification reste ≤ 8 tokens, donc dans le GEMV où chaque poids est lu une fois.
- Sortie identique à une séquence seule : chaque séquence a son propre générateur aléatoire et tire ses tokens ligne par ligne.
- Les slots survivent aux requêtes (seul `admit` remet une séquence à zéro) : le cache de préfixe pourra reprendre un slot garé.
- Serveur : la boucle du moteur reste sur le fil principal (le moteur emprunte le GGUF), le serveur HTTP tourne sur un autre fil. Si le moteur s'arrête sur une erreur, le serveur s'arrête proprement (`with_graceful_shutdown`) au lieu de refuser chaque requête.

**Bugs & fix.**
- Le premier test comparait une séquence en lot à une séquence seule en pas de 1 token : il mesurait l'arrondi dû à la taille du pas, pas une fuite. Comparaison refaite à tailles de pas identiques (logits à 1e-6 près, mêmes tokens).
- Un pas mixte peut faire basculer un arrondi int8 (~2e-3 sur une séquence). C'est du bruit : une séquence qui lirait la mémoire d'une autre donnerait ~100 % d'écart.

## 2026-12-06 — Cache de préfixe des conversations (référence CPU)

**Quoi.** Un agent comme Hermes renvoie toute la conversation à chaque tour. Le cache garde l'état du modèle à la fin de chaque prompt et de chaque réponse, et reprend au plus long préfixe déjà vu : seul le nouveau message est lu. Index par (portée, tokens) avec éviction des plus anciens selon un budget en octets (`crates/model/src/prefix_cache.rs`), générateur CPU avec cache (`crates/model/src/serial.rs`), `--prefix-cache-mib` et `usage.prompt_tokens_details.cached_tokens` dans le serveur. `Generator::generate` renvoie `GenerationOutcome { reason, cached_tokens }` ; `GenerationRequest.cache_scope` = nom de la clé d'API. Conception et plan GPU : `docs/CACHE.md`.

**Pourquoi.** Sans cache, un prompt système de 15-20K tokens est relu à chaque tour. Mesuré sur le vrai Qwen4 (CPU, 2 tours) : 334 tokens sur 348 repris, réponse identique à celle sans cache.

**Cheminement.**
- Le KV des couches d'attention se coupe à n'importe quelle position, mais l'état GDN ne se rembobine pas : il faut des instantanés pris aux bons moments (fin de prompt, fin de réponse), pas une troncature.
- Le template Qwen4 garde le prompt du tour N comme début du tour N+1. La réponse générée n'est reprise que si l'historique la réécrit à l'identique (espaces autour de la réflexion, arguments d'outils réécrits) ; sinon on repart de la fin du prompt précédent. Changer `reasoning_effort` vide tout le cache (il est dans le prompt système).
- Portée = clé d'API : un utilisateur ne peut pas deviner le prompt d'un autre au temps de réponse ; deux clés ne partagent donc pas leur prompt système.
- Sur GPU (à faire) : garder le slot du batching à la fin d'une requête au lieu de le vider, puis copier les états en RAM.

**Bugs & fix.** Lors de la fusion avec le batching, le générateur GPU renvoie `cached_tokens: 0` et `--prefix-cache-mib` n'est accepté qu'avec `--cpu`, pour ne pas laisser croire que le cache marche sur GPU.

## 2026-12-06 — Annuler une requête dès que le client part

**Quoi.** `GenerationRequest.cancel` (`CancelFlag`, drapeau partagé). Le serveur le lève dès que la connexion se ferme (tâche qui attend `closed()` sur le canal de la réponse). La boucle du moteur GPU le vérifie à chaque pas, pour les requêtes en file comme en cours, et répond « annulée » ; la référence CPU le vérifie avant chaque token de prompt.

**Pourquoi.** L'annulation passait seulement par le rappel `on_token`, donc au premier token : un client parti pendant la lecture d'un long prompt (Hermes envoie 15-20K tokens) laissait le prefill aller au bout, avec sa place et son quota par clé.

**Cheminement.** Un drapeau dans la requête plutôt qu'un second rappel : la boucle du moteur tourne sur un autre thread et doit pouvoir le lire sans appeler le client. Une requête annulée pendant son prompt n'est pas mise en cache (état à moitié lu).

**Bugs & fix.** Trouvé pendant l'essai réel de `missile serve` sur le moteur émulé : après avoir coupé 4 clients, le serveur refusait les suivants (« au plus 4 requêtes par clé ») tant que leurs prompts n'étaient pas lus. Test HTTP de non-régression : il échoue sans la correction (aucune annulation en 5 s) et passe avec.

## 2026-12-06 — Loop4-HC v3.0 (référence CPU)

**Quoi.** Second adaptateur de boucle pour Qwen4-35B-A3B (0xBakeer), reconnu par `--loop DIR` (trait `Recurrence` commun avec Titus) : entrée « Depth-AttnRes », mixeurs après les couches QSA, modes uniforme, Prompt-Split (prompt en T=1, `CausalModel::end_prompt` au début de `decode`) et LoopCD-Hidden. `missile score` donne aussi le NLL de la réponse seule. Détails et mesures : RESEARCH §8.1.

**Pourquoi.** Il annonce mieux que Titus. Mesuré chez nous : −0,03 nat sur une réponse de code, rien sur les maths ; leurs gains publiés restent dans le bruit statistique.

**Cheminement.**
- Le forward est établi à partir de trois sources qui concordent (vLLM, MLX, entraînement) ; parité ≤ 3e-6 sur les vrais ponts et sur le forward complet du petit modèle.
- Prompt-Split recommandé : le mode uniforme dégrade les tokens du prompt, le Prompt-Split donne la même réponse et un prefill au prix de la base.
- Fusion avec le cache de préfixe : en Prompt-Split, une requête lit tout son prompt (réponses précédentes comprises) en T=1, alors que la réponse a été générée en boucle. L'instantané de fin de génération n'est donc pas gardé (`CausalModel::reads_as_prompt`) ; on reprend à la fin du prompt précédent.

**Bugs & fix.** Sans la règle ci-dessus, le tour 2 repris du cache donnait d'autres tokens qu'à froid (test `prefix_cache_resumes_a_prompt_split_loop_exactly`, échec vérifié puis correction). `Recurrence` devient `Send + Sync` pour que `serve --cpu` garde l'adaptateur pour toute la durée du processus.

## 2026-12-06 — Drafter DFlash2 (référence CPU)

**Quoi.** `crates/model/src/dflash/` : le drafter `RadixArk/Qwen4-35B-A3B-Dflash2` (5 couches à fenêtre glissante, contexte tiré de l'entrée de l'attention des couches 20/24/28/32/36 de la cible, bloc de 8 lignes, sélecteur de rang 256), qui propose 7 tokens en une passe. `Qwen4Model::step_with_taps` (`step` inchangé), lecture BF16 des safetensors, `missile generate --dflash DIR`. Mesures : RESEARCH §5.2.

**Pourquoi.** Le MTP plafonne vers 2,7-2,8 tokens par passe ; DFlash2 en fait 6,89 sur du code (2,74 sur du texte), pour une passe qui coûte environ un quart de pas quel que soit le nombre de brouillons.

**Cheminement.**
- La branche SGLang du jour de sortie n'est pas publique : calcul reconstitué depuis le code SGLang publié et qwengine ; le très bon taux d'acceptation confirme la lecture des couches (sortie de la couche `id` = entrée de la couche `id + 1`).
- Le vocabulaire réduit à 32K coûte plus cher qu'avec MTP (−18 % sur le code) : à garder seulement si la tête de sortie domine sur GPU.
- Le nombre de brouillons doit suivre l'acceptation (7 sur du code, 2-3 sur du texte), comme le contrôleur de qwengine.

**Bugs & fix.** Une modification de `safetensors.rs` est d'abord partie dans l'arbre principal (chemin relatif) ; reportée dans la branche et retirée de l'arbre principal, vérifié sans trace.

## 2026-12-07 — Premier essai sur une vraie MI50, chargement couche par couche

**Quoi.** Mise en route sur le serveur : Proxmox déplacé sur une ASUS B550-F (Ryzen 9 5900X, 32 Go), une MI50 en PCIe 4.0 x16, conteneur LXC Ubuntu 24.04 avec ROCm 7.2.4 (runtime HIP et clang seulement). Validés sur la carte : tests du runtime HIP, kernel de test, petit modèle identique à la référence CPU, vrai Qwen4 juste. Premières mesures dans RESEARCH §12 : 53 tok/s en génération, 86 avec MTP k=2, 60 en lecture de prompt. Correctif : `DevWeights::load` convertit et envoie chaque couche avant de passer à la suivante (`ShardHead` + `LayerMats::load`), à la place de `ShardWeights` qui gardait tout le modèle converti en RAM.

**Pourquoi.** Le premier lancement de Qwen4 a été tué faute de mémoire dans le conteneur (12 Go) : le moteur gardait les ~22 Go de poids convertis en RAM avant de les envoyer. Le serveur n'a que 32 Go, partagés avec la VM Debian.

**Cheminement.**
- Conteneur LXC plutôt que VM : pas de reset bug de la Vega 20, le pilote est celui de l'hôte, le P2P passe par la vraie topologie PCIe.
- Carte X99 abandonnée : un seul slot x16 utile, comme la B550-F, mais la B550-F donne du PCIe 4.0 et un CPU plus rapide. Les 64 Go de RDIMM ne marchent pas sur AM4.
- Les fréquences et l'occupation de la carte (100 %, 1000/1800 MHz) montrent que la lenteur vient des kernels, pas d'un réglage d'énergie.

**Bugs & fix.**
- OOM du conteneur au chargement (vérifié par `dmesg` et `memory.events`) : chargement couche par couche, Qwen4 se charge maintenant en 38 s.
- DNS du conteneur hérité de Tailscale (`100.100.100.100`) : apt bloqué ; DNS de la box.
- Les tests de kernels compilent l'émulateur avec `clang++` : `CXX=/opt/rocm/llvm/bin/clang++` dans le conteneur.
- Copie des modèles depuis le Mac : le rsync de macOS ne connaît pas `--append-verify` et sa comparaison par blocs saturait le CPU ; suite envoyée en flux SSH puis vérifiée par SHA-256.

## 2026-12-07 — Corrections de l'audit : PLE sur plusieurs cœurs, tête sautée en prefill, MTP groupé

**Quoi.** Trois corrections du moteur GPU, mesurées sur une MI50 (slot PCIe 3.0 x4), prompt de 4096 tokens :
- Table PLE (10,7 Gio, pas 4,9 comme la doc le disait) : `GgufModel::prefetch_for_random_reads` (`madvise` RANDOM + WILLNEED) au chargement, lignes d'un pas lues et déquantifiées en parallèle (rayon).
- `HybridEngine::prefill_step` : un pas sans la projection sur le vocabulaire (248K lignes, top-k compris) ; le lot ne la demande que si une séquence décode ou si un prompt se termine dans le pas.
- `mtp_observe` : jusqu'à `MAX_T / hc` tokens consécutifs d'une séquence par appel de la tête MTP (16 pour Qwen4, au lieu d'un appel par token), sans projection des brouillons ; copies des entrées `h` regroupées par suite de lignes.

Lecture du prompt 88,9 → 175 tok/s (168 avec MTP) ; décodage MTP k=2 71,9 → 82,1 tok/s, et 73,7 → 90,3 avec `--draft-vocab 32768` ; sans MTP inchangé (49-50) ; 4 requêtes : 10 → 18,3 tok/s au total. Mêmes réponses et mêmes brouillons acceptés.

**Pourquoi.** Audit externe et profil `rocprofv3` : la carte attendait l'hôte les deux tiers du temps en prefill (un seul cœur à 90 % et ~390 Mo/s lus sur le NVMe pour la table PLE), la tête de sortie tournait sur les 64 lignes de chaque morceau de prompt alors qu'une seule sert, et la tête MTP faisait 64 appels séquentiels par morceau.

**Cheminement.**
- Garder la table PLE en RAM anonyme (copie de 10,7 Gio) aurait garanti l'absence de lecture disque mais pris la moitié de la RAM du conteneur ; le cache de pages suffit une fois le conteneur à 18 Go, et le parallélisme masque les lectures restantes.
- Tête sautée : la lecture du résidu (`head_input`) reste, car la tête MTP de Qwen3.8 lit sa sortie normalisée.
- MTP groupé : les tampons de la tête passent de `sequences` à `MAX_T / hc` lignes ; une séquence n'apparaît qu'une fois par appel (règle de `StepInfo`), ses tokens restants partent dans l'appel suivant.

**Bugs & fix.**
- Le petit modèle aléatoire s'écarte de la référence CPU dès le 3e token sur un prompt de 127 tokens, avec l'ancien binaire comme avec le nouveau (activations arrondies sur 8 bits, sorties presque à égalité) ; le prompt court reste identique, et les suites émulées comparent les logits avec tolérance. Hypothèse, non prouvée.
- Une compilation de `llama.cpp` lancée en même temps dans le conteneur a divisé par deux une mesure de prefill de l'ancien binaire (42 contre 86 tok/s, MTP + vocabulaire réduit) : mesure écartée, les compilations passent désormais en `nice -n 19` et toute commande GPU par `flock /tmp/gpu.lock`.

## 2026-12-07 — Kernels du décodage et MoE groupé en prefill

**Quoi.** Après les corrections de l'audit, profils séparés lecture du prompt / décodage (`~/profile.sh`, `~/gemv_rows.py` dans le conteneur) puis, mesuré sur la MI50 (slot PCIe 3.0 x4) :
- `vm_gemv` : lignes W8/F16/F32 d'au moins 4 096 colonnes réparties sur les 4 waves d'un bloc (somme en LDS), chemin F16/F32 par 4 éléments au lieu d'un. Les projections `hc_*_down_inject` (260 lignes × 8 192 colonnes, 121 appels par token, la moitié du temps GEMV au décodage) passent de 27 à 9 µs.
- `vm_group_norm_quant` en blocs de 1 024 fils (4 blocs seulement au décodage) : 12,3 → 6,7 µs.
- `vm_topk_logits` : tri bitonique en LDS pour k > 4 au lieu de k tours de réduction (mêmes candidats, vérifié en échantillonnage).
- MoE groupé par expert (agent `MoeGrouped`) : `vm_moe_sort` → `vm_moe_group_gate_up` → `vm_moe_group_down` → `vm_moe_combine`, pour les pas de plus de 8 tokens.
- Attention de prefill (agent `AttnPrefill`) : `vm_attn_prefill` pour les pas de plus de 8 tokens, mêmes arguments et mêmes partiels que `vm_attn_decode` (fusionnés par `vm_attn_merge`) ; un workgroup par (token, tête KV, part des clés), tuiles de 64 clés en LDS avec chargement de la suivante pendant le calcul. 6,25 → 0,49 ms par appel à 4 096 tokens de contexte.
- Résultat du binaire final (tableau dans RESEARCH §12.1) : lecture d'un prompt de 4 096 tokens 198 → 346 tok/s ; génération sans MTP 63,2 → 74,6 tok/s sur un prompt court (llama.cpp : 61,6) et 53,4 → 58,8 à 4K de contexte (llama.cpp : 58,0) ; 4 requêtes 19,7 → 27,2 tok/s au total.

**Pourquoi.** Au décodage, `vm_gemv` (40 %) et `vm_hc_up_mix` (16 %) dominaient ; en prefill, le MoE (41 %) puis l'attention (21 %). Le profil par taille de matrice a montré que le GEMV perdait son temps sur peu de lignes très longues (une wave par ligne : 260 waves pour toute la carte) et sur le chemin F16 (un élément de 2 octets par lane et par pas).

**Cheminement.**
- `vm_hc_up_mix` en 3 kernels (`vm_hc_low` → GEMV/GEMM → `vm_hc_gate_mix`) : écarté, le GEMV traite mal des lignes de 256 colonnes (17,6 µs) et les 2 lancements de plus coûtent ; patch gardé dans `~/vm-patches/` (Mac). Poids chargés par paquets de 8 dans le kernel fusionné : plus lent (38,6 contre 34 µs, plus de registres).
- GEMV à 8 éléments par lane : 61 VGPR, 4 waves/SIMD ; à 4 éléments, 48 VGPR et 5 waves (36 et 7 avant) : gardé à 4.
- MoE groupé limité aux pas de plus de 8 tokens (morceaux de prompt) : sur les petits pas (décodage, vérification), son ordre de sommation fait dériver le test `rollback_in_one_sequence_leaves_the_others` de `batch_emulated` (médiane 1,33e-3 pour une limite de 1e-3) ; le gain y reste à mesurer.
- Le top-k par tri sert l'échantillonnage réel (Open WebUI, Hermes) : 0,65 ms par token avant.

**Bugs & fix.**
- Fausse piste coûteuse : avec `--draft-vocab 32768`, `bench` sur 4 096 tokens donnait 0 brouillon gardé sur 125 avec le nouveau GEMV (41/45 avant). Ce n'était pas un bug : le prompt de `bench` est une suite d'identifiants pseudo-aléatoires sur tout le vocabulaire, et sa suite en glouton bascule, au moindre changement d'arrondi, vers des tokens d'identifiant > 32 768 que le brouillon réduit ne peut pas proposer. Sur un vrai texte de ~4 000 tokens, ancien et nouveau binaire gardent 78/163 et 77/164 brouillons et écrivent le même résumé. Entre-temps, une comparaison à longueurs différentes (512 contre 4 096) avait fait accuser le partage des lignes W4 ; elles restent non partagées (pas de gain attendu, 2 048 lignes), commentaire corrigé. Leçon : mesurer l'acceptation MTP sur du texte naturel, à longueur égale.
- clang 22 et 23 compilent mal `__builtin_bit_cast(half2, v[j])` sur un élément de vecteur (lisent `v[0]`) : `vm_attn_prefill` passe par un petit helper `attn_half2(int32_t)`.
- Redémarrage brutal de `pve` à 05:44 pendant les mesures, carte au repos (16 W) : au démarrage suivant, « Previous system reset reason: an uncorrected error caused a data fabric sync flood event » et un Machine Check non corrigé du CPU (banque 5). Hypothèses non vérifiées : 4 barrettes de 8 Go en D.O.C.P 3200, ou le réglage « Power Supply Idle Control » des Ryzen ; voir `docs/MI50-SETUP.md`.
- Avec les nouveaux ordres de sommation, les réponses gloutonnes du vrai modèle divergent après une vingtaine de tokens (« » contre "") tout en restant justes ; le petit modèle reste identique à la référence CPU sur le prompt court.

## 2026-12-07 — L'API passe sur llmx

**Quoi.** Comparaison de llama.cpp, `llmx` et Vega Missile sur les mêmes textes et la même MI50 (RESEARCH §12.2), puis mise en service de `llmx` (main `84a262c6`, int8 + MTP 2 brouillons, 4 séquences × 32K) à la place de `missile serve`, même adresse et mêmes clés (`docs/MI50-SETUP.md` §7). Vérifié : réponse juste, streaming, cache de conversation (2e tour 1,4 s au lieu de 3,3 s, 2 304 tokens sur 2 375 repris).

**Pourquoi.** `llmx` est devant pour l'usage réel : génération 76-84 tok/s contre 59-64, MTP 108,6 contre 70,8, 4 requêtes 188 contre 128 tok/s, lecture du prompt ~3 fois plus rapide, et il réutilise le début des conversations (2 s contre 14 s au 2e tour d'Open WebUI).

**Cheminement.**
- Premier essai sur `llmx` d708f9b : refus de `ple_conv1d` en BF16 ; un patch d'une dizaine de lignes (BF16 → F32 au chargement) suffit, en `--load-mode mapped`. La version `84a262c6` lit le fichier sans patch et a servi pour la suite.
- Le tableau présenté au réveil ne gardait que les lignes favorables (génération sans MTP sur prompt court) et omettait le MTP, la VRAM, le cache de préfixe et le batching ; corrigé dans RESEARCH §12.1 avec un bilan explicite.
- Vega Missile reste un projet de recherche ; le sprint (cache de préfixe GPU, kernels du prefill, MoE et batching) se mesure désormais contre `llmx`, dans des fenêtres où le service est arrêté.

**Bugs & fix.**
- `flock /tmp/gpu.lock` en root échoue (`/tmp` protège les fichiers d'un autre utilisateur) : prendre le verrou avec `runuser -u armand`.
- `llmx serve` avertit si son fichier de clés est lisible par d'autres : propriétaire `armand`, mode 600.

## 2026-12-07 — llmx réglé, modèle OBLITERATED cuit en service

**Quoi.** Réglage de `llmx` sur une MI50 (lookup + MTP à 6 brouillons, `--ubatch 2048`, `--max-seqs 8`) et mise en service d'un Qwen4-35B-A3B OBLITERATED « cuit » aux types exacts de notre Q4_K_M par le nouvel outil `scripts/bake_gguf_patch.py`.

**Pourquoi.** Armand veut un modèle sans refus et le meilleur débit de `llmx` sur sa carte. `llmx` et llama.cpp n'ont pas `--patch` : il faut un GGUF complet. Le garder aux types de la base garde la taille (30,6 Gio, tient sur la carte) et la vitesse.

**Cheminement.**
- Réglage (17 configurations, sorties gloutonnes identiques) : `lookup` devant le MTP vaut +56 % sur l'édition de code (188 contre 119 tok/s) et rien sur le texte libre ; MTP seul plafonne à 2 brouillons ; `--ubatch 4096` manque de mémoire, `--passes 2` demande deux cartes.
- Fichier abliterated : écarté le Q4_K_M d'OBLITERATED (parties denses en Q4_K, moins précis) et un fichier avec leurs tenseurs Q8_0 tels quels (plus gros, `ffn_down_exps` plus lents). Retenu : 69 tenseurs déjà en Q8_0 dans la base copiés tels quels, 34 `ffn_down_exps` requantifiés en Q4_K par `ggml_quantize_chunk` de libggml (ctypes, sans imatrix, comme ggml-org). Contrôle sur les tenseurs d'origine : 7,31 % d'erreur contre 7,33 % pour ggml-org.
- Perplexité à précision égale (`llmx perplexity`, 5 textes) : neutre sur code et maths, +0,014 à +0,021 nat sur la prose. Le −0,021 sur le code de §9 venait donc du Q8_0, pas de l'ablation. Refus levés sur les 3 demandes testées.

**Bugs & fix.**
- Liens symboliques vers les parties inchangées abandonnés : un moteur qui résout le lien trouverait les autres parties de la base. Toutes les parties sont copiées.
- Place disque : `tune2fs -m 0` bloque sur le volume monté par le conteneur ; le patch (10,6 Go) a été déplacé sur le disque système, avec un lien à son ancienne place.
- Réponses vides au test de refus : la réflexion de Qwen4 mangeait les 400 tokens ; `chat_template_kwargs: {"enable_thinking": false}` la coupe.
