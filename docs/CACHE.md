# Cache de préfixe

Un agent (Hermes…) renvoie toute la conversation à chaque tour : prompt système et outils (souvent 10-20K tokens), messages, réponses, résultats d'outils. Sans cache, chaque tour refait le prefill de tout. Le cache garde l'état du modèle à certains points et reprend la requête suivante depuis le plus long état dont son prompt commence par les mêmes tokens.

## Ce qu'il faut garder (Qwen4)

| Mémoire | Nature | Revenir à une position plus courte |
|---|---|---|
| KV des couches d'attention (QSA) | une ligne par token | gratuit : on tronque |
| Blocs compressés de l'indexeur QSA | un par bloc de 4 tokens | gratuit pour les blocs complets ; le bloc en cours vient des clés brutes |
| État GDN (delta-rule) + anneau de convolution | taille fixe, écrasé à chaque token | **impossible** : il faut un instantané pris à cette position |
| Fenêtre n-gramme et historique de convolution du PLE | taille fixe | instantané |
| Looped-Qwen4 : mémoire des passes en plus (GDN + KV du cœur) | idem | idem |
| Tête MTP (KV d'une couche) | une ligne par token | gratuit ; sans elle, le brouillon est moins bon mais la sortie reste exacte |

Donc un cache utilisable = des **instantanés à des points choisis** (on ne peut reprendre que là), pas un arbre de KV où chaque token est un point de reprise comme pour un transformeur pur.

## Ce qui se répète vraiment (template Qwen4)

Vérifié sur le template (`crates/cli/src/chat/`, port octet par octet de `encoding_qwen4.py`) et le test `the_template_keeps_earlier_turns_as_a_prefix` :

1. **Le prompt du tour N est toujours un préfixe du prompt du tour N+1.** Le prompt finit par `<|im_start|>assistant\n<think>` (ou `<think></think>` sans réflexion), et l'historique rend le tour assistant en commençant exactement par ces tokens. Conditions : mêmes outils, même `reasoning_effort` (il est dans le **premier** tour système : le changer invalide tout dès les premiers tokens), même prompt système, historique renvoyé tel quel (un agent qui résume ou coupe l'historique diverge à l'endroit coupé).
2. **La réponse générée n'est réutilisable que si elle se re-rend à l'identique.** L'historique est canonique : réflexion et contenu sans espaces autour, rien entre `</think>` et le contenu ni entre le contenu et `<tool_call>`, appels re-rendus depuis les arguments parsés, `<|im_end|>\n` à la fin. Ça casse si :
   - le modèle écrit `<think>\n…\n</think>\n\n` : divergence dès le 1ᵉʳ token généré ;
   - le client ne renvoie pas `reasoning_content` (beaucoup de clients OpenAI le jettent) : l'historique a `<think></think>`, divergence dès le 1ᵉʳ token ;
   - une valeur non-texte d'un argument est réécrite (`{"a":1}` généré → `{"a": 1}` re-rendu à la Python) ;
   - du texte entre deux appels d'outils (le parseur le jette, comme la référence) ;
   - le BPE du texte re-tokenisé diffère des tokens générés (possible, pas observé ici).
3. Les résultats d'outils sont remis dans l'ordre des appels (par id) : stable d'un tour à l'autre.

Mesure sur le vrai Qwen4-35B-A3B (Q4_K_M, référence CPU, `missile serve --cpu`, effort `low`, température 0) : tour 1 = prompt système + 2 outils + question (287 tokens) ; le modèle répond par une réflexion serrée (`The user is asking for the number of files in /tmp.`), rien entre `</think>` et `<tool_call>`, un appel `terminal` (48 tokens). Tour 2 = tout ça renvoyé + résultat d'outil (348 tokens) : **334 tokens repris** (prompt + réponse sauf `<|im_end|>`), 14 seulement recalculés. Même réponse qu'à froid ; 163 s au lieu de 899 s (machine partagée avec deux autres processus 35B : temps indicatifs).

## Points d'instantané

- **Fin de chaque prompt** : toujours réutilisable par le tour suivant de la même conversation, par un « régénérer » ou une branche.
- **Fin de chaque génération** (tokens lus = prompt + réponse sans le token d'arrêt, qui n'est jamais lu) : réutilisable quand la réponse se re-rend à l'identique ; sinon le tour suivant repart de la fin du prompt précédent et ne refait que la réponse et le nouveau message.
- **Exception : boucle en Prompt-Split** (Loop4-HC) : le prompt est lu une fois par token, la réponse avec les passes en plus. Le tour suivant relit la réponse précédente comme du prompt (une fois), donc l'état de fin de génération ne vaut pas celui d'une lecture à froid : il n'est pas gardé (`CausalModel::reads_as_prompt`), on reprend à la fin du prompt précédent. Vérifié : sans cette règle, le tour 2 donne d'autres tokens qu'à froid.

## Recherche, éviction, isolation

- **Index** (`crates/model/src/prefix_cache.rs`) : clé = (portée, tokens). On hache chaque préfixe du prompt une fois, on sonde les longueurs qui existent dans le cache de la plus longue à la plus courte, et on confirme en comparant les tokens (une collision coûte du temps, jamais un faux résultat). On peut reprendre à la longueur exacte du prompt : l'instantané garde les logits du dernier token.
- **Éviction** : LRU dans un budget en octets ; une entrée plus grosse que le budget n'est pas gardée.
- **Isolation** : l'état ne dépend que des tokens, donc servir l'état d'un autre ne change pas la réponse. Mais le temps de réponse révèle si un préfixe était déjà en cache : un utilisateur pourrait deviner, token par token, le prompt d'un autre. Le cache est donc **séparé par clé d'API** (`GenerationRequest.cache_scope` = nom de la clé ; `anonymous` sans authentification, `LOCAL_CACHE_SCOPE` pour un usage local). Partager entre clés n'est sûr qu'entre clés de confiance.

## Tailles par instantané (Qwen4-35B-A3B)

40 couches : 30 GDN (32 têtes v × 128 × 128), 10 QSA (2 têtes KV × 256, indexeur 128, blocs de 4), PLE (anneau de 9 lignes × 4 flux × 2048).

| Partie | Référence CPU (f32) | GPU, par carte en TP 2 |
|---|---|---|
| États GDN | 60 Mio | 30 Mio |
| Anneaux de convolution GDN | 2,8 Mio | 1,4 Mio |
| PLE | 288 Kio | 288 Kio (répliqué) |
| KV | 40 Kio / token | 10 Kio / token (f16, 1 tête KV par carte) |
| Indexeur | 6,25 Kio / token (clés brutes + blocs) | 1,25 Kio / token de blocs + 20 Kio de bloc en cours |
| Logits du dernier token | 970 Kio | — (recalculés) |

Exemple, prompt de 15K tokens : ~63 Mio + 0,7 Gio sur CPU ; sur GPU ~32 Mio fixes + ~170 Mio de KV/indexeur par carte. Le KV est déjà dans le slot : sur GPU, un instantané de fin de prompt ne coûte en plus que les ~32 Mio d'état fixe. Looped-Qwen4 : chaque passe en plus ajoute 12 couches GDN (24 Mio en CPU) et le KV de 4 couches.

## Niveaux de stockage (phase 2, GPU)

1. **Slot gardé en VRAM** : à la fin d'une requête le slot n'est pas remis à zéro mais « garé » avec ses tokens. Reprise sans copie si le nouveau prompt prolonge exactement ces tokens.
2. **Instantané d'état fixe en VRAM** (GDN + convolution + PLE + bloc d'indexeur en cours, ~32 Mio/carte) pris à la fin du prefill dans un pool ; il reste valable tant que le slot qui porte le KV n'est pas réutilisé (KV et blocs se tronquent gratuitement jusqu'à sa longueur).
3. **Copie en RAM hôte** quand il faut le slot : KV `[0, n)` + état fixe. 15K tokens ≈ 0,4 Gio pour les 2 cartes, ~40 ms en PCIe 3.0 x16 contre plusieurs secondes de prefill (estimation : rien n'a tourné sur GPU).
4. Disque : optionnel, pas fait (utile seulement pour un prompt système énorme partagé après un redémarrage).

## Spéculation et batching

- Les instantanés de retour arrière (MTP, lookup) restent à part : ils ne vivent qu'un pas. Un instantané de cache se prend seulement sur des tokens validés (après le retour arrière).
- Le slot garé compte contre le nombre de slots du batching : un slot garé est le premier évincé (LRU) quand une requête arrive sans slot libre, après copie éventuelle vers l'hôte.

## Ce que le moteur batché doit exposer (phase 2)

- **Garer un slot** : à la fin d'une requête, ne pas appeler `reset_sequence` ; garder la liste des tokens lus (prompt + réponse sans le token d'arrêt) et les logits du dernier token (~1 Mio, pour reprendre un prompt identique).
- **Admettre en reprenant** : `admit` avec une longueur déjà lue `n` ; position = `n`, KV et blocs d'indexeur tronqués à `n` (gratuit), prefill du reste seulement.
- **Instantané d'état fixe** : copie D2D de l'état GDN, des anneaux de convolution, de l'anneau PLE et du bloc d'indexeur en cours (et des passes en plus pour Looped-Qwen4) dans un pool, prise après le dernier pas de prefill d'un prompt ; **restaurer** cet état dans le slot avant de reprendre à `n`.
- **Copier vers l'hôte / recharger** : KV `[0, n)` + blocs + état fixe des 2 cartes, pour libérer un slot sans perdre le préfixe.
- Côté ordonnanceur : un `PrefixCache` (le même index) dont la valeur dit où est l'état (slot garé, instantané en VRAM + slot porteur, RAM hôte), un budget par niveau, et la règle « un slot garé est évincé avant de refuser une requête ».

## Implémenté (référence CPU)

- `PrefixCache<V>` : index générique (tests unitaires).
- `SerialGenerator::with_prefix_cache(model, budget)` : instantané (clone de l'état + tokens + logits) en fin de prompt et en fin de génération, reprise sur le plus long préfixe ; tests d'exactitude sur les petits Qwen4, Qwen3.8 et Looped-Qwen4 (deux tours et une branche, échantillonnage aléatoire : mêmes tokens qu'à froid).
- `missile serve --prefix-cache-mib N` (défaut 1024, 0 = sans cache) ; `usage.prompt_tokens_details.cached_tokens` et `cached=` dans la ligne de log de chaque requête.
