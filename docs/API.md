# API compatible OpenAI (`missile serve`)

`missile serve` expose un modèle avec l'API OpenAI (`/v1/chat/completions`, `/v1/models`) : tout client OpenAI (SDK Python, Hermes, Open WebUI…) peut s'y brancher en changeant juste l'URL de base et la clé.

## Lancer le serveur

```bash
# Les 2 MI50, 8 conversations en parallèle de 32K tokens chacune, MTP
missile serve MODEL.gguf --gpus 0,1 --parallel 8 --context 32768 --mtp MTP.gguf --api-keys keys.txt

# Référence CPU (lente : ~1 token/s sur Qwen4-35B-A3B, une requête à la fois)
missile serve MODEL.gguf --cpu --api-keys keys.txt

# En local seulement, sans clé (refusé si --host n'est pas une adresse de bouclage)
missile serve MODEL.gguf --cpu --no-auth
```

Pour un modèle découpé, donner le premier fichier (`…-00001-of-00003.gguf`). Les options du modèle et du GPU sont celles de `missile run` : `--gpus`, `--mtp`, `--draft`, `--lookup`, `--draft-vocab`, `--loop DIR`, `--patch`, `--context` (tokens par conversation) et `--parallel` (conversations servies en même temps, batching continu ; les suivantes attendent leur tour). `--cpu` n'accepte que `--patch` et `--loop`.

| Option | Défaut | Rôle |
|---|---|---|
| `--host` | `127.0.0.1` | adresse d'écoute |
| `--port` | `8080` | port |
| `--model-name` | nom du fichier GGUF | id renvoyé par `/v1/models` et dans les réponses |
| `--api-keys FILE` | — | fichier de clés (obligatoire sauf `--no-auth`) |
| `--no-auth` | non | pas de clé ; seulement sur `127.0.0.1` / `::1` |
| `--max-concurrent-per-key` | `4` | requêtes simultanées par clé ; au-delà : `429` |
| `--max-tokens` | `8192` | `max_tokens` par défaut **et** plafond (une valeur plus grande est ramenée au plafond) |
| `--prefix-cache-mib` | `1024` | avec `--cpu` seulement pour l'instant : mémoire du cache de préfixe (états gardés en fin de prompt et de réponse, séparés par clé) ; `0` le coupe. Sur GPU, `cached_tokens` vaut 0 tant que le cache n'y est pas branché. Voir [`CACHE.md`](CACHE.md) |

## Créer les clés

Une ligne `nom clé` par personne ; `#` pour les commentaires. Une clé fait au moins 16 caractères ; noms et clés sont uniques.

```bash
echo "hermes sk-$(openssl rand -hex 24)" >> keys.txt
echo "mac    sk-$(openssl rand -hex 24)" >> keys.txt
echo "alice  sk-$(openssl rand -hex 24)" >> keys.txt
chmod 600 keys.txt
```

Le client envoie `Authorization: Bearer sk-…`. La comparaison se fait en temps constant. Le serveur écrit une ligne par requête sur stderr (nom de la clé, tokens du prompt dont ceux repris du cache, tokens de la réponse, durée, raison de fin) — jamais le contenu des messages.

## L'exposer avec un tunnel Cloudflare

Le serveur reste sur `127.0.0.1` ; `cloudflared` ouvre la connexion sortante, aucun port à ouvrir sur la box.

```bash
missile serve MODEL.gguf --gpus 0,1 --parallel 8 --mtp MTP.gguf --api-keys keys.txt --port 8080
cloudflared tunnel --url http://127.0.0.1:8080              # tunnel rapide, URL *.trycloudflare.com
# ou un tunnel nommé sur ton domaine :
cloudflared tunnel create missile
cloudflared tunnel route dns missile llm.example.com
cloudflared tunnel run --url http://127.0.0.1:8080 missile
```

⚠️ Avec un tunnel, **toujours** `--api-keys` : le tunnel arrive sur `127.0.0.1`, donc `--no-auth` rendrait le modèle public.

Cloudflare coupe une requête sans aucun octet pendant 100 s. En streaming, le serveur envoie un commentaire SSE toutes les 15 s, donc pas de souci ; sans streaming, une réponse longue (prefill CPU, longue réflexion) peut être coupée : utiliser `"stream": true`.

## Requêtes

### Simple

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Capitale de la France ?"}],
       "max_tokens": 64, "reasoning_effort": "off"}'
```

### Streaming

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Explique le KV cache."}],
       "stream": true, "stream_options": {"include_usage": true}}'
```

Chaque événement est `data: {chunk}` ; la réflexion arrive dans `delta.reasoning_content`, la réponse dans `delta.content`, puis un chunk avec `finish_reason`, le chunk `usage` (si demandé) et `data: [DONE]`.

### Outils (tool calling)

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Quel temps à Paris ?"}],
       "tools": [{"type": "function", "function": {"name": "get_weather",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}'
```

Réponse : `finish_reason: "tool_calls"` et `message.tool_calls = [{"id": "call_…", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]`. Renvoyer ensuite ce message assistant tel quel, puis `{"role": "tool", "tool_call_id": "call_…", "content": "21 °C"}`.

### Client Python OpenAI

```python
from openai import OpenAI

client = OpenAI(base_url="https://llm.example.com/v1", api_key="sk-…")
stream = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Bonjour !"}],
    reasoning_effort="low",
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="", flush=True)
```

## Paramètres pris en charge

- `messages` : rôles `system`, `developer` (traité comme `system`), `user`, `assistant` (avec `reasoning_content`/`reasoning` et `tool_calls`), `tool` ; `content` en texte ou liste de parties `text` (pas d'images).
- `tools`, `tool_choice` : `auto` (défaut) ou `none` (outils ignorés).
- `reasoning_effort` : `off`, `low`, `high` (défaut), `xhigh` ; valeurs OpenAI acceptées : `none`/`minimal` → off, `medium` → high.
- `max_tokens` ou `max_completion_tokens`, `temperature` (0 = glouton), `top_p`, `top_k`, `min_p`, `seed`, `stop` (jusqu'à 4 chaînes ; la réponse est coupée avant la chaîne), `stream`, `stream_options.include_usage`.
- Sans `temperature`, l'échantillonnage recommandé par Qwen : 1.0 / top_p 0.95 / top_k 20 avec réflexion, 0.7 / 0.8 / 20 sans.
- Non pris en charge : `n > 1`, `tool_choice: "required"` ou une fonction imposée, `logprobs`, images, `/v1/completions`. Le champ `model` est accepté mais ignoré (un seul modèle par serveur).

La réponse donne `usage.prompt_tokens_details.cached_tokens` : les tokens du prompt repris du cache de préfixe (pas recalculés).

## Erreurs et limites

Erreurs au format OpenAI `{"error": {"message", "type", "param", "code"}}` : `400` requête invalide, `401` clé absente ou fausse, `429` trop de requêtes simultanées pour la clé, `500` échec de génération.

- Un client qui se déconnecte annule sa génération tout de suite, même s'il attend encore une place ou si son prompt est en cours de lecture.
- Backend CPU : les requêtes passent l'une après l'autre (les autres attendent) ; il sert à vérifier, pas à la production.
- Le prompt suit exactement le template Qwen4 officiel (`encoding_qwen4.py`, vérifié octet par octet par `scripts/make_chat_fixtures.py`). Le texte des messages est tokenisé sans tokens de contrôle : un message ne peut pas injecter `<|im_end|>` ou `<tool_call>`.
