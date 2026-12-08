# Mise en route sur la machine aux 2 MI50

Premier essai réel le 7 décembre 2026 sur **une** MI50 (la 2e viendra avec le réglage Above 4G). Les points marqués « source » viennent de retours d'autres utilisateurs de MI50 (voir `RESEARCH.md`).

## 1. Matériel et BIOS

- Carte mère actuelle : **ASUS ROG Strix B550-F**, Ryzen 9 5900X, 32 Go DDR4 non ECC (les RDIMM du X99 ne marchent pas sur AM4). Un seul slot x16 relié au CPU (PCIe 4.0) ; le 2e grand slot passe par le chipset en **PCIe 3.0 x4** (mesuré). Attention : le lien affiché par la MI50 elle-même (`current_link_speed` du GPU) est celui de son pont PCIe interne, toujours 16 GT/s x16 ; le vrai lien du slot se lit sur le port amont de la carte (`readlink -f /sys/bus/pci/devices/<gpu>` puis le 3e pont avant le GPU).
- Démarrage sans carte d'affichage : vérifié le 7 décembre avec une MI50 seule, une fois « Wait For F1 If Error » désactivé et CSM désactivé (démarrage UEFI). La GT 710 n'est plus nécessaire.
- Alimentation : **Corsair RM850x seule**, avec ses propres câbles. 2 MI50 (178 W chacune) + 5900X ≈ 560 W en continu ; un câble PCIe à deux prises 6+2 par carte suffit. Ne jamais brancher des câbles modulaires d'une autre alimentation (des câbles Radix sur la Corsair l'ont mise en protection : rien ne démarrait).
- BIOS : SVM, IOMMU, « Restore AC Power Loss » sur Power On. **Above 4G Decoding** (et Re-Size BAR sur Auto, CSM désactivé) est indispensable pour le tensor parallelism : sans lui, la fenêtre mémoire de la MI50 reste à 256 Mo (`lspci -vv` : `BAR 0: current size: 256MB`) et le P2P est impossible. Sur X99 en plus, MMIOH Base sous 16 TiB (source : JeanP00l, DByte308). `missile` refuse le tensor parallelism si `hipDeviceCanAccessPeer` répond non.
- Refroidissement : les MI50 sont passives, chacune a son ventilateur. Le service `vm-fan-control` de l'hôte pilote les canaux 3 et 4 du `nct6798` (4 = CHA_FAN3 ; 3 identifié par sa vitesse, 1 810 tr/min à 32 % comme l'autre) d'après la MI50 la plus chaude : 32 % (≈ 1 800 tr/min) jusqu'à 70 °C de jonction et 70 °C de HBM, 100 % à 95 °C de jonction et **78 °C de HBM**, 100 % si un capteur ne répond plus ou si un canal est vide. Ce ventilateur cale à 25 % et ne redémarre pas sous 30 %. Limites de la carte : 105 °C jonction, 94 °C HBM.
- Lissage des ventilateurs (7 décembre) :
  - **Pourquoi** : la jonction bondit de 30 °C en quelques secondes à chaque lecture de prompt, et oscille de ±3 °C en charge stable. La courbe suivait la valeur instantanée toutes les 2 s, d'où une consigne qui sautait entre 45 et 65 % et des ventilateurs entre 2 550 et 3 450 tr/min.
  - **Mécanismes** : la courbe suit maintenant une température lissée (montée sur ~8 s, descente sur ~90 s). Les écarts de consigne de moins de 3 % sont ignorés. La vitesse varie d'au plus ~1 %/s à la montée et ~0,4 %/s à la descente.
  - **Garde-fou** : au-delà de 85 °C de jonction ou 75 °C de HBM instantanés, la courbe s'applique aussitôt.
  - **Résultat mesuré** en charge continue : de 57 à 63 % par paliers toutes les 30–40 s, ventilateurs entre 3 130 et 3 400 tr/min sans à-coups. Simulé sur un cycle repos/charge/repos : 10 fois moins de va-et-vient, et un plus grand saut de 1,9 % en 2 s au lieu de 27 %.
  - **Ancienne version** : `/root/vm-fan-control.avant-lissage-*` sur `pve`.
- Gardien thermique : service `gpu-guard` de l'hôte (`/usr/local/sbin/gpu-guard`, activé au démarrage). Il note toutes les 10 s la température, la puissance et la vitesse des ventilateurs dans `/var/log/gpu-guard.log`, et arrête `missile`, `llama-*` et `llmx` à **95 °C de jonction ou 80 °C de HBM**. Ces seuils sont gardés bas pour que la carte dure (décision d'Armand du 7 décembre ; la plage normale de la DRAM s'arrête à 85 °C). Mesuré sur une heure de charge : jonction 83 °C au plus, HBM 64 °C au plus.
- Puissance : le BIOS de cette MI50 la limite à 178 W (`power1_cap_max`). Le service `mi50-power-cap` de l'hôte (`/usr/local/sbin/mi50-power-cap 150`, activé au démarrage) la plafonne à **150 W**, pour toutes les MI50. Mesuré le 7 décembre en alternant 178 et 150 W sous la même charge : −24 W en moyenne, jonction −3 à −4 °C (79 → 76 °C), ventilateurs −8 points, HBM inchangée (~60 °C). Aucune perte de vitesse mesurable à charge égale (génération 43,0 contre 42,8 tok/s ; lecture des prompts 709 contre 737–785 tok/s). Ce test a été perturbé par `alpha-pi`, et il n'y a pas eu de comparaison carte seule. Revenir en arrière : `systemctl disable --now mi50-power-cap`, puis écrire `178000000` dans `power1_cap`.
- Stabilité : le 7 décembre à 05:44, `pve` a redémarré tout seul pendant des mesures, carte au repos. Au démarrage suivant : « Previous system reset reason: an uncorrected error caused a data fabric sync flood event » et un Machine Check non corrigé du CPU (`journalctl -b 0 -k | grep -i mce`). Pistes, non vérifiées : la RAM (4 × 8 Go Crucial Ballistix en D.O.C.P 3200, les 4 emplacements occupés : essayer 2933 MT/s ou un test memtest86) et le réglage BIOS « Power Supply Idle Control » sur « Typical Current Idle » (redémarrages connus des Ryzen peu chargés). Surveiller `journalctl -k | grep -i mce` après chaque changement.
- Incident HBM du 8 décembre :
  - **Ce qui s'est passé** : à 02:31, sous charge normale (HBM 61–63 °C, jonction 78–80 °C, 117–146 W), la MI50 a signalé une erreur mémoire non corrigible (`ERREVENT_ATHUB_INTERRUPT`, « 1 uncorrectable hardware errors detected in umc block », plus 4 corrigées). La réinitialisation du GPU a échoué (« smu firmware loading failed »), puis la carte n'a plus répondu (`Timeout waiting for VM flush ACK!` en boucle, capteurs en `EBUSY`). Les ventilateurs sont passés à 100 % par sécurité jusqu'au redémarrage de `pve` à 09:49.
  - **Après le redémarrage** : carte saine, RAS actif (`feature mask 0xe7f7f`), compteurs `ras/umc_err_count` à 0, aucune page de HBM retirée.
  - **Cause inconnue** : événement aléatoire ou début d'usure de la HBM. La chaleur est écartée.
  - **Surveillance** : le dashboard `lab-telemetry` affiche les compteurs et alerte dès la première erreur corrigée, ainsi que si la carte ne répond plus. Si des erreurs corrigées s'accumulent, essayer de baisser la fréquence de la HBM et prévoir le remplacement.

## 2. Système

- **Proxmox** : le passthrough d'une Vega 20 vers une VM souffre du reset bug et rend le P2P incertain. On utilise un **conteneur LXC** non privilégié (`ia`, n° 130, Ubuntu 24.04) qui reçoit `/dev/kfd`, le `renderD` et le `card` de chaque MI50 (`pct set 130 --dev0 /dev/kfd,gid=993 --dev1 /dev/dri/renderD128,gid=993 --dev2 /dev/dri/card0,gid=44`). Ces noms changent quand on ajoute, enlève ou déplace une carte (`ls -l /dev/dri/by-path` sur l'hôte) : sans le bon nom, le conteneur ne démarre pas. Système sur le SSD, modèles dans `/models` (volume sur le NVMe).
- **DNS du conteneur** : par défaut il copie celui de l'hôte, qui est le DNS Tailscale (`100.100.100.100`), injoignable depuis le conteneur : `pct set 130 --nameserver "192.168.1.254 1.1.1.1"`.
- **ROCm 7.2.4** (`amdgpu-install --no-dkms`, puis seulement `rocm-hip-runtime rocminfo rocm-smi-lib rocm-llvm`) : la MI50 est reconnue sans `HSA_OVERRIDE_GFX_VERSION`. Le pilote noyau est celui de Proxmox.
- Vérifier : `rocminfo | grep gfx906` et `rocm-smi`.

## 3. Compilation

```bash
export MISSILE_HIP_CLANG=/opt/rocm/llvm/bin/clang   # kernels gfx906 (trouvé seul s'il est à cet endroit)
export CXX=/opt/rocm/llvm/bin/clang++               # émulateur CPU des tests de kernels
cargo build --release
scripts/kernel_report.sh                            # VGPR / occupation de chaque kernel
```

## 4. Validation, dans cet ordre

1. `cargo test -p missile-hip` : allocation, copies, graphes. **Passe sur la MI50.**
2. `cargo test -p missile-kernels --test smoke_gpu` : un vrai kernel contre l'hôte. **Passe.** À étendre aux autres kernels contre l'émulateur.
3. Un vrai modèle sur une carte, contre la référence CPU. **Fait** : le petit modèle de test donne les mêmes 24 tokens sur la MI50 et sur la référence CPU ; le vrai Qwen4 répond « La capitale de la France est Paris. » (chargé en 38 s, 23,8 Gio sur la carte avec 32K de contexte).
   ```bash
   M=/models/qwen4-35b-a3b
   ./target/release/missile generate $M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf -p "Capitale de la France ?" -n 16   # référence CPU
   ./target/release/missile run $M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpus 0 -p "Capitale de la France ?" -n 16
   ```
4. Deux cartes : `--gpus 0,1`.
5. MTP : `--mtp $M/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft 2`, puis `--draft-vocab 32768` (brouillon sur les 32K premiers ids, voir RESEARCH.md §5.1).
6. Qwen3.8-27B (dense, `qwen35`) : mêmes commandes avec `Qwen3.8-27B-Q4_K_M.gguf` et `--mtp mtp-Qwen3.8-27B-Q4_0.gguf` (dossier `/models/qwen3.8-27b`).

## 5. Mesures

```bash
./target/release/missile bench $M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --gpus 0 --prompt-tokens 512 -n 128
./target/release/missile bench $M/... --gpus 0 --mtp $M/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft 2
```

Mesuré sur une MI50 (7 décembre 2026, voir `RESEARCH.md` §12) : 53 à 55 tok/s en génération sans brouillon, 86 tok/s avec MTP k=2 (prompt synthétique, acceptation gonflée), 60 à 68 tok/s en lecture de prompt. La carte est occupée à 100 % aux fréquences maximales : ce sont les kernels qu'il faut accélérer (profil par kernel à faire avec `rocprofv3`).

## 6. Mémoire

- `--context` réserve le cache des 10 couches QSA et de l'indexeur (32K par défaut) : environ 0,4 Go par carte à 32K en TP 2.
- La table n-gram reste en RAM hôte (mmap du GGUF) : **10,7 Gio** en IQ4_NL (ggml-org Q4_K_M), 21,8 Go en Q8_0 (mxxm-t). Le moteur la fait charger en arrière-plan au démarrage (`madvise`) ; pour qu'elle reste en cache, le conteneur doit avoir de la marge au-delà (18 Go pour le Q4_K_M). Avec 12 Go, elle était relue depuis le NVMe à chaque prompt (~390 Mo/s, un cœur à 90 %) et la carte attendait l'hôte les deux tiers du temps.

## 7. Service en production : llmx (depuis le 7 décembre 2026)

Sur la même MI50 et le même GGUF, `llmx` (mxxm-t, main `84a262c6`, int8 + MTP) est plus rapide que Vega Missile et que llama.cpp pour l'usage réel (comparaison dans `RESEARCH.md` §12.1) et réutilise le début des conversations. Il sert donc l'API à la place de `missile serve`, à la même adresse `http://192.168.1.32:8080/v1`.

- Binaire : `~/baselines/llmx-main/build-rocm/llmx` dans le conteneur (compilé ROCm pour gfx906).
- Service systemd `llmx` (activé au démarrage), modèle OBLITERATED cuit (`RESEARCH.md` §9) : `llmx serve /models/qwen4-35b-a3b-obliterated/Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00001-of-00003.gguf --device rocm:0 --dtype int8 --drafter lookup,/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft-max 6 --ubatch 2048 --ctx-size 128k --max-seqs 8 --host 0.0.0.0 --port 8080 --api-key-file /etc/llmx/keys.txt`. Revenir au modèle d'origine : remplacer le chemin par `/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (copie de l'ancienne unité dans `/root/llmx.service.base-*`).
- Contexte : 131 072 tokens par requête, sur une réserve KV de 159 744 tokens partagée par les 8 places (281 792 avec 4 places, MTP seul et `--ubatch` par défaut). Une conversation peut donc monter à 128K pendant que les autres restent courtes ; au-delà de la réserve, `llmx` fait attendre les requêtes. Lire un prompt de 100K tokens prend ~1 min 40 la première fois, le cache de conversation évite de le relire ensuite.
- Réglage mesuré (une MI50, sorties gloutonnes identiques dans les 17 configurations essayées) : `lookup` devant le MTP avec 6 brouillons fait passer l'édition de code de 119 à 188 tok/s sans rien changer au texte libre (~97 à 107 tok/s) ; `--ubatch 2048` lit un prompt de 5 100 tokens en 4,9 s au lieu de 5,4 ; `--max-seqs 8` sert 8 requêtes à 244 tok/s au total sans file d'attente. `--ubatch 4096` échoue (le cache a pris toute la mémoire) et `--passes 2` demande plusieurs cartes.
- Clés : `/etc/llmx/keys.txt`, une clé par ligne (les mêmes que `/etc/vega-missile/keys.txt`, sans les noms), propriétaire `armand`, mode 600 (`llmx` avertit si d'autres utilisateurs peuvent le lire).
- Nom du modèle : `llmx` annonce le nom du fichier (`Qwen4-35B-A3B-OBLITERATED-Q4_K_M-00001-of-00003.gguf`) mais accepte n'importe quel `model` dans les requêtes (Hermes garde `qwen4-35b-a3b`). Dans Open WebUI, choisir ce modèle et lui remettre ses réglages (outils intégrés désactivés).
- Réflexion : coupée par requête avec `"chat_template_kwargs": {"enable_thinking": false}`.
- Chercheur d'alpha DeFi autonome **alpha-pi** (VM Hermes) : [Pi](https://pi.dev) fait tourner ce service en boucle, une tâche par session, sans arrêt, avec la clé `hermes`. Il sollicite donc la carte en permanence. Son cadre reste petit : prompt de Pi (~1 000 tokens) plus une courte mission, des outils de base, 4 outils de file et de mémoire, et 14 serveurs MCP en `codemode`, sans schéma dans le contexte. Premier essai : une tâche complète (31 j de funding Hyperliquid/OKX, 3 backtests, fiche, verdict NON) en 7 min. Le profil Hermes `defi-alpha` sert d'interface dans Telegram (« 🔬 Alpha DeFi »). Configuration dans `hermes-agent-config` (`alpha-pi/`, `profiles/defi-alpha/`) ; mémoire en `.md` dans `/home/hermes/workspace/defi-alpha/`. Arrêt : `systemctl --user stop alpha-pi` (utilisateur `hermes`).
- Vérifié à la mise en service : réponse juste, streaming, cache de conversation (2e tour : 2 304 des 2 375 tokens du prompt repris du cache, 1,4 s au lieu de 3,3 s).
- `llmx serve` prend toute la mémoire libre de la carte pour son cache : pour mesurer Vega Missile, arrêter `llmx` (`systemctl stop llmx`), puis le relancer. Revenir à Vega Missile : `systemctl disable --now llmx && systemctl enable --now vega-missile`.
- Fichiers : le modèle cuit occupe `/models/qwen4-35b-a3b-obliterated/` (30,6 Gio, mêmes 3 parties que la base, toutes copiées). Faute de place sur `/models`, le patch Q8_0 (10,6 Go) est sur le disque système, `~armand/obliterated/patch-obliterated-q8.gguf`, avec un lien à son ancienne place (`/models/obliterated/`) pour `missile --patch`. `tune2fs -m 0` sur le volume `/models` reste bloqué tant que le conteneur le monte.
