# AIDGE MountAIn — détection et identification d'animaux sauvages

Défi **MountAIn** du challenge AIDGE 2026 : repérer un animal sur une image de caméra, puis dire de quelle espèce
alpine il s'agit, entièrement sur la carte **Alif Ensemble E7 AppKit** (deux Cortex-M55, chacun avec son NPU
Ethos-U55), via la chaîne outil **Eclipse AIDGE**.

```
image caméra → REDIMENSIONNER → DÉTECTER (MegaDetector v6, YOLOv10-c, 512×512, M55-HP + U55-256)
             → DÉCOUPER → CLASSIFIER (MobileNetV2-0.5, 10 espèces + « fond », M55-HE + U55-128) → « Chamois »
```

## Résultats clés (v6.7, mesurés sur la carte)

| Mesure | Valeur |
|---|---|
| Scène vide, détecteur 512 | tour **109,65 ms** (9,06 img/s), détecteur 105 ms |
| Scène de 5 animaux (selftest) | tour **118,05 ms**, détecteur 108,5 ms, de bout en bout `e2e` 230,7 ms (max 262,3) |
| Variante rapide 416 | tour 78,65 ms, **12,53 img/s** (scène vide) |
| Rejeu des 48 images | 58/58 décisions identiques à la référence TOSA ; `hp_stalls` = `hp_dropped` = 0 |
| Détecteur 640 | mesuré (tour 260,6 ms), non adopté : le 512 reste le défaut |
| Firmwares de référence v6.7 | HP `750109f7…` (2 031 744 o), HE `316a2b34…` (838 992 o) |

## Cible, outils et exigences

- **Cible** : Alif Ensemble E7 AppKit (AE722F80F55D5), détecteur sur le M55-HP + U55-256, classifieur sur le M55-HE + U55-128.
- **Outils** : Python 3.11 ou 3.12 ; AIDGE 0.10.1 (`aidge_tosa` du fork du porteur) ; Vela 5.1.0 ; Arm GNU Toolchain 13.3.rel1 ;
  CMake et Ninja ; SETOOLS d'Alif 1.112.00 ; J-Link (embarquée sur l'AppKit). Détails : [docs/GUIDE_CARTE.md](docs/GUIDE_CARTE.md).

| Exigence | Valeur mesurée (v6.7 sauf mention) |
|---|---|
| REQ-002 entrée ≥ 320×320 | **512×512** |
| REQ-003 ≤ 1 000 ms par image | `e2e` 230,7 ms en moyenne, **262,3 ms au plus** (5 animaux) |
| REQ-006 ≥ 1 img/s | 9,06 img/s (512, scène vide) ; 12,53 img/s (416) |
| REQ-012 ≤ 5 détections par image | 5 animaux traités : 146 demandes, 146 réponses, 0 perte |
| REQ-016 top-1 ≥ 80 % | **81,53 %** en int8 sur 1 862 imagettes de test, 82,71 % avec miroir (PC) |
| REQ-017 rappel ≥ 70 % | 81,31 % en 512 int8 sur 1 006 images de pièges photo (PC) |
| REQ-024 / 025 | détecteur sur le HP, 105 ms ; classifieur sur le HE, 84,26 ms pour 5 imagettes |
| REQ-026 boîtes par mémoire partagée | aller-retour HP↔HE 3,7 µs en moyenne, 1 000 échanges, 0 erreur ; zone de 492 160 o en SRAM0 |
| REQ-035 reprise < 2 s | reset du HE seul : 0,43 à 0,64 s (10/10 reprises, firmware v6.3) |

**Limites connues** : REQ-034 (≤ 150 mW) **non mesurée**, faute d'instrument ; petits animaux de 24 à 48 px : 62,9 % retrouvés
en 512 (61/97, PC) ; marge d'arène du HE de 29 Kio seulement.

## Arborescence

| Dossier | Contenu |
|---|---|
| `src/mountain/` | paquet Python : chemins, chaîne de référence, décodeur YOLOv10, recadrage, vote, verrou de la carte |
| `cpp/` | firmwares et bibliothèques C++ : `pipeline_dual/` (boucles HP et HE), `dual_mailbox/`, `yolov10_decode/`, `crop/`, `vote/` |
| `scripts/` | `board/` (flash, mesure, démo), `npu/` (export TOSA/Vela), `detector/`, `classifier/`, `bench/`, `dev/` (vérification, livraison) |
| `configs/`, `data/samples/` | configuration et images d'exemple versionnées |
| `docs/` | architecture, guide de la carte, livraison |
| `tests/`, `tools/`, `docker/` | tests, outils, image d'export |
| `models/`, `exports/`, `artifacts/`, `external/` | non versionnés : modèles, exports générés, résultats de runs, dépôts tiers |

## Construire et vérifier les firmwares

```bash
source scripts/board/env.sh
bash scripts/dev/construire_livraison.sh                    # HP et HE 512 v6.7, selftest, variante rapide 416
bash scripts/dev/construire_livraison.sh --seulement-512    # seulement le HP et le HE 512 v6.7
python scripts/dev/verifier.py                              # vérification complète (--rapide : tests seuls)
```

Le script reconstruit à neuf les images puis compare leurs sha256 et tailles aux références, publiées en **Release** du dépôt
(dossier `livraison/`, hors git). Le flash passe uniquement par `scripts/board/carte.py`, qui prend le verrou de la carte ;
voir [docs/GUIDE_CARTE.md](docs/GUIDE_CARTE.md) et [docs/LIVRAISON.md](docs/LIVRAISON.md). Les opérations d'écriture risquées
(mise à jour du Secure Enclave, OTP, clés, cycle de vie, effacement) ne sont jamais lancées par les scripts.

## Installation

| | Entraînement et export | Console de la carte |
|---|---|---|
| **Linux x86_64**, **Windows amd64** | oui | oui |
| **macOS** | **non** (AIDGE n'y publie aucune roue) | oui |

```bash
make venv && source .venv/bin/activate    # venv avec un Python 3.11/3.12 (jamais 3.13)
make install                              # chaîne complète ; `make install-board` : carte seule, sans torch ni AIDGE
make help                                 # toutes les cibles
```

- Les scripts importent le paquet `mountain` : sans `make install`, ils échouent sur `ModuleNotFoundError`.
- Les paquets `aidge-*` sont épinglés à `>=0.10.1,<0.11` (l'API de 0.11 diffère). `aidge-quantization` est installé avec
  `--no-deps` volontairement : le backend CUDA n'est pas utilisé ici, `pip check` peut donc signaler une dépendance absente.
- Sur macOS, l'export passe par `docker/aidge/Dockerfile` (Linux, AIDGE 0.10.1, Vela) et `scripts/npu/aidge_docker.sh`.
- Pour l'export vers le NPU et le flash, suivre [docs/GUIDE_CARTE.md](docs/GUIDE_CARTE.md).

## Console de la carte

```bash
make board-list        # ports série visibles
make connect           # console applicative, journalisée dans artifacts/
make board-check       # SETOOLS voit-il un E7 ? ($SETOOLS défini et configuré)
```

Le port **PRG USB** expose une seule liaison que les cavaliers **J15** relient soit à l'UART du Secure Enclave (SEUART,
SETOOLS, 55 000 bauds, position par défaut), soit à la console applicative (**UART2, 115 200 bauds**). Les confondre ne lève
aucune erreur : on obtient du binaire illisible. `python scripts/board/connect.py --scan` cherche le débit qui décode. La lecture
préférée des résultats passe par la J-Link, qui lit à chaud `g_stats` et `g_chain` sans geste sur la carte
(voir [docs/GUIDE_CARTE.md](docs/GUIDE_CARTE.md)). Sur macOS, n'utiliser que `/dev/cu.*` ; `/dev/tty.*` bloque à l'ouverture.

## Chaîne hôte historique

Une chaîne de référence sur PC (`cpp/wildlife_pipeline/`, cibles `make build-cpp` et `make check`) reste dans le dépôt
pour comparer le décodeur et le recadrage C++ à leur référence Python (`make check-decoder`, `make check-crop`) ; le
chemin réel de production est le firmware bi-cœur `cpp/pipeline_dual/`. `make test` lance `pytest` (sans modèle ni
artefact) ; les contrôles `tests/check_*.py` demandent des artefacts construits (voir `tests/README.md`).

## Deux principes

- **Aucun chemin en dur** : tout fichier se désigne par une constante de `mountain.paths`.
- **Aucune constante magique** : seuils, résolutions et hyperparamètres viennent de `configs/`, lus par `mountain.config` ;
  le décodeur YOLOv10 existe en Python (oracle) et en C++ (cible) et tout changement se valide en comparant les deux.

## Dépannage

- **`Could not find a version that satisfies the requirement aidge-core`** : problème de plateforme (macOS), pas de version.
  S'en tenir à `make install-board` et exporter sur une machine Linux ou Windows.
- **`requires a different Python: 3.9.x`** : le `pip` appartient à un Python trop ancien ; `make venv && source .venv/bin/activate && make install`.
- **`externally-managed-environment`** : créer le venv comme ci-dessus ; en dernier recours `make PIP_FLAGS=--break-system-packages install`.
- **`No module named 'mountain'`** : lancer `make install` (ou `make install-board`) ; vérifier que `pip` et `python` pointent le même environnement.
- **Aucun port série, ou plusieurs candidats** : `make board-list`, puis `--port` explicite ; les exclusions sont dans `configs/board.yaml`.
- **`cmake` ne trouve pas `detector_dnn/` ou `classifier_dnn/`** (chaîne hôte) : sources générées, lancer `make quantize` puis `make build-cpp`.

## Licence

**GNU AGPL v3** (voir `LICENSE`).
