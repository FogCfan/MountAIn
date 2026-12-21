# Guide : de l'ONNX à la carte, avec les outils du porteur

> **État au 2026-11-19.** Chaîne déroulée de bout en bout le 2026-11-18, sur la carte du groupe, avec le
> MobileNetV2 de l'exemple du SDK : export par Aidge dans Docker sur une machine Linux, compilation et flash
> depuis un Mac. L'image de la caméra s'affiche sur l'écran et le modèle tourne sur le NPU du cœur HP. Ce qui n'a
> pas été refait ici est signalé à chaque étape.

Ce guide suit le chemin nominal du défi :

1. un ONNX flottant est quantifié en int8 par Aidge, puis compilé pour l'Ethos-U55 par Vela ;
2. le résultat est intégré au firmware du SDK du porteur (`alif_aidge_sdk`) ;
3. sur la carte, ce firmware filme, infère et affiche le résultat sur l'écran.

Organisation du dépôt : [ARCHITECTURE.md](ARCHITECTURE.md). Livraison des firmwares : [LIVRAISON.md](LIVRAISON.md).

La carte du groupe est chez LeslieY0919. Sans carte, tout se fait jusqu'au §4 compris : lui envoyer ensuite le
`.mram.bin` pour le flash.

## Vue d'ensemble

```
ONNX fp32, entrée NCHW dans [0, 1]
  │ §2 exporter : PTQ int8 d'Aidge → fork aidge_tosa → Vela      Linux x86_64 ou Windows ; Docker depuis un Mac
  ▼
<export>/model_io.json, <export>/output/model_vela.tflite
  │ §3 générer les sources : gen_model.py                         toute machine, Python seul
  ▼
<export>/generated/model_data.cc, model_io.hpp
  │ §4 compiler : CMake + Arm GNU Toolchain 13.3                  toute machine
  ▼
build/<dossier>/mobilenetv2.mram.bin
  │ §5 flasher : tools/flash_mram.sh (SETOOLS)                    la machine reliée à la carte
  ▼
carte : caméra → NPU → écran
```

## 1. Installer

### Dépôts du porteur

```sh
O=https://gitlab.eclipse.org/olivierpds
git clone $O/alif_aidge_sdk.git external/organisateur/alif_aidge_sdk
git clone $O/aidge-tosa-fork.git external/organisateur/aidge-tosa-fork
git clone -b feat/ethos-be-lowering $O/aidge_export_ethos.git external/organisateur/aidge_export_ethos-fork
```

`external/` n'est pas versionné. Commits utilisés :

| Dépôt | Commit |
|---|---|
| SDK | `eb35a81` |
| `aidge-tosa-fork` | `8223ea3` |
| branche `feat/ethos-be-lowering` | `4cfbc5d` |

### Python pour l'export (Linux x86_64 ou Windows)

Aidge n'a de wheels que pour ces deux plateformes, avec Python 3.11 ou 3.12. Partir du venv du dépôt (voir le
[README](../README.md#démarrage)), puis ajouter les outils du porteur :

```sh
make venv && source .venv/bin/activate && make install       # Aidge 0.10.1, onnx, onnxruntime
pip install ./external/organisateur/aidge-tosa-fork ./external/organisateur/aidge_export_ethos-fork
pip install -e external/organisateur/alif_aidge_sdk
python -c "import aidge_tosa, aidge_export_arm_ethos, ethosu.vela, alif_aidge_sdk; print('ok')"
```

- **Différence avec le README du SDK** : il installe `aidge_export_ethos` depuis le dépôt
  officiel. Or il faut la branche `feat/ethos-be-lowering` du fork du porteur. Sans elle, Vela refuse tout modèle
  qui garde un Softmax ou une Sigmoid en flottant, dont le détecteur.
- `pip` peut signaler un conflit sur `ml-dtypes`. D'après le README du SDK, il est sans conséquence.
- **Pas refait ici tel quel** : nous avons utilisé ces dépôts par le `PYTHONPATH`, dans l'image Docker décrite
  ci-dessous.

### Depuis un Mac

Aidge n'a pas de wheel macOS. L'export tourne alors dans l'image `docker/aidge/` (Aidge 0.10.1, Vela 5.1.0), sur
une machine Linux x86_64 jointe en SSH, par `scripts/npu/aidge_docker.sh` (hôte choisi avec `DEV2_HOST`). Cette
image a l'`aidge_tosa` officiel et pas d'onnxruntime :

- y envoyer les dépôts du porteur et les placer en tête du `PYTHONPATH` (exemple au §2) ;
- `scripts/npu/sdk_export_report.py` et `scripts/npu/sdk_mobilenetv2_animaux.py` calculent alors les sorties
  flottantes de référence avec Aidge.

Les §3 à §5 se font directement sous macOS.

### Firmware

- **Arm GNU Toolchain 13.3.rel1** (`arm-none-eabi`), pas plus récente : le kit d'Alif, dont le SDK reprend les
  briques, n'est testé qu'avec les versions 12.3 et 13.3.
- **CMake 3.21 ou plus**. Avec CMake 4, définir `CMAKE_POLICY_VERSION_MINIMUM=3.5` pour les anciens sous-modules
  (`scripts/board/env.sh` le fait).
- **Dépendances du SDK.**
  - En principe, `git -C external/organisateur/alif_aidge_sdk submodule update --init`, soit environ 500 Mo. Pas
    refait ici.
  - Sinon, désigner des copies existantes par des variables CMake. Elles doivent être aux commits que donne
    `git submodule status` dans le SDK.
  - Ces variables sont : `CMSIS_SRC_PATH`, `CORTEX_DFP_SRC_PATH`, `ALIF_CMSIS_PATH`, `ETHOS_U_NPU_DRIVER_SRC_PATH`,
    `TENSORFLOW_SRC_PATH`, `CMSIS_NN_SRC_PATH`, `AIPL_DIR`, `FLATBUFFERS_SRC_PATH`, `GEMMLOWP_SRC_PATH` et
    `RUY_SRC_PATH`.
  - Sur le Mac, faute de place, elles pointaient vers les dépendances du kit d'Alif (`make board-firmware`), et
    vers une extraction de `cmsis-alif` au commit du SDK (`git archive`).
- **SETOOLS** (propriétaire, sur alifsemi.com : `app-release-exec-linux` ou `app-release-exec-macos`).
  - Le configurer une fois, depuis la carte : `(cd $SETOOLS && ./tools-config -a -b 55000 -c <port>)`.
  - `cat $SETOOLS/utils/global-cfg.db` doit alors annoncer un E7 (AE722F80F55D5).
- **Port de la carte.**
  - Sous Linux : `/dev/ttyACM*`, ou `/dev/alif-se` avec les règles udev du SDK.
  - Sous macOS : un seul port, `/dev/cu.usbmodem*`. C'est l'UART du Secure Enclave quand les cavaliers J15 sont
    sur SEUART (position par défaut).
- **`source scripts/board/env.sh`** met la toolchain dans le `PATH` et définit `SETOOLS`, `ALIF_SETOOLS_ROOT` et
  `ALIF_SEUART_PORT`.
  - Ses chemins par défaut sont ceux d'une installation sous macOS dans `~/opt`.
  - Pour une autre installation, les redéfinir dans `scripts/board/env.local.sh`, non versionné.

## 2. Exporter le modèle

Conditions à respecter, quel que soit le modèle :

- **Entrée de l'ONNX** : fp32, NCHW, dans [0, 1]. Replier la normalisation (moyenne, écart type) dans le modèle.
  Sur la carte, le firmware donne au NPU `code = round(pixel / 255 × 127)`.
- **100 % des opérateurs sur le NPU** après Vela (`CPU operators = 0` dans son résumé). Le firmware n'enregistre
  que l'opérateur Ethos-U dans TFLM.
- **Cible** `hp` (Ethos-U55-256) ou `he` (Ethos-U55-128) : la même que le cœur compilé au §4. CMake le vérifie.
- **Calibration** sur des images représentatives : la précision int8 en dépend.

En sortie, on obtient `model_io.json` et `output/model_vela.tflite`. S'y ajoutent `model.tosa` et le résumé de Vela
(`output/*_summary_*.csv`). Avec `--verify`, le graphe TOSA est comparé au graphe Aidge.

### L'exemple du SDK

MobileNetV2, 1000 classes ImageNet, entrée 224. Dans `external/organisateur/alif_aidge_sdk/examples/mobilenetv2` :

```sh
python -m model.fetch_model      # models/mobilenetv2-7.onnx
python -m model.prepare_onnx     # models/mobilenetv2_224.onnx : normalisation repliée, entrée dans [0, 1]
python -m model.export --target hp --verify --calib-dir <images> --calib-dir <autres images>   # -> export_hp/
```

- `model.export` a besoin d'onnxruntime, absent de l'image Docker.
- `model.prepare_onnx` n'importe pas Aidge (seulement onnx, numpy et onnxruntime) : il devrait donc tourner sur
  un Mac (pas essayé).
- Le README de l'exemple indique où trouver des images de calibration.

### La variante « animaux », qui tourne sur la carte

Le même réseau, réduit aux 398 classes animales d'ImageNet (indices 0 à 397), sans réentraînement :
`scripts/npu/sdk_mobilenetv2_animaux.py`.

- Le modèle n'a pas de classe « pas d'animal » : il nomme toujours un animal, même devant une table. Dans la chaîne
  du défi, c'est le détecteur qui décide s'il y a un animal.
- Il prend en entrée l'ONNX préparé de l'exemple.

Depuis un Mac :

```sh
S=external/organisateur/alif_aidge_sdk
scripts/npu/aidge_docker.sh push $S external/organisateur/aidge-tosa-fork \
    external/organisateur/aidge_export_ethos-fork data/samples/ datasets/coco8/
scripts/npu/aidge_docker.sh run sh -c 'F=/work/external/organisateur
  export PYTHONPATH=$F/aidge_export_ethos-fork:$F/aidge-tosa-fork:$F/alif_aidge_sdk:$F/alif_aidge_sdk/examples/mobilenetv2:$PYTHONPATH
  python scripts/npu/sdk_mobilenetv2_animaux.py --calib data/samples datasets/coco8/images --verify \
      --onnx external/organisateur/alif_aidge_sdk/examples/mobilenetv2/models/mobilenetv2_224.onnx'
E=exports/npu/sdk_mobilenetv2_animaux_hp
scripts/npu/aidge_docker.sh fetch $E/model_io.json $E/output/model_vela.tflite
```

Le modèle de la carte a été calibré sur 19 images : `data/samples/`, `datasets/coco8/images/` et les exemples du
kit d'Alif. Résultat de l'export :

- 66 opérateurs sur le NPU, aucun sur le CPU ;
- contrôle TOSA réussi ;
- estimation de Vela : 12,1 ms, 1,44 Mio de SRAM, 2,39 Mio de MRAM.

Le 2026-11-19, le script, relancé sur les mêmes images, a redonné le même `model_vela.tflite` octet pour octet.
Il affiche le top-3 flottant et int8 de chaque image. Quelques références int8, sur le carré central de l'image
d'origine :

| Image | Top-1 int8 | Remarque |
|---|---|---|
| `datasets/coco8/images/train/000000000034.jpg` (zèbre) | zebra 100 % | |
| `data/samples/test_wildlife_1mp.jpg` (renard) | red fox 98 % | |
| `data/samples/ecureuil-roux.jpg` | fox squirrel 16 % | classe la plus proche, faible confiance |
| `datasets/coco8/images/train/000000000025.jpg` (girafes) | impala 36 % | pas de classe girafe dans ImageNet |
| `datasets/coco8/images/val/000000000061.jpg` (éléphants) | American black bear 16 % | animaux trop petits dans l'image : c'est le rôle du détecteur |

**Évaluation sur des images libres.** `scripts/board/fetch_test_images.py` télécharge depuis iNaturalist 4 photos
sous licence libre (CC0, CC BY, CC BY-SA) pour 23 espèces, surtout alpines, avec l'auteur et la licence de chacune
dans `sources.csv`. L'option `--eval` du script d'export les évalue sans les ajouter à la calibration : le modèle
exporté reste celui de la carte.

```sh
python3 scripts/board/fetch_test_images.py --out data/datasets/test_animaux
# puis, dans la commande d'export ci-dessus : --eval data/datasets/test_animaux/crops_224
```

Résultat sur PC (graphe Aidge), 92 images, dans `top3_eval.csv` :

- le top-1 flottant et le top-1 int8 désignent la même classe sur 72 images sur 92 ;
- sur les 76 images dont l'espèce a une classe ImageNet, le top-1 est juste 53 fois en flottant (70 %) et 46 fois
  en int8 (61 %).

La quantification coûte donc 9 points de top-1 sur ces images, avec une calibration de 19 images sans rapport
avec la faune alpine. C'est un ordre de grandeur, pas une mesure de notre classifieur : chamois, cerf, chevreuil
et aigle royal n'ont pas de classe dans ImageNet.

### Nos modèles

Deux outils possibles :

- `scripts/npu/sdk_export_report.py` : prend des dossiers d'images de calibration et résume le résultat dans
  `result.json` ;
- `alif-aidge-export`, l'outil du SDK : prend une calibration en tableaux `.npy`, et `--params` pour les
  constantes du modèle.

Pour le détecteur, passer d'abord `scripts/npu/onnx_slices_to_split.py` sur l'ONNX. Sans cela, l'export s'arrête sur un graphe dont les dimensions ne se propagent pas.

**Notre classifieur** (MobileNetV2-0.5, 5 espèces) suit trois étapes. Les deux premières demandent une machine avec
GPU et l'extra `train` de `pyproject.toml` ; la troisième se fait dans l'image Aidge.

```sh
make dataset-inat                # imagettes iNaturalist sous licence libre -> data/datasets/inat/faune/
python scripts/classifier/train_mobilenetv2.py --size 128 --seed 2
                                 # -> models/classifier_mobilenetv2/equipe5_mobilenetv2_050_128_g2/
python scripts/npu/sdk_export_classifier.py --run equipe5_mobilenetv2_050_128_g2 --target hp --verify
                                 # -> exports/npu/sdk_equipe5_mobilenetv2_050_128_g2_hp/
```

`sdk_export_classifier.py` transmet au firmware le nom des classes et `top_k`, et écrit dans `result.json` le top-1
du graphe flottant et du graphe int8 sur le jeu de test.

Trois contraintes rencontrées, à respecter pour tout nouveau modèle :

- **pas de ReLU6** : la quantification d'Aidge refuse l'opérateur `Clip`. Le modèle est entraîné avec des ReLU ;
- **sortie en 4-D**, `[1, N, 1, 1]` : la tête est une convolution 1×1 après la moyenne globale ;
- **`OMP_NUM_THREADS=4`** dans l'image : sans cette limite, deux exports lancés en même temps se bloquent l'un
  l'autre pendant la quantification.

**Le détecteur officiel** se prépare par `make detector-onnx-npu` (poids téléchargés et contrôlés, sorties brutes,
Slice remplacés par des Split). `scripts/npu/sdk_eval_detector.py` l'exporte et mesure le rappel du graphe int8.
L'export à flasher se fait avec un plancher de 8 sur les logits de classe et trois options :

- `--cls-range 16` resserre l'échelle int8 des sorties de classe : sans cela, le rappel int8 perd 5 points;
- `--rescale-maxpool` contourne un défaut de Vela 5.1.0, qui n'exécute pas sur le NPU le changement d'échelle
  placé derrière le dernier max-pool du SPPF : sans cela, la carte perd 4 points de rappel sur ce que calcule le
  modèle de référence TOSA ;
- `--silu-table` exporte chaque SiLU en une seule table : 31 ms au lieu de 43 sur la carte.

Les deux dernières ne changent aucun code du modèle de référence TOSA (`scripts/npu/check_reecritures_tosa.py`).

```sh
python scripts/detector/export_onnx_npu.py --size 320 --cls-floor 8          # machine avec torch
python scripts/npu/sdk_eval_detector.py --onnx models/detector/MDV6-yolov10-c_brut_320_plancher8.onnx \
    --size 320 --dataset data/datasets/inat/faune --eval 300 --cls-range 16 --silu-table --rescale-maxpool \
    --verify --dump-cases 12 \
    --out exports/npu/sdk_MDV6-yolov10-c_brut_320_plancher8_plage16_silu_rm_hp_eval  # image docker/aidge/
```

## 3. Générer les sources C++

```sh
E=exports/npu/sdk_mobilenetv2_animaux_hp      # dossier d'export
python3 external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py --export-dir $E --out $E/generated
```

C'est ce que fait la commande `alif-aidge-gen-model` quand le SDK est installé. `gen_model.py` n'utilise que la
bibliothèque standard : il tourne donc sur un Mac sans Aidge.

Contrôler dans `$E/generated/model_io.hpp` :

- `kTargetSubsystem`, ici `"HP"` ;
- pour un classifieur, `params::kClassesCount`, ici 398.

## 4. Compiler le firmware

```sh
source scripts/board/env.sh
cmake -S external/organisateur/alif_aidge_sdk -B build/sdk_mobilenetv2_animaux_hp \
    -DALIF_EXAMPLE=mobilenetv2 -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
    -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/$E/generated
cmake --build build/sdk_mobilenetv2_animaux_hp -j8    # -> build/sdk_mobilenetv2_animaux_hp/mobilenetv2.mram.bin
```

- **`-DALIF_CAMERA_MODULE=MT9M114` est indispensable.** Le SDK suppose une ARX3A0 sur l'AppKit, alors que notre
  carte porte une MT9M114. Vérifié le 2026-11-18 : avec cette option, l'image s'affiche.
- `ALIF_SUBSYSTEM` doit correspondre à la cible de l'export, ce que CMake vérifie à la configuration.
- Sans les sous-modules du SDK, ajouter les variables de dépendances du §1.
- Durée et taille, constatées sur un Mac Apple Silicon :
  - 82 s de compilation ;
  - binaire de 2,7 Mo pour 398 classes, 3,3 Mo pour 1000.
- L'éditeur de liens avertit `LOAD segment with RWX permissions` : sans conséquence constatée.
- Autres options :
  - `ACTIVATION_BUF_SZ` : l'arène, 2 Mio par défaut, dans SRAM1 ;
  - `LCD_ROTATE_180` et `LCD_MIRROR` : actifs par défaut ;
  - `CAMERA_FLIP_VERTICAL`.

**Avec les mesures lisibles par la J-Link.** `cpp/classifier_runner/` compile le même `main.cpp`, non modifié, et
garde le domaine de débogage sous tension (voir §6) :

```sh
cmake -S cpp/classifier_runner -B build/classifier_runner_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
    -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/$E/generated
cmake --build build/classifier_runner_hp -j8          # -> build/classifier_runner_hp/classifier_runner.mram.bin
```

Avec le classifieur à 5 espèces, le binaire pèse 0,85 Mo.

**Le détecteur.** `cpp/detector_runner/` enchaîne la caméra, le MegaDetector officiel sur le NPU, le décodeur
YOLOv10 de `cpp/yolov10_decode/` sur le M55 et l'affichage des boîtes. Le modèle vient de
`scripts/npu/sdk_eval_detector.py`, qui écrit dans `model_io.json` les constantes du décodeur (classes, pas des
trois échelles, seuils, plancher des logits de classe) :

```sh
E=exports/npu/sdk_MDV6-yolov10-c_brut_320_plancher8_plage16_hp_eval
python3 external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py --export-dir $E --out $E/generated
cmake -S cpp/detector_runner -B build/detector_runner_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
    -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/$E/generated
cmake --build build/detector_runner_hp -j8            # -> build/detector_runner_hp/detector_runner.mram.bin
```

- Le binaire pèse 1,95 Mo, dont 1,78 Mo de modèle ; le décodeur prend 1 312 octets de code.
- `DETECTION_MAX_DET` (5 par défaut, REQ-012) borne le nombre de détections ; `LCD_IMAGE_SCALE` vaut 1, l'image
  de 320 px tenant telle quelle sur l'écran.
- Avant de toucher au décodeur : `make check-decoder` le compile pour l'hôte et le compare à la référence Python
  `mountain.yolov10_decode`, sur des sorties int8 synthétiques et, s'il y a un `cases.npz` dans l'export
  (`sdk_eval_detector.py --dump-cases 12`), sur celles du vrai modèle.

**La chaîne complète.** `cpp/pipeline_runner/` ajoute au détecteur le recadrage de `cpp/crop/` et le classifieur :
chaque détection « animal » est recadrée, classée, et son espèce s'affiche au-dessus de sa boîte. Les deux
modèles tournent sur le même cœur, l'un après l'autre ; les deux exports doivent viser ce cœur (`--target hp`).
Le classifieur doit venir de `scripts/npu/sdk_export_classifier.py`, qui écrit la marge de recadrage
(`crop_margin`) dans `model_io.json`.

Configuration retenue le 2026-12-09 (détecteur en 416 px, classifieur à 10 espèces, miroir et vote ) :

```sh
D=exports/npu/sdk_MDV6-yolov10-c_brut_416_plancher8_plage16_silu_rm_hp_eval   # --silu-table --rescale-maxpool
C=exports/npu/sdk_alpes10_mobilenetv2_050_128_ema_mix_kd_g0_kl_hp             # --clipping KL
for E in $D $C; do
  python3 external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py --export-dir $E --out $E/generated
done
cmake -S cpp/pipeline_runner -B build/pipeline_runner_416_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
    -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/$D/generated -DCLASSIFIER_MODEL_DIR=$PWD/$C/generated \
    -DPIPELINE_FLIP=ON -DPIPELINE_VOTE=ON -DVOTE_MIN_MARGIN=8 \
    -DPIPELINE_SELFTEST_IMAGE=$PWD/exports/npu/selftest_416_alpes10_emk_miroir/selftest_416.rgb
cmake --build build/pipeline_runner_416_hp -j8    # -> build/pipeline_runner_416_hp/pipeline_runner.mram.bin
```

- Le binaire pèse 3,21 Mo avec l'image d'essai de 416 px (2,94 Mo en 320 px), pour 4,46 Mio de MRAM. Le
  recadrage prend environ 950 octets de code.
- `-DPIPELINE_FLIP=ON` classe chaque imagette aussi retournée gauche-droite (deux inférences par animal) ; l'image
  d'essai doit alors venir de `sdk_eval_chain.py --miroir`, ce que vérifie `selftest_chain.py`.
- `-DPIPELINE_VOTE=ON` vote l'espèce affichée sur plusieurs images (`cpp/vote/`) ; sous `VOTE_MIN_MARGIN` codes
  d'écart entre les deux premières espèces, l'animal s'affiche « animal ? ». `g_chain` reste le résultat de
  l'image seule. Ces deux options sont éteintes par défaut.
- L'arène du SDK (2 Mio) est partagée : `CLASSIFIER_ARENA` (512 Kio par défaut) pour le classifieur, le reste
  pour le détecteur.
- `PIPELINE_SELFTEST_IMAGE` est facultative : c'est l'image d'essai du §6, écrite par
  `scripts/npu/sdk_eval_chain.py --selftest-dir`.
- Avant de toucher au recadrage : `make check-crop` le compile pour l'hôte et exige les mêmes octets que la
  référence Python `mountain.crop`.

## 5. Flasher

**Opération à faire valider** (jamais lancée par les scripts sans validation humaine) : elle écrit la MRAM et remplace
l'application en place. La première fois, c'est la démo d'usine qui est remplacée.

Avant de flasher :

- la carte est reliée par **J2 « PRG USB »** ;
- l'interrupteur J-Link est sur EN ;
- les cavaliers **J15 sont sur SEUART**.

```sh
source scripts/board/env.sh
SETOOLS="$ALIF_SETOOLS_ROOT" SE_PORT="$ALIF_SEUART_PORT" \
    bash external/organisateur/alif_aidge_sdk/tools/flash_mram.sh --cpu HP build/sdk_mobilenetv2_animaux_hp/mobilenetv2.mram.bin
```

Le script génère la table des matières (TOC) avec `app-gen-toc`, puis écrit l'image avec
`app-write-mram -p -b 55000`. Environ 75 s sous macOS.

Le script est écrit pour Linux. Sous macOS, il demande trois précautions :

- **donner `SE_PORT`**, sinon le script cherche `/dev/ttyACM*` ;
- **le port doit déjà être sur la ligne `comport`** de `$SETOOLS/isp_config_data.cfg`, écrite par `tools-config`.
  Sinon, d'après son code, le script la corrige avec un `sed -i` de syntaxe GNU, qui échoue sous macOS ;
- **le message `stat: illegal option -- c` est sans conséquence** : il manque seulement la taille annoncée.

Vérifier ensuite, en lecture seule :

```sh
(cd "$ALIF_SETOOLS_ROOT" && ./maintenance -c "$ALIF_SEUART_PORT" -opt gettoc getcpustatus)
```

Résultat attendu : une entrée `HP_APP` de la taille du `.mram.bin`, et `M55-HP` démarré à `0x80008000`.

- **Une seule image à la fois** : `--cpu HE` écrit à la même adresse et remplace l'image HP.
- **Pour changer de modèle**, flasher l'autre `.mram.bin` de la même façon.

### Bi-cœur : détecteur sur HP, classifieur sur HE

Architecture décidée (REQ-024/025/026) : `cpp/pipeline_dual/` produit deux images, une par cœur. Le HP détecte,
recadre et publie les imagettes dans une zone partagée ; le HE classe et rend les espèces. Le pipelining (T8)
superpose la détection de l'image N+1 à la classification de l'image N.

**Configuration par défaut (v6.7, 2026-12-20) : détecteur 512 × 512 sur HP + classifieur `fond12` sur HE (rejet du fond, marge −8), double tampon RGB et recadrage sous le NPU sur HP, arène du HE en SRAM0** (`fond11` à −16 était le défaut avant la v6.7 ; la v6.7 est archivée dans `artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20/`). Les noms d'espèces du classifieur s'affichent sur le LCD. Les deux builds se font sans option de modèle :

```sh
source scripts/board/env.sh
# 0. Sources générées (une fois ; exports/ n'est pas versionné). Les chemins par défaut du build :
#    HP 512 : exports/npu/exp-detecteur512-bicoeur-2026-12-16-generated
#       python external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py \
#           --export-dir exports/npu/exp-resolution-2026-12-16-sq512 --out exports/npu/exp-detecteur512-bicoeur-2026-12-16-generated
#    HE terrain03 : exports/npu/exp-detecteur512-bicoeur-2026-12-16-terrain03-he-generated
#       python external/organisateur/alif_aidge_sdk/alif_aidge_sdk/gen_model.py \
#           --export-dir exports/npu/exp-classifieur-2026-12-16-terrain03-kl40 --out exports/npu/exp-detecteur512-bicoeur-2026-12-16-terrain03-he-generated
# Options CMake du HE : -DDUAL_CLASSIFIER=fond12|fond11|terrain03|ancien (défaut fond12) ; -DDUAL_REJET_MARGE=<m> (défaut −8 avec fond12, −16 avec fond11,
#    vide = sans rejet ; "-DDUAL_CLASSIFIER=terrain03" = ancienne référence). HE fond12 : exports/npu/fond12-2026-12-16-he-generated (gen_model.py sur fond12-2026-12-16-he) ; HE fond11 : exports/npu/exp-rejet-inconnus-2026-12-16-fond11-he-generated
# Commande unique de REQ-028 (reconstruit à neuf les images de livraison, contrôle sha et mémoire, ≈ 7 min) :
#   source scripts/board/env.sh && bash scripts/dev/construire_livraison.sh [--seulement-512]
# Détail des deux builds qu'elle enchaîne (même dossier de sources, deux builds) :
# 1. Compiler les deux images
cmake -S cpp/pipeline_dual -B build/pipeline_dual_hp -G Ninja -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 -DALIF_CAMERA_MODULE=MT9M114
cmake --build build/pipeline_dual_hp -j8        # -> pipeline_dual_hp.mram.bin, .axf
cmake -S cpp/pipeline_dual -B build/pipeline_dual_he -G Ninja -DALIF_SUBSYSTEM=HE -DTARGET_BOARD=AppKit-e7 -DALIF_CAMERA_MODULE=MT9M114
cmake --build build/pipeline_dual_he -j8        # -> pipeline_dual_he.mram.bin, .axf
# 2. Contrôle : aucun recouvrement entre les deux images, et MRAM dans les bornes de carte.py
python scripts/board/dual_mem_check.py --hp build/pipeline_dual_hp/pipeline_dual_hp.axf \
    --he build/pipeline_dual_he/pipeline_dual_he.axf
# 3. Flasher les deux images, HE à l'adresse 0x80300000 (TOC à deux entrées écrite par carte.py)
python scripts/board/carte.py flasher --hp build/pipeline_dual_hp/pipeline_dual_hp.mram.bin \
    --he build/pipeline_dual_he/pipeline_dual_he.mram.bin@0x80300000 --note "<branche, but>"
```

**Options et défauts** (recopiées de `cpp/pipeline_dual/CMakeLists.txt`, état du 2026-12-20 ; les options `DUAL_*` sont
à passer en `-DNOM=valeur` au configure du HP ou du HE, selon le cas) :

| Option | Défaut | Effet |
|---|---|---|
| `DUAL_DETECTOR` | 512 | HP : détecteur 512, 416, 320 ou 640. Le 640 prend `qualite640.ld`, coupe le double tampon et **demande `-DDUAL_HE_ARENA_SRAM0=OFF`** (la zone partagée du 640 va jusqu'à 0x023DA000, dans l'arène du HE en SRAM0). |
| `DUAL_CLASSIFIER` | fond12 | HE : classifieur fond12, fond11, terrain03 ou ancien. |
| `DUAL_REJET_MARGE` | −8 avec fond12, −16 avec fond11, vide sinon | HE : marge de rejet du fond ; vide = sans rejet. |
| `MODEL_DIR` | celui de `DUAL_DETECTOR` / `DUAL_CLASSIFIER` | Sources générées à utiliser à la place des défauts. |
| `DETECTION_MAX_DET` | 5 | Détections retenues par image (REQ-012). |
| `LCD_IMAGE_SCALE` | 1 | Zoom entier de l'image du modèle sur le LCD (HP). |
| `DUAL_SPECIES_DIR` | celui du classifieur | HP : source des noms d'espèces affichés. |
| `DUAL_SELFTEST_FEED` | OFF | HP : remplace chaque capture par `DUAL_SELFTEST_IMAGE` (mesure sur scène chargée, sans geste). |
| `DUAL_SELFTEST_IMAGE` | vide | Fichier RGB888 brut 416 × 416 utilisé par `DUAL_SELFTEST_FEED`. |
| `DUAL_TRIAL` | OFF | HP : firmware d'essai d'aller-retour (T4) au lieu du détecteur. |
| `DUAL_PATCH_HASH` | OFF | HP et HE : hachage FNV-1a des imagettes. **OFF : le HE ne contrôle plus l'intégrité des imagettes.** |
| `DUAL_FAST_RESIZE` | ON | HP : redimensionnement caméra séparable en Helium (`--wrap`), identique à l'octet à celui du SDK. |
| `DUAL_FAST_PREPROCESS` | ON | HP : conversion RGB → int8 en Helium, identique à la boucle du SDK. |
| `DUAL_DRAW_UNDER_NPU` | ON | HP : affichage pendant l'attente du NPU ; OFF redonne la v4. |
| `DUAL_RGB_DTCM` | OFF | HP : image RGB en DTCM au lieu de SRAM0 ; aucun gain mesuré, incompatible avec le double tampon. |
| `DUAL_DOUBLE_TAMPON` | ON (OFF en 640) | HP : second tampon RGB en DTCM, image suivante redimensionnée sous le NPU ; OFF redonne la v5. |
| `DUAL_HP_DEFAUT` | ON | HP : faute → compteur, 2 s, reset du cœur ; OFF redonne la v6.3. |
| `DUAL_FAST_CROP` | ON | HP : recadrage précalculé (`crop_fast.cpp`), identique à l'octet ; OFF (avec `DUAL_PATCH_HASH=ON`) redonne la v6.4. |
| `DUAL_CROP_SOUS_NPU` | ON (OFF sans double tampon) | HP : recadrage et publication de l'image N-1 sous le NPU de N ; OFF redonne la v6.5. |
| `DUAL_HE_FAST_PREPROCESS` | ON | HE : conversions de l'imagette (droite et miroir) en Helium ; OFF : boucles octet par octet. |
| `DUAL_HE_MIRROR_MVE` | OFF | HE : miroir de l'imagette en Helium. **Ne pas activer : fige le HE dans `ethosu_wait` sur la carte.** |
| `DUAL_HE_NPU_CALM` | ON | HE : NPU calmé avant l'activation de son IRQ (REQ-035) ; OFF : pas de calme, reset du HE pendant une inférence possible. |
| `DUAL_HE_ARENA_SRAM0` | ON | HE : arène TFLM en SRAM0 (0x023B8400, 293 888 o) au lieu de SRAM1 ; OFF redonne la v6.6. Voir `DUAL_DETECTOR`. |

- Ne jamais passer par `flash_mram.sh` : il écrit une image unique et remplacerait les deux cœurs.
- Option `-DDUAL_HE_ARENA_SRAM0` : **ON par défaut depuis la v6.7**. Place l'arène du HE en SRAM0 (0x023B8400, 293 888 o) au lieu de la SRAM1 ; `=OFF` redonne la v6.6 à l'octet .
- `dual_mem_check.py` échoue sur un recouvrement de sections ALLOC hors `.bss.dual_shared`, qui doit tomber à la
  même adresse dans les deux images. Les TCM sont exemptées : elles sont locales à chaque cœur.
- **Lecture réutilisable** : `python scripts/board/lire_dual.py --axf <pipeline_dual_hp.axf> --n 40 --pause-ms 400
  [--sortie x.json]` (verrou pris) lit à chaud `g_dual`, `g_stats` et `g_chain`, et rend en JSON moyenne/min/max de
  `e2e_us`, `rtt_us`, classification HE, recadrage, tour, img/s, plus `hp_stalls`, `hp_dropped` et les espèces. Une valeur
  par réponse du HE ; sans animal `e2e_us` n'est pas défini. Chiffres de la config finale v6.7 (512, MESURÉ) : scène vide, tour 109,65 ms (9,1 img/s) ;
  5 animaux (selftest), tour 118,05 ms, `e2e_us` 230,7 ms (262,3 ms au plus) ; Rapide 416 : scène vide 78,65 ms (12,53 img/s),
  selftest 4 animaux 77,7 ms.
- **Console UART du HP** : `cpp/detector_runner/main.cpp` (l. 413-426) écrit une ligne d'état toutes les 16 images, d'environ
  190 caractères (temps, `e2e` et stalls du HE sur la même ligne). Ce coût est **inclus dans toutes les mesures v6.x** : le
  `printf` a été laissé tel quel au gel du code. Le commentaire du code estime environ 1 ms pour 12 caractères à 115 200 bauds,
  soit de l'ordre de 15 ms une fois sur 16 images (estimation, non mesurée séparément).
- **Arrêter le HE par la J-Link** : `scripts/board/jlink/he_halt_tient.jlink` (`h`, puis attente de 75 s, puis `g`) tient
  l'arrêt du HE pendant la mesure. `scripts/board/jlink/he_halt.jlink` (`h`, `exit`) **ne tient pas** l'arrêt : `exit` relance le cœur.
- **Scripts de carte utiles, hors de la liste ci-dessus** :
  - `scripts/board/r2_reset_he.py` : N resets du HE seul pendant le service, mesure la reprise (REQ-035, critère 10/10 en moins de 2 s).
  - `scripts/board/defaut_hp.py` : N fautes injectées sur le HP (état Défaut, DUAL_HP_DEFAUT), mesure la reprise.
  - `scripts/board/ref_rejet_tosa.py` : ajoute le rejet du fond (marge m) à la sortie de `sdk_eval_chain.py` (classifieur fond12), pour la référence du rejeu.
- **Reset des deux cœurs sans flasher** : `python scripts/board/reset_dual.py` (HE puis HP) ou `--mode he-seul` (HE redémarré seul, puis HP), sous verrou, avec ses scripts J-Link dans `scripts/board/jlink/`. Depuis l'image v2 (`bicoeur-512-fond12-v2-2026-12-16`) le HE refait sa poignée de main quand le HP redémarre (`boot_id`) : compteurs à 0 dans les deux cas. Avant, un reset laissait le HE sur le `magic` périmé de la zone NOLOAD. Après un reset J-Link du HP, reflasher avant `replay_chain.py`.
- **Lire `g_dual` et `g_stats` par la J-Link** (sans geste sur la carte) : `selftest_chain.lire` lit des zones
  mémoire par `JLink` sur le cœur HP (`AE722F80F55D5_HP`). Les symboles viennent de `pipeline_dual_hp.axf`.
  Zones utiles : `g_dual` (0x80 o : `hp_boot`, `he_ready`, `he_served`, `rtt_us`, compteurs `hp_*`, `e2e_us`),
  `g_stats` (0x28 o), `g_dual_drain` (4 o). Exemple jetable, à adapter :

  ```python
  import sys, struct
  sys.path.insert(0, 'scripts/board'); sys.path.insert(0, 'src')
  from selftest_chain import lire, symboles
  s = symboles('build/pipeline_dual_hp/pipeline_dual_hp.axf')
  zones = [('dual', s['g_dual'][0], 0x80), ('stats', s['g_stats'][0], 0x28)]
  for r in lire('AE722F80F55D5_HP', zones, repetitions=2, pause_ms=3000):
      print(struct.unpack_from('<%dI' % (0x80 // 4), r['dual']))
  ```

  La zone `g_dual` est en NOLOAD : elle n'est ni copiée ni mise à zéro au démarrage. `dual_hp_boot.cpp` remet à
  zéro tous ses compteurs avant `main()` ; une lecture avant ce point ou après un reflash partiel donne des
  valeurs aléatoires.
- **Rejeu des images sur la carte** : `scripts/board/replay_chain.py --build build/pipeline_dual_hp --axf pipeline_dual_hp.axf`
  (le HP est arrêté par la J-Link, `g_dual_drain` est posé pour que `g_chain` soit complet). Le résultat se compare à la
  référence `exports/npu/ref-win-2026-12-16-replay50.json` ; le rejeu ne donne pas de temps de bout en bout
  représentatifs.
- **État Défaut du HP (v6.4)** : `-DDUAL_HP_DEFAUT` (ON par défaut ; `=OFF` redonne le HP v6.3) fait passer chaque erreur du HP par `HP_FAIL(code)` : attente de 2 s puis reset du cœur. `scripts/board/defaut_hp.py` injecte une faute par la J-Link (un code dans `g_dual_inject_fault`), sous verrou.
- La carte mémoire, les adresses et les tailles des deux images se lisent dans les scripts d'édition de liens de `cpp/pipeline_dual/` (`*.ld`, `dual.cmake`) et dans le `.map` de chaque build.

## 6. Ce qu'on voit sur la carte

D'après le code de l'exemple (`examples/mobilenetv2/main.cpp`) :

- l'inférence tourne en boucle, sans appui sur le joystick ;
- le modèle voit le **carré central** de l'image de la caméra, réduit à sa taille d'entrée : viser le sujet au
  centre ;
- en haut de l'écran s'affichent :
  - les images par seconde (`FPS`), le temps `NPU` en ms et le cœur (`HP`) ;
  - puis les temps `CAM`, `PRE` et `DRAW` en ms ;
  - en dessous, le top-5 en pourcentages ;
- la console (UART2, 115 200 bauds) écrit le top-5 de chaque image. Pour la lire, passer J15 sur UART2, puis le
  remettre sur SEUART avant de flasher. Pas encore essayé.

### Mesures par la J-Link

Le firmware tient ses mesures dans la structure `g_stats` (six mots de 32 bits : numéro d'image, attente de la
caméra, prétraitement, NPU, affichage, en ms, puis images par seconde × 10). Le profil d'exécution du SDK coupe le
domaine de débogage : la J-Link ne voit le cœur que si le firmware vient de `cpp/classifier_runner/` (§4).

```sh
source scripts/board/env.sh
A=build/classifier_runner_hp/classifier_runner.axf
arm-none-eabi-nm $A | grep -E "g_stats|g_scores|g_arena"     # adresses, à reporter ci-dessous
printf 'connect\nmem32 0x2000401c 6\nmem32 0x20004038 5\nexit\n' > /tmp/stats.jlink
JLinkExe -NoGui 1 -device AE722F80F55D5_HP -if SWD -speed 4000 -autoconnect 1 -CommandFile /tmp/stats.jlink
```

Ce sont des lectures de mémoire : le cœur continue de tourner, rien n'est écrit. `g_scores` contient les
probabilités, en flottants, dans l'ordre des classes.

**Relevé du 2026-12-08**, cœur HP, classifieur à 5 espèces en 128 × 128 (`equipe5_mobilenetv2_050_128_g2`) :

| | Sur la carte | Estimation de Vela |
|---|---|---|
| Images par seconde | 24,9 (250 images en 10 s) | – |
| Attente de la caméra | 28 ms | – |
| Prétraitement | moins de 1 ms | – |
| NPU (`Invoke()`) | 2 ms | 1,99 ms |
| Affichage | 6 ms | – |
| Arène TFLM occupée | 264 592 octets sur 2 Mio | 258,0 Kio (SRAM) |

- Les temps sont des millisecondes entières, tronquées par le firmware.
- La cadence est fixée par la caméra, pas par le modèle.
- L'arène occupée se lit dans l'allocateur de TFLM, placé dans les 36 derniers octets de l'arène
  (`mem32 0x081FFFD0 12` pour une arène de 2 Mio à 0x08000000) : `head_` − `buffer_head_` donne 264 256 octets,
  `buffer_tail_` − `tail_` 336 octets. `ACTIVATION_BUF_SZ` peut donc descendre largement sous 2 Mio pour ce modèle.
- Ce relevé ne dit rien de la justesse sur de vrais animaux : il reste à présenter des images à la caméra.

Pour mémoire, les estimations de Vela pour le temps NPU sont de 12,9 ms pour l'exemple à 1000 classes et de
12,1 ms pour la variante à 398 classes ; ces deux modèles n'ont pas été mesurés sur la carte.

**Relevé du 2026-12-08, détecteur**, cœur HP, MDv6-YOLOv10-c officiel en 320 × 320 avec plancher de 8, firmware
`cpp/detector_runner/`. Sa structure `g_stats` a dix mots : numéro d'image, attente de la caméra, prétraitement,
NPU (ms), décodage (µs), affichage, tour complet (ms), images par seconde × 10, nombre de détections (ou code
d'erreur négatif du décodeur), octets d'arène occupés. `g_detections` contient les détections, six mots chacune
(quatre flottants pour la boîte, le score, puis la classe).

| | Sur la carte | Estimation de Vela |
|---|---|---|
| Images par seconde | 12,5 (tour complet : 80 ms) | – |
| Attente de la caméra | 24 ms | – |
| Prétraitement | 3 ms | – |
| NPU (`Invoke()`) | 43 ms | 52,2 ms |
| Décodage sur le M55 | 0,22 ms, image sans détection | – |
| Affichage | 6 ms | – |
| Arène TFLM occupée | 824 272 octets sur 2 Mio | 804,2 Kio (SRAM) |

- Vingt relevés à une seconde d'intervalle donnent les mêmes valeurs, à 1 ms près.
- Le NPU est **plus rapide** que l'estimation de Vela (43 ms pour 52,2 ms).
- La scène ne contenait ni animal ni personne : le décodeur n'a rendu aucune détection, et son temps est celui
  du seuillage des 2 100 ancres. **Le temps avec des détections et la justesse des boîtes sur la carte restent à
  relever**, en présentant des photos à la caméra. Le décodeur lui-même est validé sur hôte (`make check-decoder`).
- L'image que voit le modèle se lit dans le tampon `rgb_image` du firmware (`savebin` de la J-Link, cœur arrêté
  par `halt` puis relancé par `go`) : utile pour vérifier le cadrage et l'orientation de la caméra.

**Relevé du 2026-12-08, chaîne complète**, cœur HP, firmware `cpp/pipeline_runner/` : même détecteur, classifieur
à 5 espèces en 128 × 128 (`equipe5_mobilenetv2_050_128_g2`). Le firmware affiche l'image, les boîtes avec le nom
de l'espèce, la liste des détections et la dernière imagette passée au classifieur. Ses mesures sont dans
`g_stats` (boucle caméra) et `g_chain` (résultat de la dernière image) ; `scripts/board/selftest_chain.py` les lit
et les met en forme, sans rien écrire sur la carte :

```sh
source scripts/board/env.sh
python scripts/board/selftest_chain.py --build build/pipeline_runner_416_hp \
    --selftest exports/npu/selftest_416_alpes10_emk_miroir --detector $D --classifier $C --samples 10
```

| | Sur la carte |
|---|---|
| Images par seconde, scène sans animal | 12,5 (tour complet : 79 ms) |
| Attente de la caméra | 21 ms |
| Détecteur (`Invoke()`) | 43,3 ms |
| Décodage sur le M55 | 0,22 ms sans détection, 0,41 ms avec 4 détections |
| Recadrage, par imagette de 128 × 128 | 4,5 ms (image d'essai, lue en MRAM) |
| Classifieur, par imagette | 2,9 ms |
| Affichage | 9 ms |
| Arènes TFLM occupées | détecteur 824 272 octets, classifieur 264 592 octets |

- Dix relevés à une seconde d'intervalle donnent les mêmes valeurs, à 1 ms près.
- Les temps de recadrage et de classification viennent de **l'image d'essai** : la scène devant la caméra ne
  contenait pas d'animal. Avec quatre animaux, la chaîne prend 78 ms hors caméra et affichage, pour une cible de
  1 000 ms (REQ-003).
- L'image d'essai est lue dans la MRAM, plus lente que la SRAM où arrive l'image de la caméra : son recadrage et
  son prétraitement (4,3 ms pour 3 ms depuis la caméra) sont donc un peu surestimés.

**L'essai au démarrage** compare la carte à l'hôte sur une image embarquée, étape par étape. Résultat du
2026-12-08, sur une photo de blaireaux de l'ensemble de test :

- **décodeur** : `mountain.yolov10_decode`, appliqué aux sorties int8 relues sur la carte, redonne ses quatre
  détections (écart de boîte de 1,4 × 10⁻⁵ px) ;
- **recadrage** : `mountain.crop`, appliqué aux boîtes de la carte, redonne les mêmes carrés et les mêmes octets
  pour les quatre imagettes ;
- **classifieur** : quand l'imagette est la même que celle de la référence (deux cas sur quatre), ses codes de
  sortie sont ceux du modèle de référence TOSA, sans aucun écart ;
- **détecteur** : ses sorties **ne sont pas** celles du modèle de référence TOSA. Les codes de classes
  coïncident à plus de 99 %, mais 65 à 76 % des codes de boîtes diffèrent, de 2 à 2,5 codes en moyenne (un code
  vaut 0,08 logit DFL), et 1 % de plus de 16 codes. Les boîtes des détections bien notées bougent de 0,3 px au
  plus ; en revanche la liste des détections proches du seuil change (quatre sur la carte, cinq pour la
  référence). Ce que cela coûte en rappel se mesure par le rejeu d'images, ci-dessous.

**Rejouer un jeu d'images sur la carte** (`scripts/board/replay_chain.py`). L'essai au démarrage ne porte que sur
une image. Pour noter la chaîne sur le NPU avec un jeu entier, sans reflasher, la J-Link pose un point d'arrêt
matériel à l'entrée de `run_chain`, écrit à chaque arrêt une image de test dans le tampon de la caméra (en SRAM,
`loadbin … noreset`) et relit le résultat de la précédente dans `g_chain`. Rien n'est écrit en MRAM. Compter
1,5 à 5 s par image.

```sh
source scripts/board/env.sh
python scripts/board/replay_chain.py --build build/pipeline_runner_416_hp --dataset data/datasets/inat/faune \
    --detector $D --classifier $C \
    --reference exports/npu/chain_416_alpes10_emk_miroir.json      # images de test d'iNaturalist (--miroir)
python scripts/board/replay_chain.py --build build/pipeline_runner_416_hp \
    --dataset data/datasets/camera_traps/missouri --frames data/datasets/camera_traps/missouri/frames.jsonl \
    --detector $D --classifier $C --reference exports/camera_traps/missouri_int8.json   # boîtes tracées à la main
```

`--reference` compare, image par image, à la même évaluation faite sur PC par le modèle de référence TOSA
(`scripts/npu/sdk_eval_chain.py`, `scripts/detector/eval_camera_traps.py`) ; les images vues des deux côtés sont
les mêmes à l'octet près, leur empreinte est vérifiée. Détecteur de `--cls-range 16`, classifieur 5 espèces en
128 × 128, seuil 0,25 :

| | Modèle de référence TOSA (PC) | NPU, 2026-12-08 | NPU, 2026-12-09 (`--rescale-maxpool`) |
|---|---|---|---|
| 288 images de test d'iNaturalist : animal retrouvé | 86,8 % | 82,6 % | **86,8 %** |
| … chaîne complète (animal retrouvé, bonne espèce) | 73,6 % | 71,2 % | **73,6 %** |
| 685 animaux tracés à la main, pièges photographiques : retrouvés | 75,6 % | 72,4 % | identique en 384 px¹ |
| 329 images de pièges photographiques notées sans animal : « animal » signalé | 19,1 % | 10,9 % | identique en 384 px¹ |

¹ Rejoué en 384 px seulement : 74,5 % et 17,9 %, exactement les chiffres de la référence TOSA en 384 px.

- **Jusqu'au 2026-12-08, le NPU retrouvait 3 à 4 points d'animaux de moins que le modèle de référence TOSA.** La
  cause est trouvée et contournée : Vela n'exécutait pas un changement d'échelle du SPPF. Depuis, la carte rend
  les mêmes détections et les mêmes espèces que la référence sur les 288 images.
- **Si l'essai au démarrage ne dit pas « identiques au code près »**, chercher la couche fautive avec des sondes :
  `sdk_eval_detector.py --taps <tenseurs> --probe-image <image d'essai>`, firmware compilé avec
  `-DPIPELINE_PROBE=ON`, puis `scripts/board/probe_npu.py` compare chaque tenseur à la référence.
- Le taux sur les images vides majore le vrai taux de fausses alarmes : une part de ces images montre un animal
  que l'annotation n'a pas retenu.

Pour essayer sans animal sous la main, on peut afficher des photos sur un écran face à la caméra. Les scores
différeront de ceux du PC à cause des reflets, du moiré et de l'éclairage.

### Poste Windows : le banc carte en une commande (REQ-028)

```sh
source scripts/board/env.sh
python scripts/bench/banc_carte.py --hp-export exports/npu/<détecteur> --cls-export exports/npu/<classifieur> \
    --par-espece 20 --sujet <nom-stable> --titre "<but>"      # sans --par-espece : toutes les images
```

- Elle enchaîne : sources C++ (`gen_model.py`), référence TOSA, compilation de `cpp/pipeline_runner`
  (`-DPIPELINE_SELFTEST_IMAGE` toujours passé), flash `carte.py flasher`, rejeu J-Link, comparaison image par image,
  puis `mesures.py ajouter` (MESURÉ). Code de sortie 2 : la carte ne rend pas exactement la référence TOSA.
- Les chemins relatifs se cherchent ici puis sous la racine du dépôt. Option `--jobs` : processus.
- La référence TOSA (`sdk_eval_chain.py --jobs N --cache-dir`) tient 1 cœur par processus : 45 s par image seul, environ
  5 s par image à 14 processus. Ses sorties sont en cache exact (`artifacts/cache_tosa/`, clé = modèle + entrée) :
  un classifieur qui change ne recalcule pas le détecteur. Résultat en cache aussi : `artifacts/banc/<exports>__n<N>/`.
- La carte est partagée : la commande attend le verrou (`MOUNTAIN_CARTE_ATTENTE`, 1 800 s) et recommence si un autre
  agent flashe pendant le rejeu. `img_s_calcul_estime` est un calcul (détecteur, décodage, recadrage, classifieur),
  sans caméra ni LCD.

## 7. Pièges

| Symptôme | Cause | Remède |
|---|---|---|
| `Could not find a version that satisfies the requirement aidge-core` | pas de wheel Aidge sous macOS | Linux ou Windows, ou Docker depuis un Mac (§1) |
| Vela refuse le modèle (`Output data type not supported`) | `aidge_export_ethos` officiel, sans `ethos_be` | branche `feat/ethos-be-lowering` du fork (§1) |
| L'export de YOLOv10 échoue sur un Slice | le fork convertit mal un Slice sur l'axe des canaux lors du passage en NHWC | `scripts/npu/onnx_slices_to_split.py` avant l'export |
| `Segmentation fault` pendant la quantification, dans l'image Docker | non élucidé ; observé une fois sur quatre exports identiques | relancer la même commande |
| CMake refuse le modèle à la configuration | modèle exporté pour l'autre cœur | réexporter avec la bonne `--target` |
| Opérateurs sur le CPU après Vela | le firmware n'a que l'opérateur Ethos-U | modifier le modèle jusqu'à `CPU operators = 0` |
| Carte non détectée | port USB, câble ou interrupteur J-Link | J2 PRG USB, câble de données, J-Link sur EN |
| Caractères illisibles sur le port série | mauvais UART ou mauvais débit | J15 sur SEUART : 55 000 bauds (SETOOLS) ; sur UART2 : console à 115 200 bauds |

## 8. Et ensuite

- **Notre classifieur (Q3)** tourne sur le cœur HP depuis le 2026-12-08, avec le firmware de l'exemple : entrée
  carrée RGB, une sortie de N logits en 4-D, constantes `classes` et `top_k` fournies par l'export. Restent à
  faire : le présenter à de vrais animaux (photos devant la caméra), puis le porter sur le cœur HE.
- **Le détecteur** : le décodeur YOLOv10 est écrit en C++ (`cpp/yolov10_decode/`) et validé sur hôte contre la
  référence Python ; le firmware `cpp/detector_runner/` compile. Il tourne sur le cœur HP depuis le
  2026-12-08 (mesures au §6). Reste à lui présenter des animaux : aucune détection n'a encore été vue par la
  caméra, seulement sur l'image d'essai de la chaîne.
- **La chaîne complète** tourne sur le cœur HP depuis le 2026-12-08 (`cpp/pipeline_runner/`, mesures au §6) :
  recadrage de `cpp/crop/`, puis classifieur. Elle est notée sur le NPU par rejeu d'images (§6). Restent à
  faire : la voir sur de vrais animaux devant la caméra, la reprise après une erreur d'inférence (REQ-035), et
  comprendre pourquoi le NPU s'écarte du modèle de référence TOSA dans les SiLU (Q8).
- **Monter en résolution** : d'après Vela, le détecteur en 384 ou 416 tient dans les budgets (78 et 95 ms,
  1,16 et 1,36 Mio de SRAM) et retrouve plus de petits animaux. Non essayé sur la carte : la caméra doit alors
  livrer une image de cette taille.
- **Le détecteur sur HP et le classifieur sur HE** : question Q4. Le SDK ne flashe qu'une image à la fois.
