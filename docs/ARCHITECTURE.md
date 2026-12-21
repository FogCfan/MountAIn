# Architecture du dépôt

Ce document explique **pourquoi** le dépôt est rangé ainsi. Pour la liste des
commandes, voir le [README](../README.md).

## Le problème que cette structure résout

Le dépôt était un répertoire plat de ~45 scripts Python à la racine, mêlant
des itérations successives (`export_detector.py` jusqu'à `_v6.py`, plus un
`.bak`), quatre scripts de quantification qui se recouvraient, et 1,2 Go
d'exports C++ générés commités. Trois conséquences concrètes :

1. **Impossible de savoir quel script est le bon.** Entre `quantize_int8.py`,
   `quantize_and_export_cpp.py`, `quantize_pipeline_int8.py` et
   `rebuild_classifier_int8.py`, rien n'indiquait lequel appeler.
2. **Le code dupliqué divergeait.** Le bloc « charger l'ONNX, marquer les
   Producer constants, plier les constantes, propager les dimensions » était
   recopié dans huit fichiers, chaque copie ayant dérivé sur un détail. De
   même pour `MEAN`/`STD` et le pré-traitement — or le pré-traitement de la
   calibration PTQ **doit** être identique à celui de l'entraînement, sinon la
   quantification s'étalonne sur la mauvaise distribution.
3. **Les constantes vivaient dans le code.** Changer le seuil de confiance
   demandait de l'éditer dans quatre fichiers, en espérant n'en oublier aucun.

## Les cinq couches

```
configs/        ← les valeurs          (ce que la chaîne doit faire)
src/mountain/   ← le socle             (comment, de façon réutilisable)
scripts/        ← les points d'entrée  (quand, dans quel ordre)
cpp/            ← la cible             (le code qui tournera sur la carte)
tests/ tools/   ← la vérification      (preuve que ça marche)
```

La règle de dépendance est unidirectionnelle : `scripts/` importe
`src/mountain/`, qui lit `configs/`. Jamais l'inverse. Un script ne définit
pas de constante métier et ne contient pas d'algorithme réutilisable — il
orchestre.

### `configs/` — les valeurs

Quatre YAML commentés plus la liste des classes. Toute valeur qui pilote le
comportement de la chaîne vit ici : résolutions d'entrée, seuils de
confiance et d'IoU, nombre maximal de détections, normalisation, hyper-
paramètres d'entraînement, options de PTQ, budgets mémoire de la cible.

Les commentaires portent la **traçabilité vers les exigences** (`REQ-010`,
`REQ-012`…) et distinguent les valeurs sourcées des hypothèses marquées
`[POSÉ]`, à confirmer sur la carte. C'est ce qui permet de relire la
configuration sans ouvrir le modèle MBSE.

### `src/mountain/` — le socle commun

Un paquet Python installable (`pip install -e .`), en layout `src/` pour qu'il
ne soit importable qu'une fois installé — pas d'import accidentel depuis le
répertoire courant.

| Module | Rôle |
|---|---|
| `paths.py` | **source unique de vérité des chemins.** Toute constante de fichier ou de dossier. Permet de lancer n'importe quel script depuis n'importe où. |
| `config.py` | lecture et mise en cache de `configs/*.yaml` et des noms de classes |
| `preprocess.py` | pré-traitement d'image — la seule définition de `MEAN`/`STD` et du passage en NCHW |
| `aidge/graph.py` | préparation d'un graphe AIDGE depuis un ONNX : marquage des Producer, pliage, propagation de dimensions, promotion des scalaires 0-D, fusion BatchNorm |
| `aidge/export.py` | appel de `aidge_export_cpp` en absorbant les changements d'API entre versions |
| `board.py` | découverte des ports série de la carte, débits, référence du composant |
| `mobilenetv2.py` | le classifieur pour la carte : MobileNetV2 de `timm` en ReLU, normalisation repliée dans la première convolution (entrée dans [0, 1]), tête en convolution 1×1 ; export ONNX avec contrôle des opérateurs |
| `yolov10.py` | le détecteur officiel réduit à ses six sorties brutes pour le NPU : téléchargement contrôlé des poids, plancher des logits de classe, export ONNX |
| `yolov10_decode.py` | référence NumPy du décodage de ces six sorties (seuil, DFL, boîtes), sans `torch` |
| `crop.py` | référence NumPy du recadrage de l'imagette sur la carte : carré de `preprocess.square_crop_box` arrondi au pixel, puis bilinéaire en arithmétique entière |
| `chain.py` | référence de la chaîne de la carte, étape par étape : codes int8, décodage, recadrage, classification ; les deux modèles sont des fonctions passées par l'appelant |

Le sous-paquet `aidge/` isole volontairement tout ce qui touche à l'API
d'AIDGE. Cette API a bougé entre 0.9 et 0.10 (signature d'export à mots-clés
variables, puis `ExportConfig`). Concentrer ces appels ici fait qu'une
nouvelle version d'AIDGE se gère en un seul endroit, au lieu de huit
introspections de signature recopiées.

### `scripts/` — les points d'entrée

Groupés par étape de la chaîne, pas numérotés : une numérotation préfixée
(`01_`, `02_`…) se périme dès qu'une étape s'insère au milieu. L'ordre est
porté par le `Makefile` et le tableau du README, qui sont faciles à corriger.

```
scripts/detector/      récupération des poids, fine-tuning, export C++
scripts/classifier/    construction du dataset, entraînement, export C++
scripts/quantize/      PTQ int8 des deux modèles
scripts/pipeline/      assemblage du C++ autonome, référence Python
scripts/board/         console série, outils de la carte, firmware de démonstration
scripts/npu/           export AIDGE → TOSA → Vela pour l'Ethos-U55
```

Deux chaînes cohabitent pour les modèles. La première, d'origine, passe par
l'export C++ d'AIDGE (`fetch_megadetector.py`, `build_dataset.py`, `train.py`,
`scripts/quantize/`). La seconde vise le NPU par le SDK du porteur :

- `scripts/detector/export_onnx_npu.py` prépare le MegaDetector officiel, sans
  le réentraîner (`mountain.yolov10`) ;
- `scripts/classifier/build_dataset_inat.py` construit un jeu d'imagettes sous
  licence libre à partir d'iNaturalist, découpé par observateur, avec la source
  et la licence de chaque image ;
- `scripts/classifier/train_mobilenetv2.py` entraîne le MobileNetV2 de
  `mountain.mobilenetv2` et écrit son ONNX ; `env_gpu.sh` garde les caches des
  outils dans le dépôt, pour une machine partagée ;
- `scripts/classifier/fetch_test_frames.py` récupère des images entières de
  l'ensemble de test, avec la boîte de l'animal, pour évaluer la chaîne de bout
  en bout ;
- `scripts/detector/fetch_camera_traps.py` récupère des images de pièges
  photographiques annotées à la main, dont une part sans animal, et
  `scripts/detector/eval_camera_traps.py` y mesure le détecteur (flottant ou
  int8) : rappel par taille d'animal et fausses alarmes sur les images vides.

Leurs réglages sont dans `configs/classifier_mobilenetv2.yaml` et
`configs/detector.yaml`. La suite se fait dans `scripts/npu/`.

`scripts/board/` est le premier morceau qui touche au matériel. Sa logique
réutilisable — découverte des ports, débits, référence du composant — est dans
`mountain.board`, pour qu'un futur script de flash MRAM n'ait pas à la
redécouvrir. Sa seule subtilité tient à ce que le port PRG USB expose **deux**
UART : la console applicative à 115 200 bauds [POSÉ] et celle du Secure
Enclave à 55 000. Les confondre ne lève aucune erreur — d'où le garde-fou
`allowed_bauds` de `configs/board.yaml` et le refus de deviner entre deux
ports indiscernables.

`scripts/board/` contient aussi deux scripts shell, parce qu'ils ne font
qu'enchaîner des outils externes : `env.sh` fixe les chemins de J-Link, de
SETOOLS, de la toolchain Arm et du kit d'évaluation ML d'Alif (clone local
dans `external/`, non versionné) ; `build_img_class.sh` compile l'exemple de
classification de ce kit avec un modèle donné et prépare le paquet ATOC. Aucun
des deux n'écrit sur la carte : le flash reste une étape manuelle, soumise à
validation (voir [GUIDE_CARTE.md](GUIDE_CARTE.md)). `selftest_chain.py` relit par la
J-Link l'essai au démarrage du firmware `cpp/pipeline_runner/` et le compare à
la référence de l'hôte ; il ne fait que lire la mémoire. `replay_chain.py`
rejoue un jeu d'images entier dans ce firmware : à un point d'arrêt, il écrit
chaque image à la place de celle de la caméra, en SRAM, et relit le résultat
de la chaîne. C'est la mesure de la chaîne telle que le NPU l'exécute ; rien
n'est écrit en MRAM.

`scripts/npu/` est le début du portage sur le NPU, qui suit le SDK du porteur
(`alif_aidge_sdk`) :

- `sdk_export_report.py` appelle l'export du SDK (PTQ d'AIDGE, fork
  `aidge_tosa`, Vela) et en résume le résultat ;
- `onnx_slices_to_split.py` prépare l'ONNX du détecteur pour ce fork ;
- `sdk_mobilenetv2_animaux.py` réduit le MobileNetV2 de l'exemple du SDK aux
  398 classes animales d'ImageNet, pour la démonstration sur la carte ;
- `sdk_export_classifier.py` exporte un entraînement de
  `scripts/classifier/train_mobilenetv2.py` et mesure le top-1 du graphe int8
  sur le jeu de test, à côté de celui de l'ONNX flottant ;
- `sdk_eval_detector.py` fait de même pour le détecteur : rappel du graphe
  int8 à la résolution de la carte, par rapport au modèle officiel en 640.
  Avec `--cls-range`, il resserre l'échelle int8 des sorties de classe entre
  la quantification et l'export (`sdk_commun.resserrer_sorties`) ; avec
  `--silu-table` et `--rescale-maxpool`, il réécrit le graphe quantifié sans
  changer un code (`silu_table.py` : un SiLU en une table ;
  `rescale_maxpool.py` : contournement d'un défaut de Vela), ce que contrôle
  `check_reecritures_tosa.py` ; avec `--taps`, il ajoute des tenseurs
  internes aux sorties, pour `scripts/board/probe_npu.py` ;
- `sdk_eval_chain.py` évalue les deux exports enchaînés (`mountain.chain`,
  modèle de référence TOSA) sur des images entières de test, et prépare
  l'image d'essai du firmware `cpp/pipeline_runner/` ;
- `sdk_commun.py` porte ce que ces scripts partagent ;
- `export_classifier.py`, antérieur, produit un `.tflite` pour le kit d'Alif
  (convention d'entrée `pixel − 128`). Il prend ses chemins dans
  `mountain.paths` et sa normalisation dans `mountain.preprocess`, comme le
  reste de la chaîne.

Ces exports demandent `aidge_tosa`, `aidge_export_arm_ethos` et Vela, qui ne
sont pas dans `make install`. `docker/aidge/Dockerfile` décrit une image avec
leurs versions officielles ; les dépôts du porteur s'y ajoutent par le
`PYTHONPATH`. `aidge_docker.sh` sert aux machines sans wheel AIDGE (macOS) :
il exécute une commande dans cette image sur une machine Linux jointe en SSH.
Les sorties vont dans `exports/npu/`. La suite (sources du modèle, firmware du
SDK, flash) est décrite dans [GUIDE_CARTE.md](GUIDE_CARTE.md).

### `cpp/` — la cible

```
cpp/detector_standalone/  main.cpp — VRAIE source, à éditer
cpp/wildlife_pipeline/    instantané de référence d'une sortie générée
cpp/third_party/stb/      stb_image.h (décodage JPEG, en-tête unique)
cpp/extended_sram/        module pour la carte : SRAM6 à SRAM9 (alimentation, MPU, script de link)
cpp/sram_probe/           firmware de test de ce module, construit avec le SDK du porteur
cpp/yolov10_decode/       décodeur YOLOv10 du M55 (C++ pur) et son build hôte
cpp/crop/                 recadrage de l'imagette sur le M55 (C++ pur) et son build hôte
cpp/vote/                 vote de l'espèce sur plusieurs images (C++ pur) et son build hôte
cpp/detector_runner/      firmware du détecteur : caméra, NPU, décodeur, boîtes sur le LCD
cpp/pipeline_runner/      firmware de la chaîne : détecteur, décodeur, recadrage, classifieur, espèces sur le LCD
cpp/keep_debug/           garde le domaine de débogage sous tension, pour la J-Link
cpp/classifier_runner/    firmware du classifieur : l'exemple du SDK, mesures lisibles par la J-Link
```

Les neuf derniers dossiers visent la carte, par le SDK du porteur
(`alif_add_runner()`), et non le build hôte. `extended_sram/` rend
utilisables les 5,25 Mio de SRAM que le SDK laisse hors tension et hors de la
MPU, sans modifier le SDK ; `sram_probe/` le vérifie et mesure les débits. Mode
d'emploi et état : [cpp/sram_probe/README.md](../cpp/sram_probe/README.md).
`classifier_runner/` compile l'exemple `mobilenetv2` du SDK avec notre modèle et
garde le domaine de débogage sous tension (`keep_debug/`) : les temps mesurés
par le firmware se lisent à la J-Link ([GUIDE_CARTE.md](GUIDE_CARTE.md) §6).

`yolov10_decode/` suit le schéma d'`alif_yolo_fastest` : le
décodeur est du C++ pur, sans dépendance au firmware, pour que le même fichier
se compile pour la carte et pour l'hôte. Sa référence est
`mountain.yolov10_decode` ; `tests/check_yolov10_decode_cpp.py` compile le
build hôte (`host_test/`) et compare les deux sur des sorties int8. Toute
modification du décodeur se fait des deux côtés et se valide par ce contrôle.
`detector_runner/` l'emploie sur la carte, derrière le MegaDetector officiel.

`crop/` suit le même schéma pour l'imagette du classifieur (REQ-013) : référence
`mountain.crop`, contrôle `tests/check_crop_cpp.py`, qui exige les mêmes octets
des deux côtés. `pipeline_runner/` enchaîne les deux modèles sur un même cœur :
le détecteur passe par `alif_add_runner()`, le classifieur est ajouté comme
second modèle sous un autre espace de noms (voir son `CMakeLists.txt`), et
`tflm_model.*` remplace le `ModelRunner` du SDK, qui ne tient qu'un modèle. Sa
référence est `mountain.chain` ; avec une image d'essai embarquée,
`scripts/board/selftest_chain.py` compare ce que la carte a calculé à cette
référence, étape par étape, et `scripts/board/replay_chain.py` note la chaîne
de la carte sur un jeu d'images entier ([GUIDE_CARTE.md](GUIDE_CARTE.md) §6).
`mountain.chain` porte aussi la note et le bilan d'une évaluation, communs à
l'hôte et à la carte.

`vote/` suit le même schéma pour le vote de l'espèce sur plusieurs images :
référence `mountain.vote`, contrôle `tests/check_vote_cpp.py` (`make
check-vote`). `pipeline_runner/` s'en sert avec `-DPIPELINE_VOTE=ON` ; avec
`-DPIPELINE_FLIP=ON`, il classe aussi chaque imagette retournée gauche-droite
(référence `mountain.chain.codes_avec_miroir`).

La distinction entre les trois premiers dossiers est le point le plus subtil de la
structure, et elle mérite d'être explicite.

`cpp/detector_standalone/main.cpp` est une **vraie source**. Elle vivait
auparavant dans une chaîne Python de 188 lignes au milieu du script d'export —
donc sans coloration syntaxique, sans compilation possible à l'unité, et sans
diff lisible. Elle est maintenant un fichier `.cpp`, que le script recopie dans
l'export avant de compiler.

`cpp/wildlife_pipeline/` est **un instantané**, pas une source.
`scripts/pipeline/build_standalone_cpp.py` génère intégralement le pipeline à
deux modèles : il efface son dossier cible, y recopie les sources `dnn/` des
deux exports int8, puis écrit `main.cpp`, `CMakeLists.txt` et les deux scripts
de version. Sa cible est `exports/wildlife_pipeline/`, non versionnée. Ce qui
est versionné sous `cpp/` est une copie de la dernière sortie connue, pour
pouvoir la relire — le générateur porte son C++ dans une f-string de ~260
lignes, bien moins lisible que son résultat — et pour voir ce que change une
modification du générateur.

C'est un compromis assumé, et il est documenté dans
`cpp/wildlife_pipeline/README.md` pour que personne n'édite l'instantané en
croyant modifier le build. La bonne cible serait un fichier gabarit, mais la
conversion d'une f-string contenant des accolades C++ à chaque ligne est
exactement le genre de changement qu'il faut pouvoir exécuter pour le valider.

Les deux `.map` sont des scripts de version de l'éditeur de liens. Ils
existent parce que les deux modèles exportés définissent tous les deux un
symbole `model_forward` : chaque modèle devient une bibliothèque partagée qui
n'exporte que son propre point d'entrée, ce qui évite la collision. Une version
antérieure renommait les symboles avec
`nm` + `objcopy`, ce qui dépendait des binutils GNU et ne marchait pas sur
macOS.

### `tests/` et `tools/`

`tests/` contient les contrôles de **parité Python ↔ C++**. Le post-traitement
(décodage DFL, sigmoïde, NMS) existe nécessairement en deux exemplaires : le
C++ est la cible, Python est l'oracle. Tout changement se valide en comparant
les deux — c'est le seul moyen raisonnable de déboguer un décodeur d'ancres,
et c'est la démarche de `alif_yolo_fastest`.

Ces fichiers sont préfixés `check_` et non `test_` : ce sont des scripts
exécutables qui ont besoin d'artefacts construits (modèles, exports, binaire
compilé), pas des tests unitaires. Le préfixe les tient hors de la collecte
pytest, laissant `test_*.py` disponible pour de vrais tests unitaires.

`tools/` contient les audits et diagnostics hors chaîne nominale : compter
les opérateurs `Generic` d'un graphe avant de tenter un export, balayer les
options de PTQ, explorer le tiling. On les lance ponctuellement pour
comprendre, pas pour produire.

`tools/u55/` y ajoute les estimations de Vela pour l'Ethos-U55 : temps
d'inférence, pic de SRAM et taille en MRAM d'un modèle, couche par couche,
sans carte. Ces outils passent par TFLite et non par AIDGE ; ils servent à
comparer des tailles d'entrée et des architectures, et écrivent dans
`artifacts/u55_profile/`.

## Les quatre familles de données

Un seul dossier de données est versionné. La règle : **si un script peut le
régénérer, git ne le suit pas.**

| Dossier | Contenu | Versionné | Pourquoi |
|---|---|---|---|
| `data/samples/` | images de référence | **oui** | quelques centaines de Ko, nécessaires aux contrôles |
| `data/datasets/` | datasets construits | non | reconstructible par `make dataset` |
| `models/` | `.pt`, `.onnx` | non | binaires volumineux → GitHub Releases |
| `exports/` | sources C++ générées, pipeline assemblé | non | régénérable, et c'était 1,2 Go |
| `artifacts/` | images annotées, `.bin`, journaux | non | sorties de run, jetables |

`models/` mérite une précision : les artefacts de modèles ne se versionnent
pas dans git, qui ne sait pas les compresser et garde chaque révision pour
toujours. Ils se publient en **GitHub Releases**, où ils sont téléchargeables
sans alourdir le clone.

## Ce que cette structure n'a pas changé

La réorganisation a déplacé le code, recâblé ses chemins et sorti ses
constantes ; elle n'a pas réécrit la logique métier. Trois scripts restent
gros et mériteraient d'être découpés :

- `scripts/quantize/pipeline_int8.py` (~580 lignes) fait office de
  bibliothèque pour `rebuild_classifier.py`, qui en importe sept symboles.
  Ses correctifs `Dequantizer`/`Quantizer` et sa construction de graphe ont
  vocation à descendre dans `mountain/aidge/` ;
- `scripts/pipeline/build_standalone_cpp.py` (~380 lignes) **génère** du C++
  par concaténation de chaînes, en lisant les scales int8 par expression
  régulière dans un `main.cpp` existant. Fragile : ces scales devraient être
  écrites dans un JSON par l'étape de quantification ;
- `scripts/detector/export_cpp.py` contenait 188 lignes de C++ dans une
  chaîne Python. Ce C++ est désormais un fichier à part
  (`cpp/detector_standalone/main.cpp`) — c'est le seul morceau de logique que
  la réorganisation a effectivement sorti de son script. Les constantes de
  seuil y restent dupliquées depuis `configs/detector.yaml`, faute de pouvoir
  les injecter sans mécanisme de génération.

Ces trois points sont le chantier suivant, et ils demandent de pouvoir
exécuter la chaîne pour vérifier qu'on ne casse rien.

Deux duplications subsistent aussi, par nature :

- **le post-traitement**, en Python et en C++. C'est voulu : le C++ est la
  cible, Python est l'oracle. Mais les seuils sont écrits en dur dans le C++
  au lieu de venir de `configs/detector.yaml`, faute de mécanisme
  d'injection. Une divergence silencieuse est donc possible — à surveiller en
  revue, et signalé dans `cpp/detector_standalone/README.md` ;
- **`MEAN`/`STD` dans `scripts/quantize/pipeline_int8.py`** et les deux outils
  de PTQ, qui les réexportent sous leur ancien nom depuis
  `mountain.preprocess`. L'alias évite de toucher aux ~580 lignes qui s'en
  servent, et `rebuild_classifier.py` les importe de là.
