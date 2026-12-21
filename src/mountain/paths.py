"""Chemins du projet — source unique de vérité.

Tout script doit passer par ce module plutôt que d'écrire un chemin relatif.
C'est ce qui permet de lancer n'importe quel script depuis n'importe quel
répertoire, et de déplacer un artefact sans aller corriger quinze fichiers.

Convention des trois familles de répertoires :

- ``models/``   artefacts de modèles (``.pt``, ``.onnx``) — non versionnés, à
                partager via GitHub Releases ;
- ``exports/``  sorties de ``aidge_export_cpp`` — intégralement régénérables,
                jamais versionnées ;
- ``artifacts/`` résultats de run (images annotées, tampons ``.bin``) — jetables.

Seuls ``configs/``, ``data/samples/``, ``src/``, ``scripts/``, ``cpp/``,
``tests/``, ``tools/``, ``docker/`` et ``docs/`` sont versionnés.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- racine


def _find_root() -> Path:
    """Racine du dépôt : ``$MOUNTAIN_ROOT`` sinon deux niveaux au-dessus d'ici.

    ``src/mountain/paths.py`` → ``src/mountain`` → ``src`` → racine.
    """
    env = os.environ.get("MOUNTAIN_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


ROOT = _find_root()


#: Racine des dossiers lourds non versionnés (modèles, exports, artefacts, datasets, dépôts tiers) :
#: la racine du dépôt. Nom conservé pour les scripts qui l'importent.
SHARED_ROOT = ROOT

# ------------------------------------------------------- dossiers globaux

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
MODELS = SHARED_ROOT / "models"
EXPORTS = SHARED_ROOT / "exports"
ARTIFACTS = SHARED_ROOT / "artifacts"
CPP = ROOT / "cpp"
SCRIPTS = ROOT / "scripts"
DOCS = ROOT / "docs"

# ------------------------------------------------------------ données

#: Images d'exemple versionnées, utilisées par les scripts de vérification.
SAMPLES = DATA / "samples"
#: Datasets de classification construits par ``scripts/classifier/build_dataset.py``.
DATASETS = SHARED_ROOT / "data" / "datasets"
#: Dataset des 5 espèces (ex-``dataset_wildlife/``), arborescence ``train/`` + ``val/``.
WILDLIFE_DATASET = DATASETS / "wildlife"

#: Jeux d'images iNaturalist sous licence libre, découpés par observateur
#: (``scripts/classifier/build_dataset_inat.py``) : un sous-dossier par liste d'espèces.
INAT_DATASETS = DATASETS / "inat"

#: Images de pièges photographiques annotées à la main, avec des images sans animal
#: (``scripts/detector/fetch_camera_traps.py``) : un sous-dossier par jeu.
CAMERA_TRAP_DATASETS = DATASETS / "camera_traps"

#: Image de référence 1 Mpx utilisée par presque tous les scripts de contrôle.
SAMPLE_IMAGE = SAMPLES / "test_wildlife_1mp.jpg"

# ------------------------------------------------------------ modèles

DETECTOR_DIR = MODELS / "detector"
CLASSIFIER_DIR = MODELS / "classifier"

#: Poids PyTorch MegaDetector v6 (YOLOv10-c), récupérés par ``fetch_weights.py``.
DETECTOR_PT = DETECTOR_DIR / "MDV6-yolov10-c.pt"
#: Export ONNX brut du détecteur, post-traitement YOLO inclus.
DETECTOR_ONNX = DETECTOR_DIR / "MDV6-yolov10-c.onnx"
#: Détecteur coupé avant le post-traitement DFL/Sigmoid (2 sorties Concat).
DETECTOR_ONNX_CUT = DETECTOR_DIR / "MDV6-yolov10-c_cut.onnx"
#: Version coupée *et* constant-foldée — c'est l'entrée de la quantification.
DETECTOR_ONNX_CUT_FOLDED = DETECTOR_DIR / "MDV6-yolov10-c_cut_folded.onnx"
#: Détecteur fine-tuné 640x640 produit par ``scripts/detector/finetune.py``.
DETECTOR_ONNX_TRAINED = DETECTOR_DIR / "detector_v6_trained_640.onnx"

#: Classifieur MobileNetV2 pour la carte : un sous-dossier par entraînement (``model.onnx``, ``classes.json``,
#: ``metrics.json``). Le ResNet-34 de ``CLASSIFIER_DIR`` reste le classifieur du pipeline hôte.
CLASSIFIER_MBV2_DIR = MODELS / "classifier_mobilenetv2"

#: Meilleur checkpoint PyTorch du classifieur d'espèces.
CLASSIFIER_PT = CLASSIFIER_DIR / "best_species_classifier.pt"
#: Classifieur exporté en ONNX fp32 (cf. REQ-027).
CLASSIFIER_ONNX = CLASSIFIER_DIR / "species_classifier.onnx"
#: Classifieur constant-foldé par ONNX Runtime, prêt pour Aidge.
CLASSIFIER_ONNX_FOLDED = CLASSIFIER_DIR / "species_classifier_folded.onnx"

# -------------------------------------------------- exports C++ générés

#: Export C++ fp32 du détecteur (``aidge_export_cpp``).
EXPORT_DETECTOR_FP32 = EXPORTS / "detector_fp32"
#: Export C++ int8 du détecteur, après PTQ.
EXPORT_DETECTOR_INT8 = EXPORTS / "detector_int8"
#: Export C++ fp32 du classifieur.
EXPORT_CLASSIFIER_FP32 = EXPORTS / "classifier_fp32"
#: Export C++ int8 du classifieur, après PTQ.
EXPORT_CLASSIFIER_INT8 = EXPORTS / "classifier_int8"

#: Pipeline C++ autonome assemblé par ``scripts/pipeline/build_standalone_cpp.py``.
#: Entièrement généré — le script efface ce dossier avant de le reconstruire.
#: C'est pour cela qu'il vit sous ``exports/`` et non sous ``cpp/``.
EXPORT_PIPELINE = EXPORTS / "wildlife_pipeline"
#: Sous-dossiers recopiés depuis les exports int8 des deux modèles.
PIPELINE_DETECTOR_DNN = EXPORT_PIPELINE / "detector_dnn"
PIPELINE_CLASSIFIER_DNN = EXPORT_PIPELINE / "classifier_dnn"

# ------------------------------------------------- carte et Ethos-U55

#: Dépôts tiers clonés à côté du code, non versionnés.
EXTERNAL = SHARED_ROOT / "external"
#: Kit d'évaluation ML d'Alif (TFLM, Vela, exemples caméra et LCD), utilisé par
#: ``scripts/board/build_img_class.sh``.
MLEK = EXTERNAL / "alif_ml-embedded-evaluation-kit"
#: Configuration Vela des cœurs de l'Ensemble E7, fournie par le kit.
VELA_INI = MLEK / "scripts" / "vela" / "ensemble_vela.ini"
#: Exports Aidge -> TOSA -> Vela pour l'Ethos-U55 (``scripts/npu/``), un
#: sous-dossier par modèle.
EXPORT_NPU = EXPORTS / "npu"
#: Estimations Vela et rapports par couche produits par ``tools/u55/``.
U55_PROFILE = ARTIFACTS / "u55_profile"
#: Poids publics servant de substitut pour le profilage (YOLOv10n).
PRETRAINED_DIR = MODELS / "pretrained"

# ------------------------------------------------------------ sources C++

#: Harnais C++ du détecteur seul (pré-traitement, décodage DFL, NMS).
CPP_DETECTOR_HARNESS = CPP / "detector_standalone" / "main.cpp"
#: Instantané de référence de la sortie du générateur de pipeline.
CPP_PIPELINE_REFERENCE = CPP / "wildlife_pipeline"
# Décodeur YOLOv10 du M55 (C++ pur) et son build hôte, comparé à mountain.yolov10_decode
CPP_YOLOV10_DECODE = CPP / "yolov10_decode"
HOST_YOLOV10_DECODE_BUILD = ROOT / "build" / "host_yolov10_decode"
# Recadrage de l'imagette sur le M55 (C++ pur) et son build hôte, comparé à mountain.crop
CPP_CROP = CPP / "crop"
HOST_CROP_BUILD = ROOT / "build" / "host_crop"
# Vote de l'espèce sur plusieurs images (C++ pur) et son build hôte, comparé à mountain.vote
CPP_VOTE = CPP / "vote"
HOST_VOTE_BUILD = ROOT / "build" / "host_vote"
#: Décodeur JPEG en en-tête unique, source canonique.
STB_HEADER = CPP / "third_party" / "stb" / "stb_image.h"

# ------------------------------------------------------- configuration

#: Noms des classes du classifieur, dans l'ordre des logits.
CLASS_NAMES = CONFIGS / "classes.json"
DETECTOR_CONFIG = CONFIGS / "detector.yaml"
CLASSIFIER_CONFIG = CONFIGS / "classifier.yaml"
#: Classifieur MobileNetV2 destiné à la carte : jeu de données, entraînement, budgets.
CLASSIFIER_MBV2_CONFIG = CONFIGS / "classifier_mobilenetv2.yaml"
QUANTIZATION_CONFIG = CONFIGS / "quantization.yaml"
#: Ports série, débits et référence du composant de la carte cible.
BOARD_CONFIG = CONFIGS / "board.yaml"


# ---------------------------------------------------------------- utils


def detector_onnx_npu(size: int | tuple[int, int], floor: float = 0.0) -> Path:
    """ONNX du détecteur officiel aux six sorties brutes, pour l'export vers le NPU à la taille donnée.

    ``floor`` : plancher des logits de classe (``mountain.yolov10.RawOutputs``), noté dans le nom du fichier.
    """
    suffixe = f"_plancher{floor:g}" if floor else ""
    nom = size if isinstance(size, int) else f"{size[1]}x{size[0]}"   # (hauteur, largeur) -> « 512x288 »
    return DETECTOR_DIR / f"MDV6-yolov10-c_brut_{nom}{suffixe}.onnx"


def artifact(name: str) -> Path:
    """Chemin d'un fichier de sortie jetable, en garantissant le dossier.

    À utiliser pour toute image annotée ou tout tampon ``.bin`` intermédiaire :
    ``artifacts/`` est entièrement ignoré par git.
    """
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS / name


def ensure_dirs() -> None:
    """Crée les dossiers de sortie absents. Idempotent."""
    for d in (
        DATASETS,
        DETECTOR_DIR,
        CLASSIFIER_DIR,
        EXPORTS,
        ARTIFACTS,
    ):
        d.mkdir(parents=True, exist_ok=True)
