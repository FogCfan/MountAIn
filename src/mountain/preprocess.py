"""Pré-traitement d'image, partagé entre toutes les étapes.

Ce module existe parce que le même bloc « resize + normalisation + NCHW »
était recopié à l'identique dans huit scripts, avec le risque qu'une copie
dérive des autres. Le pré-traitement de la calibration PTQ *doit* être
rigoureusement identique à celui de l'entraînement, sinon la quantification
s'étalonne sur une distribution qui n'est pas celle du modèle.

Deux conventions coexistent dans le projet, et c'est volontaire :

- **classifieur** : normalisation ImageNet (``mean``/``std``), tenseur NCHW ;
- **détecteur**   : simple division par 255, entrées dans [0, 1] et NCHW,
  contrainte de la chaîne d'export AIDGE.

Le classifieur MobileNetV2 destiné à la carte suit la convention du détecteur
(``classifier_unit_input``) : le SDK du porteur envoie au modèle des pixels
dans [0, 1], codés sur 7 bits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import config

#: Normalisation ImageNet utilisée par le classifieur (cf. configs/classifier.yaml).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_nchw(arr: np.ndarray) -> np.ndarray:
    """HWC -> NCHW contigu, avec la dimension de batch ajoutée."""
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])


def classifier_input(
    img: str | Path | Image.Image,
    size: int | None = None,
) -> np.ndarray:
    """Image -> tenseur ``(1, 3, size, size)`` normalisé ImageNet.

    ``size`` vaut par défaut ``input_size`` de ``configs/classifier.yaml``.
    C'est le pré-traitement de référence : entraînement, calibration PTQ et
    vérification doivent tous passer par ici.
    """
    if size is None:
        size = config.classifier()["input_size"]
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = (np.array(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return to_nchw(arr)


def detector_input(
    img: str | Path | Image.Image,
    size: int | None = None,
) -> np.ndarray:
    """Image -> tenseur ``(1, 3, size, size)`` dans [0, 1].

    Pas de normalisation ImageNet ici : la chaîne d'export AIDGE exige un ONNX
    dont les entrées sont dans [0, 1] et en NCHW.
    """
    if size is None:
        size = config.detector()["input_size"]
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return to_nchw(arr)


def square_crop_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    margin: float = 0.10,
) -> tuple[float, float, float, float]:
    """Carré de recadrage d'une imagette autour d'une boîte ``(x1, y1, x2, y2)`` (cf. REQ-013).

    Le carré a pour côté le plus grand côté de la boîte, agrandi de ``margin``
    de chaque bord : l'animal n'est pas déformé par le redimensionnement. Il
    est ramené dans l'image s'il en dépasse, et réduit au plus petit côté de
    l'image s'il est trop grand. C'est la seule géométrie de recadrage : le
    jeu de données, l'évaluation et le futur module ``crop`` de la carte
    doivent donner le même carré.
    """
    x1, y1, x2, y2 = box
    side = min(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin), width, height)
    left = min(max((x1 + x2) / 2.0 - side / 2.0, 0.0), width - side)
    top = min(max((y1 + y2) / 2.0 - side / 2.0, 0.0), height - side)
    return left, top, left + side, top + side


def board_geometry(width: int, height: int, size: int, largeur: int | None = None) -> tuple[int, int, int, int, float]:
    """Région de l'image ``width`` × ``height`` que voit la carte : ``(gauche, haut, largeur, hauteur, échelle)``.

    Entrée carrée (``largeur`` absent) : carré central, réduit à ``size``. Entrée ``size`` (hauteur) × ``largeur`` :
    plus grande région de même proportion, centrée (image 16:9 entière pour 512 × 288) ; ``échelle`` est le
    nombre de pixels de la vue par pixel de l'image.
    """
    if largeur is None:
        cote = min(width, height)
        return (width - cote) // 2, (height - cote) // 2, cote, cote, size / cote
    cw, ch = (width, round(width * size / largeur)) if width * size <= height * largeur else (round(height * largeur / size), height)
    return (width - cw) // 2, (height - ch) // 2, cw, ch, size / ch


def board_box(box: tuple[float, float, float, float], width: int, height: int, size: int,
              largeur: int | None = None) -> list[float] | None:
    """Boîte d'une image ``width`` × ``height`` dans le repère de ``board_view`` (carré central réduit à ``size``,
    ou région ``size`` × ``largeur``), bornée à la vue ; ``None`` si elle en sort pour plus de la moitié de sa
    surface."""
    gauche, haut, cw, ch, echelle = board_geometry(width, height, size, largeur)
    vw, vh = (size, size) if largeur is None else (largeur, size)
    x1, y1, x2, y2 = box
    visible = [min(max((x1 - gauche) * echelle, 0), vw), min(max((y1 - haut) * echelle, 0), vh),
               min(max((x2 - gauche) * echelle, 0), vw), min(max((y2 - haut) * echelle, 0), vh)]
    surface = (x2 - x1) * (y2 - y1) * echelle * echelle
    if (visible[2] - visible[0]) * (visible[3] - visible[1]) < 0.5 * surface:
        return None
    return visible


#: Côté du carré que le pilote de caméra du SDK découpe dans l'image du capteur (MT9M114 en 1280 × 720, RGB565).
CAMERA_SIDE = 720


def camera_resize(carre: np.ndarray, size: int) -> np.ndarray:
    """Réduction que fait le pilote de caméra du SDK, à partir du carré du capteur ; ``[size, size, 3]`` uint8.

    Reprend ``resize_image_RGB565`` (``image_processing.c`` du SDK) : pixels en RGB565 ramenés à 8 bits par
    recopie des bits de poids fort, puis interpolation bilinéaire en virgule fixe (14 bits) entre les quatre
    voisins, en partant d'un demi-pixel — sans filtre anti-repliement. Le passage du carré 8 bits au RGB565 par
    troncature est une hypothèse : c'est le capteur qui le fait, pas le pilote.
    """
    bits = 14
    hauteur, largeur, _ = carre.shape
    r, g, b = carre[..., 0] >> 3, carre[..., 1] >> 2, carre[..., 2] >> 3
    source = np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], axis=-1).astype(np.int64)

    def indices(cote):
        cumul = (1 << (bits - 1)) + ((cote << bits) // size) * np.arange(size, dtype=np.int64)
        bas = cumul >> bits
        return bas, np.minimum(bas + 1, cote - 1), cumul & ((1 << bits) - 1)

    x0, x1, fx = indices(largeur)
    y0, y1, fy = indices(hauteur)
    fx, fy, demi = fx[None, :, None], fy[:, None, None], 1 << (bits - 1)
    lignes = [((source[y][:, x0] * ((1 << bits) - fx) + source[y][:, x1] * fx + demi) >> bits) for y in (y0, y1)]
    return ((lignes[0] * ((1 << bits) - fy) + lignes[1] * fy + demi) >> bits).astype(np.uint8)


def board_view(img: str | Path | Image.Image, size: int, box: tuple[float, float, float, float] | None = None,
               camera: bool = False, largeur: int | None = None) -> tuple[np.ndarray, list[float] | None]:
    """Image telle que la carte la voit : carré central, réduit à ``size`` ; ``[size, size, 3]`` en uint8.

    La caméra de la carte livre directement une image carrée à la taille d'entrée du détecteur (cf. REQ-007).
    Avec ``box``, renvoie aussi cette boîte dans le repère de la vue (``board_box``), ou ``None`` si elle en sort
    pour plus de la moitié de sa surface.

    Par défaut la réduction est celle de Pillow, qui filtre : c'est la vue des évaluations et du rejeu d'images.
    Avec ``camera``, le carré est d'abord amené à la définition du capteur (``CAMERA_SIDE``), puis réduit comme le
    fait le pilote de caméra (``camera_resize``) : pour mesurer ce que coûte cette réduction sans filtre.
    """
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB")
    if largeur is not None:
        # Entrée non carrée : ``size`` est la hauteur ; ``[size, largeur, 3]`` (pas de mode caméra : à mesurer)
        gauche, haut, cw, ch, _ = board_geometry(img.width, img.height, size, largeur)
        vue = np.asarray(img.crop((gauche, haut, gauche + cw, haut + ch)).resize((largeur, size), Image.BILINEAR))
        return vue, (None if box is None else board_box(box, img.width, img.height, size, largeur))
    cote = min(img.size)
    gauche, haut = (img.width - cote) // 2, (img.height - cote) // 2
    carre = img.crop((gauche, haut, gauche + cote, haut + cote))
    if camera:
        vue = camera_resize(np.asarray(carre.resize((CAMERA_SIDE, CAMERA_SIDE), Image.BILINEAR)), size)
    else:
        vue = np.asarray(carre.resize((size, size), Image.BILINEAR))
    return vue, (None if box is None else board_box(box, img.width, img.height, size))


def unit_7bit(arr: np.ndarray) -> np.ndarray:
    """Valeurs dans [0, 1] arrondies comme sur la carte : ``round(x * 127) / 127``.

    Le runtime du SDK envoie au modèle ``code = round(pixel / 255 * 127)``,
    donc 128 niveaux par canal et non 256.
    """
    return np.round(arr * 127.0) / 127.0


def classifier_unit_input(img: str | Path | Image.Image, size: int) -> np.ndarray:
    """Imagette déjà recadrée -> tenseur ``(1, 3, size, size)`` dans [0, 1], sur 7 bits.

    Pré-traitement du classifieur MobileNetV2 : c'est ce que voit le modèle
    sur la carte, à l'interpolation de la caméra près.
    """
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB").resize((size, size), Image.BILINEAR)
    return to_nchw(unit_7bit(np.asarray(img, dtype=np.float32) / 255.0).astype(np.float32))


def classifier_crop_input(path: str | Path, box: tuple[float, float, float, float], size: int,
                          margin: float = 0.10) -> np.ndarray:
    """Image et boîte de l'animal -> tenseur ``(1, 3, size, size)`` que le classifieur MobileNetV2 reçoit.

    Enchaîne ``square_crop_box`` et ``classifier_unit_input``. L'évaluation du
    modèle flottant et celle du modèle int8 passent toutes deux par ici : elles
    portent sur exactement les mêmes entrées.
    """
    img = Image.open(path).convert("RGB")
    square = square_crop_box(box, img.width, img.height, margin)
    return classifier_unit_input(img.crop(tuple(round(v) for v in square)), size)
