"""Recadrage de l'imagette d'un animal tel que le fait la carte, en NumPy seul (cf. REQ-013).

C'est la référence du module C++ ``cpp/crop/``, comparé à celle-ci octet pour octet par
``tests/check_crop_cpp.py``. Deux étapes :

1. ``square_rect`` : le carré de ``mountain.preprocess.square_crop_box`` (la géométrie du jeu de données et de
   l'entraînement), arrondi au pixel ;
2. ``resize_bilinear`` : ce carré rééchantillonné à la taille d'entrée du classifieur, en bilinéaire, centres de
   pixels alignés, sans filtre anti-repliement, en arithmétique entière (poids sur 8 bits).

Écart avec ``mountain.preprocess.classifier_crop_input``, qui sert à l'entraînement et à l'évaluation du
classifieur seul : celui-ci réduit avec le filtre de Pillow. Sur la carte, le carré est le même, mais la
réduction est sans filtre (l'entraînement tire l'un ou l'autre au hasard).
Module sans ``torch`` ni Pillow, importable dans l'image Aidge.
"""

from __future__ import annotations

import numpy as np

from .preprocess import square_crop_box

FRACTION_BITS = 8  # poids d'interpolation sur 8 bits, comme cpp/crop/crop.cpp


def square_rect(box, width: int, height: int, margin: float) -> tuple[int, int, int, int] | None:
    """Carré de recadrage ``(left, top, right, bottom)`` en pixels entiers, ou ``None`` si la boîte est vide ou non finie.

    La boîte et la marge sont d'abord ramenées en simple précision : sur la carte, ce sont des ``float``.
    Colonnes ``[left, right[``, lignes ``[top, bottom[`` ; largeur et hauteur peuvent différer d'un pixel.
    """
    x1, y1, x2, y2 = (float(np.float32(v)) for v in box)
    if width <= 0 or height <= 0 or not all(np.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    marge = float(np.float32(margin))
    if not min(max(x2 - x1, y2 - y1) * (1.0 + 2.0 * marge), width, height) > 0.0:
        return None
    left, top, right, bottom = (round(v) for v in square_crop_box((x1, y1, x2, y2), width, height, marge))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _positions(n: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pour chaque pixel de sortie : indice du pixel source de gauche, de droite, et poids du second sur 256."""
    numerateur = (2 * np.arange(size, dtype=np.int64) + 1) * n - size  # position × 2 × size
    position = np.clip((np.maximum(numerateur, 0) << FRACTION_BITS) // (2 * size), 0, (n - 1) << FRACTION_BITS)
    premier = position >> FRACTION_BITS
    return premier, np.minimum(premier + 1, n - 1), position & ((1 << FRACTION_BITS) - 1)


def resize_bilinear(image: np.ndarray, rect: tuple[int, int, int, int], size: int) -> np.ndarray:
    """``rect`` de ``image`` (``[H, W, 3]``, uint8) rééchantillonné en ``[size, size, 3]``, uint8."""
    left, top, right, bottom = rect
    source = np.asarray(image)[top:bottom, left:right].astype(np.int64)
    y0, y1, fy = _positions(bottom - top, size)
    x0, x1, fx = _positions(right - left, size)
    un = 1 << FRACTION_BITS
    fx = fx[None, :, None]
    fy = fy[:, None, None]
    haut = source[y0][:, x0] * (un - fx) + source[y0][:, x1] * fx
    bas = source[y1][:, x0] * (un - fx) + source[y1][:, x1] * fx
    return ((haut * (un - fy) + bas * fy + (1 << (2 * FRACTION_BITS - 1))) >> (2 * FRACTION_BITS)).astype(np.uint8)


def crop(image: np.ndarray, box, size: int, margin: float) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Imagette ``[size, size, 3]`` de la boîte ``(x1, y1, x2, y2)`` et son carré, ou ``None`` si la boîte est vide."""
    hauteur, largeur = np.asarray(image).shape[:2]
    rect = square_rect(box, largeur, hauteur, margin)
    if rect is None:
        return None
    return resize_bilinear(image, rect, size), rect
