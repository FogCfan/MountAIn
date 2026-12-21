"""Vote de l'espèce sur plusieurs images, piste par piste, tel que le fait la carte (cf. REQ-014, REQ-015).

C'est la référence du module C++ ``cpp/vote/``, comparé à celle-ci octet pour octet par
``tests/check_vote_cpp.py``. Le classifieur rend, pour chaque animal détecté, un code int8 par espèce ; d'une
image à la suivante ces codes bougent et l'espèce affichée peut clignoter. Ici :

1. les boîtes d'images successives sont appariées par IoU en pistes (``MAX_TRACKS`` au plus) ;
2. chaque piste cumule les codes de ses détections, avec un facteur d'oubli ``keep``/256 ;
3. l'espèce votée est celle du plus grand cumul.

Pour donner exactement l'état de la carte :

- le cumul est en entiers, et ses divisions sont tronquées vers zéro comme en C++ (``//`` arrondit vers −∞ :
  ``-7 * 192 // 256`` vaut −6, la carte trouve −5) ;
- l'IoU est calculé en ``np.float32``, une opération à la fois et dans l'ordre de ``cpp/vote/vote.cpp`` : chaque
  résultat intermédiaire est arrondi en simple précision, comme sur la carte. Un calcul en flottants Python
  (double précision) donnerait un autre arrondi, donc parfois un autre appariement près du seuil.

Module en NumPy seul, importable dans l'image Aidge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

MAX_TRACKS = 8  # kMaxTracks de cpp/vote/vote.hpp
MAX_CLASSES = 16  # kMaxClasses
FRAME_WEIGHT = 256  # poids d'une image dans le cumul ; ``keep`` est exprimé sur la même base


@dataclass
class Config:
    """Réglages du vote, mêmes champs et mêmes valeurs par défaut que ``vote::Config``."""

    iou_min: float = 0.3  # IoU minimal entre la boîte d'une piste et celle d'une détection pour les apparier
    max_age: int = 3  # une piste restée plus de max_age images sans détection est abandonnée
    keep: int = 192  # facteur d'oubli du cumul, en 1/256, à chaque image appariée ; entre 0 et 256


class Vote(NamedTuple):
    """Vote d'une détection."""

    track: int  # indice de sa piste, ou -1 si elle n'en a pas (toutes les pistes prises)
    species: int  # indice du plus grand cumul ; à égalité, le premier
    margin: int  # écart moyen entre les deux premières classes, en codes int8, tronqué ; 0 s'il n'y a qu'une classe
    weight: int  # poids de la piste (256 pour une détection sans piste)


class State:
    """Les ``MAX_TRACKS`` pistes, un tableau par champ de ``vote::Track``. Une piste inactive est à zéro."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        """Aucune piste active."""
        self.active = np.zeros(MAX_TRACKS, dtype=bool)
        self.box = np.zeros((MAX_TRACKS, 4), dtype=np.float32)  # x1, y1, x2, y2 de la dernière détection
        self.sum = np.zeros((MAX_TRACKS, MAX_CLASSES), dtype=np.int32)  # cumul pondéré des codes, par classe
        self.weight = np.zeros(MAX_TRACKS, dtype=np.int32)  # cumul des poids, 256 par image
        self.age = np.zeros(MAX_TRACKS, dtype=np.int32)  # images écoulées depuis le dernier appariement
        self.hits = np.zeros(MAX_TRACKS, dtype=np.int32)  # nombre d'appariements

    def copy(self) -> State:
        copie = State()
        for champ in ("active", "box", "sum", "weight", "age", "hits"):
            setattr(copie, champ, getattr(self, champ).copy())
        return copie

    def _effacer(self, piste: int) -> None:
        for champ in ("active", "box", "sum", "weight", "age", "hits"):
            getattr(self, champ)[piste] = 0


def _tronquer(numerateur: int, diviseur: int) -> int:
    """Quotient entier tronqué vers zéro : la division du C++."""
    quotient = abs(numerateur) // abs(diviseur)
    return quotient if (numerateur < 0) == (diviseur < 0) else -quotient


def iou(a, b) -> np.float32:
    """IoU de deux boîtes ``(x1, y1, x2, y2)`` en simple précision ; 0 si l'intersection ou l'union est vide.

    Chaque opération porte sur des ``np.float32`` et rend un ``np.float32`` : mêmes arrondis que ``vote::iou``.
    """
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    zero = np.float32(0.0)
    with np.errstate(all="ignore"):  # boîtes immenses ou non finies : même résultat que la carte, sans avertissement
        ix1 = a[0] if a[0] > b[0] else b[0]
        iy1 = a[1] if a[1] > b[1] else b[1]
        ix2 = a[2] if a[2] < b[2] else b[2]
        iy2 = a[3] if a[3] < b[3] else b[3]
        iw = ix2 - ix1
        ih = iy2 - iy1
        if not iw > zero or not ih > zero:  # boîtes disjointes, ou l'une vide ou à l'envers
            return zero
        inter = iw * ih
        aire_a = (a[2] - a[0]) * (a[3] - a[1])
        aire_b = (b[2] - b[0]) * (b[3] - b[1])
        somme = aire_a + aire_b
        union = somme - inter
        if not union > zero:
            return zero
        return inter / union


def _emplacement_libre(state: State, prises: list[bool]) -> int:
    """Emplacement d'une nouvelle piste : le premier inactif ; à défaut, la piste pas encore prise dans cette image
    de plus grand ``age`` (à égalité : plus petit ``hits``, puis plus petit indice) ; -1 si toutes sont prises."""
    for piste in range(MAX_TRACKS):
        if not state.active[piste]:
            return piste
    choix = -1
    for piste in range(MAX_TRACKS):
        if prises[piste]:
            continue
        if (choix < 0 or state.age[piste] > state.age[choix]
                or (state.age[piste] == state.age[choix] and state.hits[piste] < state.hits[choix])):
            choix = piste
    return choix


def _depouiller(piste: int, cumul, poids: int) -> Vote:
    """Vote d'un cumul : la classe du plus grand (à égalité, la première) et son écart moyen à la deuxième."""
    cumul = [int(v) for v in cumul]
    espece = max(range(len(cumul)), key=lambda c: (cumul[c], -c))
    marge = 0
    if len(cumul) > 1:
        deuxieme = max(v for c, v in enumerate(cumul) if c != espece)
        marge = _tronquer((cumul[espece] - deuxieme) * FRAME_WEIGHT, poids)
    return Vote(piste, espece, marge, poids)


def update(state: State, config: Config, boxes, codes) -> list[Vote]:
    """Une image : met ``state`` à jour et rend le vote de chaque détection.

    ``boxes`` : ``[n, 4]``, boîtes ``(x1, y1, x2, y2)`` en pixels, dans l'ordre du détecteur (score décroissant).
    ``codes`` : ``[n, classes]``, sorties int8 du classifieur, ``classes`` entre 1 et ``MAX_CLASSES`` et le même
    d'une image à l'autre. ``n`` peut valoir 0 (image sans animal) : les pistes vieillissent.

    1. Chaque détection prend, parmi les pistes actives pas encore prises dans cette image, celle de plus grand
       IoU avec sa boîte, si cet IoU atteint ``iou_min`` (à égalité : la piste de plus petit indice). Le cumul de
       la piste devient ``sum * keep / 256 + codes`` et son poids ``weight * keep / 256 + 256``, divisions
       tronquées vers zéro ; sa boîte devient celle de la détection.
    2. Sinon, elle ouvre une piste dans le premier emplacement inactif ; à défaut, à la place de la piste pas
       encore prise dans cette image de plus grand ``age`` (à égalité : plus petit ``hits``, puis plus petit
       indice). Une piste ouverte dans cette image est prise. Si toutes les pistes sont prises, la détection n'a
       pas de piste (``track = -1``) et son vote est celui de ses seuls codes.
    3. Les pistes actives restées sans détection vieillissent d'une image, et sont abandonnées (remises à zéro)
       au-delà de ``max_age``.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    brut = np.asarray(codes)
    if len(boxes) == 0:
        brut = np.zeros((0, 1), dtype=np.int8)
    if brut.ndim != 2 or len(brut) != len(boxes) or not 1 <= brut.shape[1] <= MAX_CLASSES:
        raise ValueError(f"codes de forme {brut.shape} : il faut [{len(boxes)}, classes], de 1 à {MAX_CLASSES} classes")
    codes = brut.astype(np.int8)
    if not np.array_equal(codes, brut):
        raise ValueError("les codes du classifieur doivent tenir sur un int8")
    classes = codes.shape[1]
    seuil, garde = np.float32(config.iou_min), int(config.keep)

    prises = [False] * MAX_TRACKS  # pistes appariées ou ouvertes dans cette image
    votes = []
    for boite, code in zip(boxes, codes):
        piste, meilleur = -1, np.float32(0.0)
        for candidate in range(MAX_TRACKS):
            if not state.active[candidate] or prises[candidate]:
                continue
            recouvrement = iou(state.box[candidate], boite)
            if recouvrement >= seuil and (piste < 0 or recouvrement > meilleur):
                piste, meilleur = candidate, recouvrement
        if piste >= 0:
            for c in range(classes):
                state.sum[piste, c] = _tronquer(int(state.sum[piste, c]) * garde, FRAME_WEIGHT) + int(code[c])
            state.weight[piste] = _tronquer(int(state.weight[piste]) * garde, FRAME_WEIGHT) + FRAME_WEIGHT
            state.age[piste] = 0
            state.hits[piste] += 1
        else:
            piste = _emplacement_libre(state, prises)
            if piste >= 0:
                state._effacer(piste)
                state.active[piste] = True
                state.sum[piste, :classes] = code
                state.weight[piste] = FRAME_WEIGHT
                state.hits[piste] = 1
        if piste >= 0:
            state.box[piste] = boite
            prises[piste] = True
            votes.append(_depouiller(piste, state.sum[piste, :classes], int(state.weight[piste])))
        else:
            votes.append(_depouiller(-1, code, FRAME_WEIGHT))
    for piste in range(MAX_TRACKS):
        if not state.active[piste] or prises[piste]:
            continue
        state.age[piste] += 1
        if state.age[piste] > config.max_age:
            state._effacer(piste)
    return votes
