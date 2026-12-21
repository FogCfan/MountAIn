"""Augmentation « piège photo » du classifieur : nuit, infrarouge, flou, bruit (cf. REQ-014, REQ-031).

Appliquée à l'imagette de l'élève seulement (tenseur 3×H×W dans [0, 1]), jamais au test. Désactivée par défaut :
``--terrain P`` de ``scripts/classifier/train_mobilenetv2.py`` donne la probabilité de dégrader une imagette.
Une imagette dégradée subit au moins une des quatre dégradations, chacune tirée au hasard.
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F

_LUMA = (0.299, 0.587, 0.114)


def niveaux_de_gris(x: torch.Tensor, teinte_ir: bool = False) -> torch.Tensor:
    """Luminance recopiée sur les trois canaux (vision IR) ; ``teinte_ir`` ajoute une légère dominante chaude."""
    y = sum(c * x[i] for i, c in enumerate(_LUMA))[None]
    y = y.expand(3, -1, -1)
    return y * torch.tensor([1.0, 0.95, 0.9]).view(3, 1, 1) if teinte_ir else y.clone()


def flou_gaussien(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Flou gaussien séparable (bougé, mise au point, brume)."""
    rayon = max(1, int(3 * sigma + 0.5))
    t = torch.arange(-rayon, rayon + 1, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[0]
    y = F.conv2d(F.pad(x[None], (rayon, rayon, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    y = F.conv2d(F.pad(y, (0, 0, rayon, rayon), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return y[0]


def bruit(x: torch.Tensor, ecart: float, gris: bool = False) -> torch.Tensor:
    """Bruit gaussien du capteur à faible lumière ; ``gris`` : le même bruit sur les trois canaux."""
    n = torch.randn(1 if gris else 3, *x.shape[1:]) * ecart
    return x + n


def faible_contraste(x: torch.Tensor, facteur: float, luminosite: float) -> torch.Tensor:
    """Contraste réduit autour de la moyenne, luminosité décalée (nuit, contre-jour, éclairage IR)."""
    m = x.mean()
    return (x - m) * facteur + m * luminosite


def degrader_terrain(x: torch.Tensor, rng: random.Random | None = None) -> torch.Tensor:
    """Applique au moins une des quatre dégradations ; rend un tenseur dans [0, 1]."""
    r = rng or random
    choix = [r.random() < 0.5 for _ in range(4)]
    if not any(choix):
        choix[r.randrange(4)] = True
    gris, flou, bruite, contraste = choix
    if gris:
        x = niveaux_de_gris(x, teinte_ir=r.random() < 0.3)
    if flou:
        x = flou_gaussien(x, r.uniform(0.5, 2.0))
    if contraste:
        x = faible_contraste(x, r.uniform(0.3, 0.8), r.uniform(0.4, 1.0))
    if bruite:
        x = bruit(x, r.uniform(0.02, 0.10), gris=gris)
    return x.clamp(0.0, 1.0)
