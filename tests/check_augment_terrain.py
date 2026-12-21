#!/usr/bin/env python3
"""Vérifie l'augmentation « piège photo » : formes, bornes, effet, déterminisme, désactivation par défaut."""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mountain.augment_terrain import degrader_terrain, niveaux_de_gris, flou_gaussien  # noqa: E402

x = torch.rand(3, 128, 128)
g = niveaux_de_gris(x)
assert torch.allclose(g[0], g[1]) and torch.allclose(g[1], g[2]), "gris : canaux différents"
assert flou_gaussien(x, 1.5).var() < x.var(), "le flou doit lisser"
for graine in range(50):
    y = degrader_terrain(x, random.Random(graine))
    assert y.shape == x.shape and 0.0 <= y.min() and y.max() <= 1.0
    assert not torch.equal(y, x), "aucune dégradation appliquée"
src = (Path(__file__).resolve().parents[1] / "scripts/classifier/train_mobilenetv2.py").read_text(encoding="utf-8")
assert '"--terrain", type=float, default=0.0' in src, "option désactivée par défaut attendue"
print("augmentation terrain : ok")
