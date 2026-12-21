#!/usr/bin/env python3
"""Prépare une image pour le mode démo (-DDUAL_DEMO, format JPEG) : image carrée de
512 × 512 (recadrage centré ou bandes noires), JPEG de base (non progressif) de qualité 85, ≤ 60 Kio (sinon la qualité
baisse par pas de 5 jusqu'à 30). Le redimensionnement est fait ICI : le HP refuse toute autre taille.

    python scripts/board/demo_preparer.py artifacts/demo/images/*.jpg --sortie artifacts/demo/jpeg512 [--mode recadrer|bandes]

Utilisable comme module (injection) : `from demo_preparer import preparer` ; `preparer(chemin) -> (octets, qualite)`.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image

COTE = 512
QUALITE = 85
MAX_OCTETS = 60 * 1024
QUALITE_MIN = 30


def carre(im: Image.Image, mode: str = "bandes", cote: int = COTE) -> Image.Image:
    """Image RGB cote × cote : `recadrer` = carré central redimensionné, `bandes` = image entière, bandes noires."""
    im = im.convert("RGB")
    w, h = im.size
    if mode == "recadrer":
        c = min(w, h)
        im = im.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c))
        return im.resize((cote, cote), Image.LANCZOS)
    if mode != "bandes":
        raise ValueError(f"mode inconnu : {mode}")
    f = cote / max(w, h)
    nw, nh = max(1, round(w * f)), max(1, round(h * f))
    im = im.resize((nw, nh), Image.LANCZOS)
    fond = Image.new("RGB", (cote, cote), (0, 0, 0))
    fond.paste(im, ((cote - nw) // 2, (cote - nh) // 2))
    return fond


def encoder(im: Image.Image, qualite: int = QUALITE, max_octets: int = MAX_OCTETS) -> tuple[bytes, int]:
    """JPEG de base ; baisse la qualité par pas de 5 tant que la taille dépasse `max_octets`."""
    q = qualite
    while True:
        b = io.BytesIO()
        im.save(b, "JPEG", quality=q, progressive=False, optimize=False)
        if b.tell() <= max_octets or q <= QUALITE_MIN:
            return b.getvalue(), q
        q -= 5


def preparer(chemin: str | Path, mode: str = "bandes", qualite: int = QUALITE, max_octets: int = MAX_OCTETS) -> tuple[bytes, int]:
    with Image.open(chemin) as im:
        return encoder(carre(im, mode), qualite, max_octets)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", nargs="+")
    ap.add_argument("--sortie", required=True, help="dossier des JPEG 512 × 512")
    ap.add_argument("--mode", choices=("recadrer", "bandes"), default="bandes")
    ap.add_argument("--qualite", type=int, default=QUALITE)
    ap.add_argument("--max-octets", type=int, default=MAX_OCTETS)
    a = ap.parse_args()
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    for chemin in a.images:
        octets, q = preparer(chemin, a.mode, a.qualite, a.max_octets)
        dest = sortie / (Path(chemin).stem + ".jpg")
        dest.write_bytes(octets)
        print(f"{dest} : {len(octets)} o, qualité {q}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
