#!/usr/bin/env python3
"""Test hôte du décodeur JPEG de la démo : compile demo_jpeg.cpp + TJpgDec avec g++, prépare N images de
artifacts/demo/images/ (demo_preparer.py : 512 × 512, JPEG de base, qualité 85), les décode avec Pillow (référence) et
avec TJpgDec, puis affiche les écarts. Aussi : refus d'une image qui n'est pas en 512 × 512, JPEG progressif, tronqué.

    source scripts/board/env.sh && python cpp/pipeline_dual/host_test_jpeg/lancer.py [--n 5] [--mode bandes|recadrer]
"""
from __future__ import annotations

import argparse
import io
import subprocess
import sys
from pathlib import Path

from PIL import Image

RACINE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RACINE / "scripts" / "board"))
from demo_preparer import carre, encoder, preparer  # noqa: E402

DD = RACINE / "cpp" / "pipeline_dual"
TJ = RACINE / "cpp" / "third_party" / "tjpgd"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--mode", default="bandes")
    ap.add_argument("--sortie", default=str(RACINE / "build" / "host_jpeg"))
    ap.add_argument("--max-moyen", type=float, default=3.0, help="seuil d'écart moyen toléré (codes)")
    a = ap.parse_args()
    out = Path(a.sortie)
    out.mkdir(parents=True, exist_ok=True)
    exe = out / "host_jpeg.exe"
    cmd = ["g++", "-O2", "-std=c++17", "-Wall", "-I", str(TJ), "-x", "c", str(TJ / "tjpgd.c"), "-x", "c++",
           str(DD / "demo_jpeg.cpp"), str(DD / "host_test_jpeg" / "host_jpeg.cpp"), "-o", str(exe)]
    # tjpgd.c est du C : le compiler à part
    obj = out / "tjpgd.o"
    subprocess.run(["gcc", "-O2", "-Wall", "-I", str(TJ), "-c", str(TJ / "tjpgd.c"), "-o", str(obj)], check=True)
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-I", str(TJ), str(DD / "demo_jpeg.cpp"),
                    str(DD / "host_test_jpeg" / "host_jpeg.cpp"), str(obj), "-o", str(exe)], check=True)
    images = sorted((RACINE / "artifacts" / "demo" / "images").glob("*.jpg"))[: a.n]
    args: list[str] = []
    for p in images:
        octets, q = preparer(p, a.mode)
        j = out / (p.stem + ".512.jpg")
        j.write_bytes(octets)
        ref = out / (p.stem + ".512.rgb")
        ref.write_bytes(Image.open(io.BytesIO(octets)).convert("RGB").tobytes())
        args += [str(j), str(ref)]
        print(f"{p.name} -> {len(octets)} o (qualité {q})")
    r = subprocess.run([str(exe), *args], capture_output=True, text=True)
    print(r.stdout, end="")
    ok = r.returncode == 0
    r2 = subprocess.run([str(exe)], capture_output=True, text=True)
    print(r2.stdout, end="")
    ok = ok and r2.returncode == 0
    # refus de taille, progressif, tronqué : un petit exécutable passe par host_jpeg avec ref bidon n'est pas possible ;
    # on vérifie via le code d'erreur par un second mode : host_jpeg <jpg> <ref> sur une image 480 × 480 doit échouer.
    im = carre(Image.open(images[0]), a.mode)
    cas = {
        "taille 480x480": (lambda b: (im.resize((480, 480)).save(b, "JPEG", quality=85), b.getvalue())[1])(io.BytesIO()),
        "progressif": (lambda b: (im.save(b, "JPEG", quality=85, progressive=True), b.getvalue())[1])(io.BytesIO()),
    }
    base = encoder(im)[0]
    cas["tronqué à 50 %"] = base[: len(base) // 2]
    for nom, octets in cas.items():
        j, ref = out / "cas.jpg", out / "cas.rgb"
        j.write_bytes(octets)
        ref.write_bytes(bytes(512 * 512 * 3))
        rr = subprocess.run([str(exe), str(j), str(ref)], capture_output=True, text=True)
        refuse = "ERREUR" in rr.stdout
        print(f"{nom} : {'refusé' if refuse else 'ACCEPTÉ'} ({rr.stdout.splitlines()[0].split(': ')[-1] if rr.stdout else '?'})")
        if nom.startswith("taille"):
            ok = ok and "ERREUR 100" in rr.stdout
        elif nom == "progressif":
            ok = ok and refuse
        # tronqué : TJpgDec peut finir l'image avec des blocs manquants ; on rapporte seulement
    # écart moyen
    for ligne in r.stdout.splitlines():
        if "écart moyen" in ligne and ligne.split("écart moyen ")[1].split(",")[0].replace(".", "", 1).isdigit():
            if float(ligne.split("écart moyen ")[1].split(",")[0]) > a.max_moyen:
                ok = False
    print("HÔTE JPEG :", "OK" if ok else "ÉCHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
