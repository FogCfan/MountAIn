"""Annexe « Qualité », E1 : résume les JSON de eval_camera_traps.py (int8 TOSA, 512 contre 640) et les enregistre
par `mesures.py ajouter --etiquette PC`. Option --essai : affiche sans enregistrer.

Usage : python scripts/detector/qualite_e1_mesures.py <préfixe> [--essai]
Tailles d'animaux : classes de la référence 416 (par_seuil_ref416), mêmes boîtes pour tous les détecteurs.
Lit <préfixe>-512.json et <préfixe>-640.json (+ <préfixe>-544.json s'il existe)."""
import json
import subprocess
import sys
from pathlib import Path

CLES = {"toutes": "glob", "24 <= cote < 48 px": "24_48"}


def resume(chemin: Path, nom: str) -> dict:
    r = json.loads(chemin.read_text(encoding="utf-8"))
    m = {f"{nom}_images": r["images"]}
    for seuil, s in r["par_seuil_ref416"].items():
        t = seuil.replace("0.", "")
        for cle, court in CLES.items():
            c = s["rappel"][cle]
            m[f"{nom}_s{t}_{court}"] = f'{c["retrouvees"]}/{c["boites"]}'
        v = s["images_sans_animal"]
        m[f"{nom}_s{t}_vides"] = f'{v["avec_un_animal_detecte"]}/{v["images"]}'
    return m


def main() -> int:
    prefixe, essai = sys.argv[1], "--essai" in sys.argv
    metriques = {}
    for t in ("512", "544", "640"):
        f = Path(f"{prefixe}-{t}.json")
        if f.exists():
            metriques.update(resume(f, f"int8_{t}"))
    for k, v in metriques.items():
        print(f"{k} = {v}")
    if essai:
        return 0
    cmd = [sys.executable, "scripts/bench/mesures.py", "ajouter", "--sujet", "qualite-e1-int8-640-512",
           "--etiquette", "PC", "--titre",
           "Int8 TOSA 640 contre 512, Missouri 1006, réduction caméra, seuils 0,25 et 0,15 (E1, annexe Qualité)",
           "--commande", "bash scripts/detector/qualite_e1.sh"]
    for k, v in metriques.items():
        cmd += ["--m", f"{k}={v}"]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
