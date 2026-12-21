"""Vérification rapide d'un état du dépôt, sans carte ni modèle : celle à lancer avant chaque fusion.

1. ``pytest`` sur les tests unitaires (``tests/test_*.py``) ;
2. les contrôles de parité C++ hôte contre la référence Python qui ne demandent aucun modèle : décodeur YOLOv10,
   recadrage, vote (``make check-decoder check-crop check-vote``) ;
3. ``python -m compileall`` sur ``src/``, ``scripts/`` et ``tests/`` (une faute de syntaxe dans un script de la carte
   ne se voit sinon qu'au moment de mesurer).

Le ``mountain`` importé est celui de ce dossier (``PYTHONPATH=src`` en tête), même si l'interpréteur est celui du
dépôt principal : on vérifie bien le code fusionné.

    <python du venv> scripts/dev/verifier.py [--rapide]      # --rapide : pytest seul
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
CONTROLES = ["tests/check_yolov10_decode_cpp.py", "tests/check_crop_cpp.py", "tests/check_vote_cpp.py",
             "tests/check_mailbox_cpp.py", "tests/check_augment_terrain.py"]


def lancer(titre: str, cmd: list[str], env: dict) -> bool:
    debut = time.time()
    r = subprocess.run(cmd, cwd=RACINE, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    ok = r.returncode == 0
    print(f"{'OK   ' if ok else 'ÉCHEC'} {titre} ({time.time() - debut:.0f} s)", flush=True)
    if not ok:
        sortie = (r.stdout + r.stderr).strip().splitlines()
        print("\n".join("    " + l for l in sortie[-40:]), flush=True)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true", help="pytest seul")
    args = ap.parse_args()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join([str(RACINE / "src"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    py = sys.executable
    resultats = [lancer("pytest", [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], env)]
    if not args.rapide:
        resultats.append(lancer("compileall", [py, "-m", "compileall", "-q", "src", "scripts", "tests", "tools"], env))
        for c in CONTROLES:
            resultats.append(lancer(Path(c).stem, [py, c], env))
    print("VÉRIFICATION :", "verte" if all(resultats) else "ROUGE", f"({sum(resultats)}/{len(resultats)})")
    return 0 if all(resultats) else 1


if __name__ == "__main__":
    sys.exit(main())
