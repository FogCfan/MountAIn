"""Remplacé : r2_reset_he.py fait désormais la mesure détaillée (plateforme / modèle / republication) grâce aux repères
du HE (he_boot, he_ready_boot). Même arguments : `python scripts/board/r2_reset_he.py --axf <hp_selftest.axf> --n 10 --sortie <json>`."""
import runpy
import sys
from pathlib import Path

sys.exit(runpy.run_path(str(Path(__file__).with_name("r2_reset_he.py")), run_name="__main__") or 0)
