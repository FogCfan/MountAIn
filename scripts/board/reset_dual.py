"""Reset des deux cœurs du bi-cœur par la J-Link, sous le verrou de la carte. Ne flashe rien.

    source scripts/board/env.sh
    python scripts/board/reset_dual.py                 # séquence propre : HE puis HP
    python scripts/board/reset_dual.py --mode he-seul  # cas défavorable : HE redémarré seul, puis (après --pause) HP
    python scripts/board/reset_dual.py --mode hp-seul  # HP redémarré seul, le HE n'est pas touché (R1)
    python scripts/board/reset_dual.py --mode he-seul --lire --axf build/pipeline_dual_hp_f12/pipeline_dual_hp.axf

La zone partagée est NOLOAD : un reset ne l'efface pas (piège : magic périmé). Depuis le correctif, le HP
met le magic à 0 au début de son démarrage et le HE refait sa poignée de main quand hp_boot change ; le mode
« he-seul » reproduit l'ordre défavorable (le HE repart sur l'ancien magic). `--magic-zero` ajoute l'ancienne
précaution (magic mis à 0 avant) pour comparer avec un firmware d'avant le correctif.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mountain import carte  # noqa: E402

JL = Path(__file__).resolve().parent / "jlink"
HP, HE = "AE722F80F55D5_HP", "AE722F80F55D5_HE"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["propre", "he-seul", "hp-seul"], default="propre")
    ap.add_argument("--pause", type=float, default=3.0, help="secondes entre le reset du HE et celui du HP")
    ap.add_argument("--magic-zero", action="store_true", help="met d'abord g_dual.magic à 0 (firmware d'avant le correctif)")
    ap.add_argument("--memoire", choices=["512", "640"], default="512",
                    help="carte mémoire du firmware : 640 = zone partagée à 0x02361000 (-DDUAL_DETECTOR=640), sinon 0x02340000")
    ap.add_argument("--lire", action="store_true", help="lit g_dual juste après (lire_dual.py, 1 lecture), avec --axf")
    ap.add_argument("--axf")
    a = ap.parse_args()
    if a.magic_zero:
        carte.jlink(HP, JL / ("magic_zero_hp_640.jlink" if a.memoire == "640" else "magic_zero_hp.jlink"), quoi="reset_dual : magic = 0")
    if a.mode != "hp-seul":   # « hp-seul » : le HE n'est pas touché (cas R1 de l'audit)
        carte.jlink(HE, JL / "reset_go.jlink", quoi=f"reset_dual ({a.mode}) : reset HE")
    if a.mode == "he-seul":
        time.sleep(a.pause)   # le HE tourne seul sur l'ancien magic
    # « hp-seul » : le NPU du HP n'est pas remis à zéro par le reset du cœur ; s'il a une interruption en attente, le HP
    # fait une faute dans ethosu_irq_handler avant d'initialiser le pilote (constaté). On le calme d'abord.
    carte.jlink(HP, JL / ("reset_hp_npu_calme.jlink" if a.mode == "hp-seul" else "reset_go.jlink"),
                quoi=f"reset_dual ({a.mode}) : reset HP")
    print(f"reset {a.mode} fait")
    if a.lire:
        if not a.axf:
            ap.error("--lire demande --axf")
        import subprocess
        subprocess.run([sys.executable, str(Path(__file__).with_name("lire_dual.py")), "--axf", a.axf, "--n", "1"], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
