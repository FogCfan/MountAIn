"""Validation R2 (REQ-035) : N resets du HE seul pendant le service ; sépare le démarrage du HE de la republication du HP
grâce aux repères du HE (he_boot, he_ready_boot, he_boot_ms, he_stale : cpp/dual_mailbox/he_resume.hpp).

Firmware selftest (le HE est sollicité à chaque image) ; le verrou de la carte est tenu pendant tout l'essai.
Critère : 10/10 reprises (reset -> première classification) en moins de 2 s ; code de sortie 0 si tenu.

    source scripts/board/env.sh
    python scripts/board/r2_reset_he.py --axf build/pipeline_dual_hp_st_c107/pipeline_dual_hp.axf --n 10 \
        --sortie artifacts/res/r2_reset_he_c107.json

Prérequis : HE de la v6.2 + correctif R2 (repères he_boot) ; avec un HE d'avant, he_boot reste à 0 et l'essai le dit.
"""
import argparse
import json
import struct
import sys
import time
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from selftest_chain import lire, symboles  # noqa: E402
from r2_phases import analyser, bilan  # noqa: E402
from mountain import carte  # noqa: E402

HP, HE = "AE722F80F55D5_HP", "AE722F80F55D5_HE"
# g_dual : hp_boot=2 (doit rester constant : le reset du HE ne doit pas relancer le HP), he_ready=3, he_classified=11, he_boot=12, he_boot_ms=13, he_ready_boot=14, he_stale=15, hp_posted=16,
# hp_collected=17, hp_stalls=18, hp_dropped=23
CHAMPS = {"hp_boot": 2, "he_ready": 3, "he_classified": 11, "he_boot": 12, "he_boot_ms": 13, "he_ready_boot": 14, "he_stale": 15,
          "hp_posted": 16, "hp_collected": 17, "hp_stalls": 18, "hp_dropped": 23}


def echantillon(zones, t0):
    d = struct.unpack_from("<24I", lire(HP, zones, repetitions=1, pause_ms=0)[0]["dual"])
    return {"dt": round(time.time() - t0, 2)} | {k: d[i] for k, i in CHAMPS.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axf", required=True, help=".axf du HP selftest (adresse de g_dual)")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--max", type=float, default=15.0, help="attente maximale d'une reprise, en secondes")
    ap.add_argument("--pause", type=float, default=3.0, help="stabilisation entre deux essais, en secondes")
    a = ap.parse_args()
    zones = [("dual", symboles(a.axf)["g_dual"][0], 0x60)]
    essais = []
    with carte.verrou("R2 : resets du HE seul", attente=900):
        for i in range(a.n):
            time.sleep(a.pause)
            base = echantillon(zones, time.time())
            t_avant = time.time()
            carte.jlink(HE, D / "jlink/reset_go.jlink", quoi="R2 : reset HE seul")
            t0 = time.time()
            serie = []
            while time.time() - t0 < a.max:
                serie.append(echantillon(zones, t0))
                if serie[-1]["he_classified"] > base["he_classified"]:
                    break
            time.sleep(a.pause)
            fin = echantillon(zones, t0)
            ph = analyser(base, serie)
            e = {"essai": i + 1, "jlink_reset_s": round(t0 - t_avant, 2), "phases": ph, "base": base, "fin": fin,
                 "he_boot_ms": {"plateforme_ms": serie[-1]["he_boot_ms"] & 0xFFFF, "modele_ms": serie[-1]["he_boot_ms"] >> 16},
                 "hp_boot_pas": fin["hp_boot"] - base["hp_boot"], "he_stale": fin["he_stale"] - base["he_stale"], "he_boot_pas": fin["he_boot"] - base["he_boot"],
                 "hp_dropped_pendant": fin["hp_dropped"] - base["hp_dropped"], "serie": serie[-4:]}
            essais.append(e)
            print(i + 1, ph["etat"], "reprise", ph["reprise_s"], "plateforme", ph["plateforme_s"], "modèle", ph["modele_s"],
                  "republication", ph["republication_s"], "| hp_boot +%d he_boot +%d he_stale +%d dropped +%d" % (
                      e["hp_boot_pas"], e["he_boot_pas"], e["he_stale"], e["hp_dropped_pendant"]), flush=True)
    b = bilan(essais)
    Path(a.sortie).write_text(json.dumps({"bilan": b, "essais": essais}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(b["critere"], "->", "TENU" if b["valide"] else "NON TENU (%d/%d)" % (b["tenus"], b["essais"]))
    return 0 if b["valide"] else 1


if __name__ == "__main__":
    sys.exit(main())
