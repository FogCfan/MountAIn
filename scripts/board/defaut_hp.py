"""Injection de fautes sur le HP : N fautes injectées (DUAL_HP_DEFAUT=ON) ; mesure la reprise (Défaut -> 2 s -> reset -> boucle).

La J-Link écrit un code dans g_dual_inject_fault ; le HP note la faute (hp_faults, hp_fault_code), attend 2 s, se
réinitialise. On sonde g_dual jusqu'à ce que hp_boot ait augmenté (cœur reparti) puis que le HE ait classé une demande de
plus (boucle et HE repris, firmware selftest). Critère : reprise < 3 s après l'injection, 5/5.

    python scripts/board/defaut_hp.py --axf build/pipeline_dual_hp_defaut_st/pipeline_dual_hp.axf --n 5 --sortie X.json
"""
import argparse, json, struct, sys, tempfile, time
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from selftest_chain import lire, symboles  # noqa: E402
from mountain import carte  # noqa: E402

HP = "AE722F80F55D5_HP"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axf", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--code", type=int, default=9)
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--max", type=float, default=15.0)
    a = ap.parse_args()
    sy = symboles(a.axf)
    base_dual, taille = sy["g_dual"][0], sy["g_dual"][1]
    inj = sy["g_dual_inject_fault"][0]
    off_boot = taille - 32   # boot_id ; hp_faults +4, hp_fault_code +8, hp_fault_mark +12
    zones = [("dual", base_dual, 0x60), ("faute", base_dual + off_boot, 32)]

    def ech(t0):
        l = lire(HP, zones)[0]
        d = struct.unpack_from("<24I", l["dual"]); f = struct.unpack_from("<4I", l["faute"])
        return {"dt": round(time.time() - t0, 2), "hp_boot": d[2], "he_ready": d[3], "he_classified": d[11], "hp_posted": d[16],
                "hp_collected": d[17], "hp_stalls": d[18], "hp_dropped": d[23], "hp_faults": f[1], "hp_fault_code": f[2], "mark": f[3]}

    script = Path(tempfile.mkdtemp()) / "inj.jlink"
    essais = []
    with carte.verrou("fautes injectées sur le HP", attente=900):
        for i in range(a.n):
            time.sleep(3)
            base = ech(time.time())
            script.write_text(f"connect\nw4 0x{inj:08X}, {a.code}\nexit\n")
            t0 = time.time()
            carte.jlink(HP, script, quoi="injection de faute")
            serie, reprise, he = [], None, None
            while time.time() - t0 < a.max:
                e = ech(t0); serie.append(e)
                if reprise is None and e["hp_boot"] != base["hp_boot"]: reprise = e["dt"]
                if reprise is not None and e["hp_collected"] > 0 and e["he_classified"] > 0:
                    he = e["dt"]; break
            time.sleep(3)
            fin = ech(t0)
            r = {"essai": i + 1, "reprise_hp_s": reprise, "he_reprend_s": he, "base": base, "fin": fin, "serie": serie[-3:]}
            essais.append(r)
            print(i + 1, "reprise HP", reprise, "s | HE reprend", he, "s | hp_faults", base["hp_faults"], "->", fin["hp_faults"],
                  "code", fin["hp_fault_code"], "| stalls", fin["hp_stalls"], "dropped", fin["hp_dropped"], flush=True)
    ok = sum(1 for e in essais if e["he_reprend_s"] is not None and e["he_reprend_s"] < 3.0 + 1.0)
    Path(a.sortie).write_text(json.dumps({"essais": essais}, indent=1), encoding="utf-8")
    print("reprises < 3 s :", sum(1 for e in essais if e["reprise_hp_s"] is not None and e["reprise_hp_s"] < 3.0), "/", len(essais))
    return 0


if __name__ == "__main__":
    sys.exit(main())
