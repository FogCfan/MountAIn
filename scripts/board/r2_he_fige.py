"""Scénario R2 (audit) : le HE est arrêté par la J-Link (gel simulé), on suit hp_posted/hp_collected du HP,
puis le HE est relancé (reset_go) et on mesure la reprise. Firmware selftest (le HE est sollicité à chaque image).
    python scripts/board/r2_he_fige.py --axf <hp.axf> --sortie artifacts/res/r2_he_fige.json"""
import argparse, json, subprocess, sys, time
from pathlib import Path
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from mountain import carte
HE = "AE722F80F55D5_HE"
ap = argparse.ArgumentParser(); ap.add_argument("--axf", required=True); ap.add_argument("--sortie", required=True)
ap.add_argument("--gel", type=float, default=20); ap.add_argument("--reprise", type=float, default=60)
a = ap.parse_args(); tmp = a.sortie + ".tmp"
def lire():
    subprocess.run([sys.executable, str(D/"lire_dual.py"), "--axf", a.axf, "--n", "1", "--sortie", tmp], capture_output=True)
    d = json.load(open(tmp)); return {k: d.get(k) for k in ("hp_posted","hp_collected","he_classified","hp_dropped","hp_stalls","hp_stall_us_max")} | {"t": time.time()}
serie = []; t0 = time.time(); serie.append(("avant", lire()))
carte.jlink(HE, D/"jlink/he_halt.jlink", quoi="R2 : HE arrêté"); tg = time.time()
while time.time()-tg < a.gel: serie.append(("gel", lire())); time.sleep(0.3)
carte.jlink(HE, D/"jlink/reset_go.jlink", quoi="R2 : HE relancé (reset)"); tr = time.time()
while time.time()-tr < a.reprise: serie.append(("reprise", lire())); time.sleep(0.3)
out = [dict(phase=p, dt=round(l["t"]-tg,1), **{k:v for k,v in l.items() if k!="t"}) for p,l in serie]
json.dump(dict(t_relance=round(tr-tg,1), serie=out), open(a.sortie,"w"), indent=1)
for o in out[::3]: print(o)
