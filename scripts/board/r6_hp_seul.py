"""Validation R6  : N resets du HP seul ; après chacun, le HP doit reprendre (compteur d'images qui avance,
pas de faute). Sans animal (scène vide) : on juge la progression de `images_couvertes` et le tour.
    python scripts/board/r6_hp_seul.py --axf <hp.axf> --n 10 --sortie artifacts/res/r6_hp_seul.json"""
import argparse, json, subprocess, sys, time
from pathlib import Path
D = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--axf", required=True); ap.add_argument("--n", type=int, default=10); ap.add_argument("--sortie", required=True)
a = ap.parse_args(); tmp = a.sortie + ".tmp"
def lire():
    subprocess.run([sys.executable, str(D/"lire_dual.py"), "--axf", a.axf, "--n", "4", "--pause-ms", "700", "--sortie", tmp], capture_output=True)
    d = json.load(open(tmp)); return dict(img=d.get("images_couvertes"), tour=(d.get("tour_ms") or {}).get("moyenne"), posted=d.get("hp_posted"), drop=d.get("hp_dropped"), stalls=d.get("hp_stalls"))
res = []
for i in range(a.n):
    subprocess.run([sys.executable, str(D/"reset_dual.py"), "--mode", "hp-seul"], capture_output=True)
    time.sleep(6); l1 = lire(); time.sleep(2); l2 = lire()
    ok = (l1["img"] or 0) >= 3 and (l2["img"] or 0) >= 3   # `images_couvertes` = images traitées pendant les 4 lectures
    res.append(dict(essai=i+1, l1=l1, l2=l2, reprise=ok)); print(i+1, "OK" if ok else "ECHEC", l1, l2, flush=True)
json.dump(res, open(a.sortie, "w"), indent=1)
print("reprises", sum(r["reprise"] for r in res), "/", len(res))
