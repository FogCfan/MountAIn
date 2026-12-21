"""Scénario R1 (audit) : N resets du HP seul, lecture de g_dual après chacun. Sous verrou (via reset_dual/lire_dual).
    python scripts/board/r1_hp_seul.py --axf <hp.axf> --n 12 --sortie artifacts/res/r1_hp_seul.json
Sain : après le reset, hp_posted et he_classified avancent ensemble (he_classified ≈ 2 × hp_posted en selftest sanglier).
Fantôme : he_classified/he_served avancent sans demande, ou hp_posted n'avance plus / hp_collected figé."""
import argparse, json, random, subprocess, sys, time
from pathlib import Path
D = Path(__file__).resolve().parent
def lire(axf, tmp):
    subprocess.run([sys.executable, str(D/"lire_dual.py"), "--axf", axf, "--n", "1", "--sortie", tmp], capture_output=True)
    d = json.load(open(tmp)); return {k: d.get(k) for k in ("hp_posted","hp_collected","he_served","he_rejected","he_classified","hp_dropped","hp_stalls","tour_ms")} | {"t": time.time()}
ap = argparse.ArgumentParser(); ap.add_argument("--axf", required=True); ap.add_argument("--n", type=int, default=12); ap.add_argument("--sortie", required=True)
a = ap.parse_args(); res = []
for i in range(a.n):
    time.sleep(random.uniform(0, 0.4))   # déphase le reset par rapport au service HE
    t0 = time.time()
    subprocess.run([sys.executable, str(D/"reset_dual.py"), "--mode", "hp-seul"], capture_output=True)
    tr = time.time()
    # reprise = premier instant où hp_posted > 0 (sondage ~1 s, max 12 s), puis 5 s de plus pour juger la progression
    while True:
        l1 = lire(a.axf, a.sortie + ".tmp")
        if l1["hp_posted"] or time.time()-tr > 12: break
        time.sleep(0.5)
    time.sleep(5); l2 = lire(a.axf, a.sortie + ".tmp")
    dp = l2["hp_posted"]-l1["hp_posted"]; dc = l2["he_classified"]-l1["he_classified"]; dcol = l2["hp_collected"]-l1["hp_collected"]
    r = dict(essai=i+1, apres_reset_s=round(l1["t"]-tr,1), l1=l1, l2=l2, d_posted=dp, d_classified=dc, d_collected=dcol,
             sain=bool(dp >= 5 and dcol >= 4 and abs(dc-2*dp) <= 4 and l2["hp_dropped"] <= l1["hp_dropped"]+1),
             fantome=bool(l2["he_classified"] > 2*l2["hp_posted"]+4))
    res.append(r); print(i+1, "sain" if r["sain"] else "ANORMAL", dp, dc, dcol, l2["hp_posted"], l2["he_classified"], l2["hp_dropped"], flush=True)
json.dump(res, open(a.sortie, "w"), indent=1)
print("sains", sum(r["sain"] for r in res), "/", len(res), "fantômes", sum(r["fantome"] for r in res))
