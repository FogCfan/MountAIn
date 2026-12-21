"""Compare image par image deux ``chain.json`` de la référence TOSA (même jeu, deux détecteurs ou classifieurs).

Usage (depuis la racine du dépôt) :
    python scripts/bench/comparer_chaines.py <A/chain.json> <B/chain.json> [--racine data/datasets/inat/faune]
                                             [--seuil-iou 0.5] [--json sortie.json]

A est la référence (ici 416), B la comparée (ici 512). Pour chaque image :
- (a) animal retrouvé par une seule des deux résolutions (IoU >= seuil avec la boîte de vérité) ;
- (b) animal retrouvé par les deux, espèce différente entre A et B ;
- (c) détection en plus dans B (boîte de plus que dans A) : faux positif ou dédoublement.

La taille de la boîte de vérité est ramenée aux pixels de l'image d'origine : ``cote_px`` est mesuré dans le repère
de la vue carrée du détecteur (``taille``), et la vue est le carré central de côté ``min(largeur, hauteur)``.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

BORNES = [(0.0, 48.0, "< 48 px"), (48.0, 96.0, "48-96 px"), (96.0, 192.0, "96-192 px"), (192.0, float("inf"), ">= 192 px")]


def charger(chemin):
    with open(chemin, encoding="utf-8") as f:
        d = json.load(f)
    return d, {ligne["image"]: ligne for ligne in d["lignes"]}


def cote_original(ligne, taille, racine, cache):
    """Côté de la boîte de vérité en pixels de l'image d'origine."""
    chemin = str(racine / ligne["image"].replace("\\", "/"))
    if chemin not in cache:
        with Image.open(chemin) as im:
            cache[chemin] = min(im.size)
    return ligne["cote_px"] / taille * cache[chemin]


def borne(cote):
    for bas, haut, nom in BORNES:
        if bas <= cote < haut:
            return nom
    return BORNES[-1][2]


def retrouve(ligne, seuil):
    return ligne["iou"] >= seuil


def comparer(a, b, racine, seuil):
    cache = {}
    taille_a, taille_b = a["taille"], b["taille"]
    lignes_a, lignes_b = a["_lignes"], b["_lignes"]
    communes = [img for img in lignes_a if img in lignes_b]
    if len(communes) != len(lignes_a) or len(communes) != len(lignes_b):
        raise SystemExit(f"images non communes : {len(lignes_a)} contre {len(lignes_b)}, communes {len(communes)}")

    resultats = []
    for img in communes:
        la, lb = lignes_a[img], lignes_b[img]
        fa, fb = retrouve(la, seuil), retrouve(lb, seuil)
        ev = []
        if fa != fb:
            ev.append("a_gain_512" if fb else "a_perte_512")
        elif fa and fb and la["chaine"] != lb["chaine"]:
            ev.append("b_espece")
        if lb["detections"] > la["detections"]:
            ev.append("c_en_plus")
        cote = cote_original(la, taille_a, racine, cache)
        ok_a = la["chaine"] == la["espece"]
        ok_b = lb["chaine"] == lb["espece"]
        resultats.append({
            "image": img, "espece": la["espece"], "cote_px": round(cote, 1), "borne": borne(cote),
            "trouve_a": fa, "trouve_b": fb, "chaine_a": la["chaine"], "chaine_b": lb["chaine"],
            "det_a": la["detections"], "det_b": lb["detections"], "evenements": ev,
            "chaine_gain_512": ok_b and not ok_a, "chaine_perte_512": ok_a and not ok_b,
        })
    return resultats


def tableau(resultats, cle, valeurs):
    lignes = []
    for v in valeurs:
        sous = [r for r in resultats if r[cle] == v]
        if not sous:
            continue
        c = Counter(e for r in sous for e in r["evenements"])
        lignes.append({
            "groupe": v, "images": len(sous),
            "retrouve_a": sum(r["trouve_a"] for r in sous), "retrouve_b": sum(r["trouve_b"] for r in sous),
            "a_gain": c["a_gain_512"], "a_perte": c["a_perte_512"], "b_espece": c["b_espece"], "c_en_plus": c["c_en_plus"],
            "chaine_gain": sum(r["chaine_gain_512"] for r in sous), "chaine_perte": sum(r["chaine_perte_512"] for r in sous),
        })
        lignes[-1]["net"] = lignes[-1]["chaine_gain"] - lignes[-1]["chaine_perte"]
    return lignes


def afficher(titre, lignes):
    print(f"\n{titre}")
    print(f"{'groupe':12} {'img':>4} {'ret A':>5} {'ret B':>5} {'(a)+':>5} {'(a)-':>5} {'(b)':>4} {'(c)':>4} {'chaîne+':>7} {'chaîne-':>7} {'net':>4}")
    for r in lignes:
        print(f"{str(r['groupe']):12} {r['images']:>4} {r['retrouve_a']:>5} {r['retrouve_b']:>5} {r['a_gain']:>5} "
              f"{r['a_perte']:>5} {r['b_espece']:>4} {r['c_en_plus']:>4} {r['chaine_gain']:>7} {r['chaine_perte']:>7} {r['net']:>+4}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--racine", default="data/datasets/inat/faune")
    p.add_argument("--seuil-iou", type=float, default=0.5)
    p.add_argument("--json", default=None)
    args = p.parse_args()

    da, la = charger(args.a)
    db, lb = charger(args.b)
    da["_lignes"], db["_lignes"] = la, lb
    racine = Path(args.racine)
    res = comparer(da, db, racine, args.seuil_iou)

    # Contrôle : le taux recalculé doit égaler celui du bilan du banc.
    n = len(res)
    print(f"contrôle A : retrouvé {sum(r['trouve_a'] for r in res)/n:.4f} (bilan {da['bilan']['toutes']['animal_retrouve']:.4f}), "
          f"chaîne {sum(r['chaine_a'] == r['espece'] for r in res)/n:.4f} (bilan {da['bilan']['toutes']['chaine_complete']:.4f}) ; "
          f"B : retrouvé {sum(r['trouve_b'] for r in res)/n:.4f} (bilan {db['bilan']['toutes']['animal_retrouve']:.4f}), "
          f"chaîne {sum(r['chaine_b'] == r['espece'] for r in res)/n:.4f} (bilan {db['bilan']['toutes']['chaine_complete']:.4f})")

    tot = Counter(e for r in res for e in r["evenements"])
    gain = sum(r["chaine_gain_512"] for r in res)
    perte = sum(r["chaine_perte_512"] for r in res)
    print(f"\nBilan sur {len(res)} images : chaîne A {sum(r['chaine_a'] == r['espece'] for r in res)}, "
          f"chaîne B {sum(r['chaine_b'] == r['espece'] for r in res)}, gains B {gain}, pertes B {perte}, net {gain - perte:+d}")
    print(f"Événements : (a) gain {tot['a_gain_512']}, perte {tot['a_perte_512']} ; (b) espèce différente {tot['b_espece']} ; "
          f"(c) détection en plus {tot['c_en_plus']}")

    afficher("Par taille de boîte (px de l'image d'origine)", tableau(res, "borne", [b[2] for b in BORNES]))
    especes = sorted({r["espece"] for r in res})
    afficher("Par espèce", tableau(res, "espece", especes))

    pertes = [r for r in res if r["chaine_perte_512"]]
    print("\nImages perdues par B (chaîne correcte en A, fausse en B) :")
    for r in pertes[:12]:
        print(f"  {r['espece']:10} {r['cote_px']:>6} px  {r['borne']:10} A={r['chaine_a']} B={r['chaine_b']} "
              f"det {r['det_a']}->{r['det_b']} {r['evenements']}  {r['image']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print(f"\ndétail écrit : {args.json}")


if __name__ == "__main__":
    main()
