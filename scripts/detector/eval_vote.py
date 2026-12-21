#!/usr/bin/env python3
# Ce que rapporte le vote sur plusieurs images (mountain.vote, cpp/vote) sur des séquences de pièges
# photographiques (cf. REQ-014, REQ-016). Sans modèle ni carte : le script rejoue le vote sur un résultat déjà
# calculé, par scripts/detector/eval_camera_traps.py --classifier … --out … (PC) ou par
# scripts/board/replay_chain.py (carte), dont chaque détection classée garde ses codes int8 (« logits »).
#
# Les images d'une même séquence (même dossier) sont prises dans l'ordre de leur nom. Pour chaque animal annoté
# retrouvé par le détecteur et dont le classifieur connaît l'espèce, on compare l'espèce donnée par l'image seule
# à celle du vote. « Inconnu » : le vote n'est affiché que si son écart moyen entre les deux premières espèces
# atteint --margin codes ; le script donne alors la part d'animaux nommés (couverture) et la part de noms justes.
#
#   python scripts/detector/eval_vote.py --result exports/camera_traps/<résultat>.json [--keep 192 224 256]
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mountain import chain, vote
from mountain.yolov10_decode import iou


def animaux_notes(ligne, etat, config, especes):
    """Avance le vote d'une image ; rend [(espèce de l'image seule, espèce votée, marge)] pour chaque boîte de
    référence retrouvée."""
    classees = [r for r in ligne["resultats"] if r.get("logits") is not None]
    votes = vote.update(etat, config, [r["boite"] for r in classees], [r["logits"] for r in classees])
    notes = []
    for reference, trouvee in zip(ligne["references"], ligne["retrouvees"]):
        if trouvee is None:
            continue
        animaux = [r for r in ligne["resultats"] if r["classe"] == chain.ANIMAL]
        meilleur = max(animaux, key=lambda r: iou(r["boite"], reference))
        if meilleur.get("logits") is None:
            continue
        v = votes[next(i for i, r in enumerate(classees) if r is meilleur)]
        notes.append((meilleur["espece"], especes[v.species], v.margin))
    return notes


def main():
    ap = argparse.ArgumentParser(description="Vote de l'espèce sur les images d'une même séquence, rejoué hors ligne")
    ap.add_argument("--result", type=Path, required=True, help="résultat de eval_camera_traps.py ou replay_chain.py")
    ap.add_argument("--dataset", type=Path, default=Path("data/datasets/camera_traps/missouri"),
                    help="jeu de fetch_camera_traps.py (frames.jsonl), pour les boîtes annotées")
    ap.add_argument("--classes", nargs="+", help="espèces du classifieur (défaut : lues dans le résultat)")
    ap.add_argument("--keep", type=int, nargs="+", default=[0, 128, 192, 224, 256], help="facteurs d'oubli essayés")
    ap.add_argument("--margin", type=int, nargs="+", default=[0, 4, 8, 12, 16], help="marges d'affichage essayées")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    resultat = json.loads(args.result.read_text(encoding="utf-8"))
    lignes = resultat["lignes"]
    if isinstance(lignes, dict):   # eval_camera_traps.py : par seuil
        lignes = lignes[str(resultat["especes"]["seuil"])] if "especes" in resultat else next(iter(lignes.values()))
    especes = args.classes or resultat.get("classes_du_classifieur")
    if not especes:
        raise SystemExit("espèces du classifieur inconnues : --classes")
    from mountain.preprocess import board_box

    boites = {}
    for l in args.dataset.joinpath("frames.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(l)
        boites[e["image_entiere"]] = [board_box(b, e["largeur"], e["hauteur"], resultat["taille"]) for b in e["boites"]]
    sequences = defaultdict(list)
    for l in lignes:
        if l["espece"] in especes:
            l["references"] = boites[l["image"]]
            sequences[str(Path(l["image"]).parent)].append(l)
    bilan = {"resultat": str(args.result), "sequences": len(sequences), "especes": especes, "par_reglage": []}
    for keep in args.keep:
        config, notes = vote.Config(keep=keep), []
        for images in sequences.values():
            etat = vote.State()
            for l in sorted(images, key=lambda l: l["image"]):
                notes += [(l["espece"], *n) for n in animaux_notes(l, etat, config, especes)]
        seule = float(np.mean([v == s for v, s, _, _ in notes]))
        ligne = {"keep": keep, "animaux": len(notes), "juste_image_seule": round(seule, 4), "par_marge": {}}
        for marge in args.margin:
            nommes = [(v, e) for v, _, e, m in notes if m >= marge]
            juste = round(float(np.mean([v == e for v, e in nommes])), 4) if nommes else None
            ligne["par_marge"][marge] = {"couverture": round(len(nommes) / len(notes), 4), "juste": juste}
        bilan["par_reglage"].append(ligne)
        print(json.dumps(ligne, ensure_ascii=False), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(bilan, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
