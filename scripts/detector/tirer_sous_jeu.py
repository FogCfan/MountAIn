#!/usr/bin/env python3
# Tire le sous-jeu stratifié des pièges photographiques, réutilisé pour comparer les résolutions du détecteur
#
# Le tirage porte sur les images « en vue » : celles dont chaque animal annoté reste dans le carré central (même
# règle que scripts/detector/eval_camera_traps.py, indépendante de la taille d'entrée). Il prend, dans cet ordre :
#   1. toutes les images qui comptent un animal de 24 à 48 px de côté, à la taille de référence 416 px ;
#   2. des images vides (sans boîte) tirées au hasard, en nombre tel que leur part reste celle du jeu complet ;
#   3. des autres images avec animal, tirées au hasard, pour compléter à --n.
# La liste est écrite dans un JSON, relu par eval_camera_traps.py --liste.
#
#   python scripts/detector/tirer_sous_jeu.py --out artifacts/res/sous_jeu_400.json [--n 400] [--graine 20261216]
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mountain.preprocess import board_box  # noqa: E402

#: Taille de référence des côtés, identique à eval_camera_traps.py (REF_PX)
REF_PX = 416


def cotes_ref(e):
    return [min(b[2] - b[0], b[3] - b[1]) * REF_PX / min(e["largeur"], e["hauteur"]) for b in e["boites"]]


def en_vue(e):
    return all(board_box(b, e["largeur"], e["hauteur"], REF_PX) is not None for b in e["boites"])


def main():
    ap = argparse.ArgumentParser(description="Sous-jeu stratifié des pièges photographiques")
    ap.add_argument("--dataset", type=Path, default=Path("data/datasets/camera_traps/missouri"))
    ap.add_argument("--n", type=int, default=400, help="taille du sous-jeu")
    ap.add_argument("--graine", type=int, default=20261216, help="graine du tirage aléatoire")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    toutes = [json.loads(l) for l in (args.dataset / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    vues = [e for e in toutes if en_vue(e)]
    animaux_24_48 = [e for e in vues if any(24 <= c < 48 for c in cotes_ref(e))]
    ids_24_48 = {id(e) for e in animaux_24_48}
    vides = [e for e in vues if not e["boites"]]
    autres = [e for e in vues if e["boites"] and id(e) not in ids_24_48]
    if len(animaux_24_48) > args.n:
        raise SystemExit(f"{len(animaux_24_48)} images à animal de 24–48 px, plus que --n {args.n}")

    rng = random.Random(args.graine)
    part_vides = len(vides) / len(vues)
    n_vides = min(len(vides), round(args.n * part_vides))
    n_autres = args.n - len(animaux_24_48) - n_vides
    choisies = ({e["image_entiere"] for e in animaux_24_48}
                | {e["image_entiere"] for e in rng.sample(vides, n_vides)}
                | {e["image_entiere"] for e in rng.sample(autres, n_autres)})
    # Ordre du fichier d'origine, pour que les sorties restent comparables d'une exécution à l'autre
    images = [e["image_entiere"] for e in vues if e["image_entiere"] in choisies]
    sortie = {"graine": args.graine, "n": len(images), "jeu": str(args.dataset),
              "par_strate": {"animal_24_48px": len(animaux_24_48), "vide": n_vides, "autre_animal": n_autres},
              "jeu_en_vue": len(vues), "part_vides_jeu": round(part_vides, 4), "images": images}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in sortie.items() if k != "images"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
