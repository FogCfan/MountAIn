"""Image d'essai du firmware (DUAL_SELFTEST_FEED) pour une image entière choisie et une résolution donnée.

Même mécanique que ``sdk_eval_chain.py --selftest-dir``, mais l'image est imposée (pas la « meilleure » du jeu) :
permet de refaire l'image d'essai d'une autre résolution à partir de la même source.

    python scripts/npu/selftest_image.py --detector exports/npu/<détecteur> --classifier exports/npu/<classifieur> \\
        --dataset data/datasets/inat/faune --image frames_test/bouquetin/125278894_212442002.jpg --out exports/npu/<dossier>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdk_eval_chain as sec  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--classifier", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--image", required=True, help="image_entiere du jeu (séparateurs / ou \\)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--miroir", action="store_true", default=True)
    args = ap.parse_args()
    args.conf = None
    args.max_per_class = None
    args.selftest_dir = args.out
    cible = args.image.replace("\\", "/")
    detecteur, classifieur = sec.ModeleTosa(args.detector, args.cache_dir), sec.ModeleTosa(args.classifier, args.cache_dir)
    especes = classifieur.io["params"]["classes"]
    images = [json.loads(l) for l in (args.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines()]
    images = [e for e in images if e["espece"] in especes]
    i = next(k for k, e in enumerate(images) if e["image_entiere"].replace("\\", "/") == cible)
    sec._CTX = dict(args=args, detecteur=detecteur, classifieur=classifieur, especes=especes,
                    marge=classifieur.io["params"]["crop_margin"], taille=detecteur.io["input"]["shape_nchw"][2],
                    taille_imagette=classifieur.io["input"]["shape_nchw"][2], images=images)
    essai = sec._traiter(i, avec_essai=True)[2]
    sec.ecrire_essai(args.out, *essai[1:], detecteur, classifieur, args.miroir)
    print(f"image d'essai : {essai[1]['image_entiere']}, {len(essai[4])} détection(s) -> {args.out}")


if __name__ == "__main__":
    main()
