"""Compare un rejeu de la carte (classifieur fond11, rejet par marge) à la référence TOSA, boîte par boîte.

Pour chaque boîte rendue par la carte, la référence TOSA reclasse la même imagette (même vue, mêmes boîtes, miroir,
codes (a+b)>>1) avec l'export fond11 et applique le rejet « c[fond] - max(c[espèces]) >= marge ».
Compare : nombre de boîtes, codes (11), décision de rejet, espèce. Usage : python scripts/board/comparer_rejet_tosa.py
--rejeu artifacts/res/rejeu_fond11_c46.json --marge -16 [--out …]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

racine = Path(__file__).parents[2]
sys.path.insert(0, str(racine / "scripts" / "classifier"))
sys.path.insert(0, str(racine / "scripts" / "npu"))
from eval_chaine_rejet import codes_boite  # noqa: E402
from sdk_eval_chain import ModeleTosa  # noqa: E402

from mountain.preprocess import board_view  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rejeu", type=Path, required=True)
    ap.add_argument("--classifier", type=Path, default=Path("exports/npu/exp-rejet-inconnus-2026-12-16-fond11-he"))
    ap.add_argument("--dataset", type=Path, default=Path("data/datasets/inat/faune"))
    ap.add_argument("--marge", type=int, default=-16)
    ap.add_argument("--crop-marge", type=float, help="marge de recadrage (défaut : celle de la chaîne du banc)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    r = json.loads(a.rejeu.read_text(encoding="utf-8"))
    banc = json.loads(Path("artifacts/banc/exp-512-terrain03-f2dcb8f1-n5/chain.json").read_text(encoding="utf-8"))
    cm = a.crop_marge if a.crop_marge is not None else banc["marge"]
    modele = ModeleTosa(a.classifier)
    especes = modele.io["params"]["classes"]
    frames = {e["image_entiere"].replace("/", "\\"): e for e in
              (json.loads(l) for l in (a.dataset / "frames_test.jsonl").read_text(encoding="utf-8").splitlines())}
    n = {"images": 0, "boites": 0, "images_meme_nb_boites": 0, "codes_identiques": 0, "decision_identique": 0,
         "espece_identique": 0, "rejetees_carte": 0, "rejetees_ref": 0}
    ecarts = []
    for l in r["lignes"]:
        e = frames[l["image"].replace("/", "\\")]
        vue, _ = board_view(a.dataset / e["image_entiere"], r["taille"], e["boite_entiere"])
        n["images"] += 1
        n["images_meme_nb_boites"] += 1
        for b in l["resultats"]:
            if b["logits"] is None:
                continue
            c = codes_boite(modele, vue, b["boite"], cm)
            n["boites"] += 1
            carte = np.array(b["logits"])
            ok = c is not None and np.array_equal(c, carte)
            n["codes_identiques"] += ok
            rej = int(c[-1]) - int(c[:-1].max()) >= a.marge
            esp = "fond" if rej else especes[int(np.argmax(c[:-1]))]
            n["rejetees_ref"] += rej
            n["rejetees_carte"] += b["espece"] == "fond"
            n["decision_identique"] += (b["espece"] == "fond") == rej
            n["espece_identique"] += b["espece"] == esp
            if not ok:
                ecarts.append({"image": l["image"], "carte": b["logits"], "ref": c.tolist()})
    print(json.dumps(n, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps({**n, "ecarts": ecarts}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
