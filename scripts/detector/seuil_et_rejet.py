"""Seuil du détecteur et rejet du fond : 0,25 contre 0,15, avec ``fond12`` (marge -8) derrière le détecteur 512 int8.

Entrées (PC, référence TOSA) : les JSON de ``eval_camera_traps.py --classifier fond12 --miroir --conf <s>`` (Missouri 1 006)
et de ``sdk_eval_chain.py --max-per-class 5 --conf <s> --miroir`` (rejeu 48). Une boîte « animal » est rejetée si
``logits[fond] - max(logits[espèces]) >= marge`` ; les notes sont refaites sans les boîtes rejetées (``chain.noter_boites``,
``chain.noter``). Usage : python scripts/detector/seuil_et_rejet.py [--marge -8] [--out artifacts/res/seuil-rejet.json]
"""
import argparse
import json
import sys
from pathlib import Path

racine = Path(__file__).parents[2]
sys.path.insert(0, str(racine / "src"))
from mountain import chain  # noqa: E402
from mountain.preprocess import board_view  # noqa: E402

SEUILS = ("0.25", "0.15")


def rejetee(d, marge):
    return bool(d.get("logits")) and d["logits"][-1] - max(d["logits"][:-1]) >= marge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marge", type=int, default=-8)
    ap.add_argument("--out", type=Path, default=Path("artifacts/res/seuil-rejet.json"))
    ap.add_argument("--seuils", nargs="+", default=list(SEUILS), help="seuils à traiter (défaut : 0.25 0.15)")
    ap.add_argument("--ct-cache", default="artifacts/res/seuil-rejet-ct1006-{s}.json",
                    help="JSON d'eval_camera_traps ; {s} = seuil. Si le fichier ne contient pas {s}, il porte tous les seuils")
    ap.add_argument("--rejeu-cache", default="artifacts/res/seuil-rejet-rejeu-{s}.json", help="idem pour sdk_eval_chain")
    a = ap.parse_args()
    sortie = {"marge": a.marge, "missouri": {}, "rejeu48": {}}

    # Missouri : références retrouvées à partir du jeu annoté
    frames = {e["image_entiere"]: e for e in (json.loads(x) for x in Path(
        "data/datasets/camera_traps/missouri/frames.jsonl").read_text(encoding="utf-8").splitlines())}
    for s in a.seuils:
        r = json.loads(Path(a.ct_cache.format(s=s)).read_text(encoding="utf-8"))
        taille, largeur = r["taille"], r["largeur"]
        lg = next(v for k, v in r["lignes"].items() if float(k) == float(s))
        avant, apres = [], []
        det_av = det_ap = 0
        for l in lg:
            e = frames[l["image"]]
            refs = [chain_box(e, b, taille, largeur) for b in e["boites"]]
            res = l["resultats"]
            res2 = [d for d in res if not (d["classe"] == chain.ANIMAL and rejetee(d, a.marge))]
            det_av += len(res)
            det_ap += len(res2)
            avant.append(chain.noter_boites(res, refs, l["cotes_ref"]))
            apres.append(chain.noter_boites(res2, refs, l["cotes_ref"]))
        sortie["missouri"][s] = {"images": len(avant), "sans_rejet": resume(chain.bilan_boites(avant, "cotes_ref")),
                                 "avec_rejet": resume(chain.bilan_boites(apres, "cotes_ref")),
                                 "boites_par_image_avant_rejet": round(det_av / len(avant), 3),
                                 "boites_par_image_apres_rejet": round(det_ap / len(avant), 3),
                                 "boites_par_image_vide_avant": round(sum(x["detections"] for x, l in zip(avant, lg) if not l["cotes_px"]) / max(1, sum(not l["cotes_px"] for l in lg)), 3)}

    # Rejeu 48
    frames_i = {e["image_entiere"]: e for e in (json.loads(x) for x in Path(
        "data/datasets/inat/faune/frames_test.jsonl").read_text(encoding="utf-8").splitlines())}
    for s in a.seuils:
        r = json.loads(Path(a.rejeu_cache.format(s=s)).read_text(encoding="utf-8"))
        lignes_av, lignes_ap, perdus = [], [], []
        for l in r["lignes"]:
            e = frames_i[l["image"].replace("/", "\\")] if l["image"].replace("/", "\\") in frames_i else frames_i[l["image"]]
            _, ref = board_view(Path("data/datasets/inat/faune") / e["image_entiere"], r["taille"], e["boite_entiere"])
            res = l["resultats"]
            res2 = [d for d in res if not (d["classe"] == chain.ANIMAL and rejetee(d, a.marge))]
            n_av, n_ap = chain.noter(res, ref), chain.noter(res2, ref)
            lignes_av.append({"espece": l["espece"], **n_av})
            lignes_ap.append({"espece": l["espece"], **n_ap})
            if n_av["chaine"] == l["espece"] and n_ap["chaine"] != l["espece"]:
                perdus.append(l["image"])
        sortie["rejeu48"][s] = {"sans_rejet": chain.bilan(lignes_av), "avec_rejet": chain.bilan(lignes_ap),
                                "especes_justes_perdues": perdus,
                                "boites_par_image_avant": round(sum(x["detections"] for x in lignes_av) / len(lignes_av), 3),
                                "boites_par_image_apres": round(sum(x["animaux"] for x in lignes_ap) / len(lignes_ap), 3)}
    print(json.dumps(sortie, indent=1, ensure_ascii=False))
    a.out.write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")


def resume(b):
    r = b["rappel"]
    return {"animaux": f'{r["toutes"]["retrouvees"]}/{r["toutes"]["boites"]}',
            "24_48": f'{r["24 <= cote < 48 px"]["retrouvees"]}/{r["24 <= cote < 48 px"]["boites"]}',
            "vides": f'{b["images_sans_animal"]["avec_un_animal_detecte"]}/{b["images_sans_animal"]["images"]}',
            "en_trop_par_image_pleine": b["animaux_en_trop_par_image_avec_animal"]}


def chain_box(e, b, taille, largeur):
    from mountain.preprocess import board_box
    return board_box(b, e["largeur"], e["hauteur"], taille, largeur)


if __name__ == "__main__":
    main()
