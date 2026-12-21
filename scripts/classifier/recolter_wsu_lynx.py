"""Sous-ensemble de WSU Lynx (LILA, CDLA-Permissive-1.0) : images vides et images avec cervidé.

Rejouable (graine fixe) : télécharge le JSON de métadonnées, tire une image par séquence, réparties sur le plus de
sites possible (tourniquet entre sites), télécharge les images par HTTPS (sans compte) et écrit ``frames.jsonl`` au
format de ``fetch_camera_traps.py`` (``boites`` vide : WSU Lynx n'a que des étiquettes par séquence), ``liste.json``.

    python scripts/classifier/recolter_wsu_lynx.py [--vides 600] [--animaux 300] [--graine 48]
"""
import argparse
import json
import random
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

META_URL = "https://lilawildlife.blob.core.windows.net/lila-wildlife/wsu-lynx/wsu-lynx.26.02.13.1705.zip"
BASE = "https://storage.googleapis.com/public-datasets-lila/wsu-lynx/"
#: cerf mulet, cerf de Virginie, wapiti, élan
ESPECES_ANIMAL = ("odocoileus hemionus", "odocoileus virginianus", "cervus canadensis", "alces alces")


def tourniquet(par_site, n, rng):
    """n séquences, en prenant tour à tour une séquence par site (sites mêlés au hasard)."""
    sites = list(par_site)
    rng.shuffle(sites)
    for s in sites:
        rng.shuffle(par_site[s])
    choix = []
    while len(choix) < n and any(par_site.values()):
        for s in sites:
            if par_site[s] and len(choix) < n:
                choix.append(par_site[s].pop())
    return choix


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dossier", type=Path, default=Path("data/datasets/wsu_lynx_sous_ensemble_2026-12-16"))
    ap.add_argument("--vides", type=int, default=600)
    ap.add_argument("--animaux", type=int, default=300)
    ap.add_argument("--graine", type=int, default=48)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    meta = a.dossier / "_meta"
    meta.mkdir(parents=True, exist_ok=True)
    js = meta / "wsu-lynx.json"
    if not js.exists():
        z = meta / "meta.zip"
        urllib.request.urlretrieve(META_URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(meta)
    d = json.loads(js.read_text(encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    images = {i["id"]: i for i in d["images"]}
    seqs = defaultdict(lambda: {"cats": set(), "images": []})
    for an in d["annotations"]:
        im = images[an["image_id"]]
        s = seqs[im["seq_id"]]
        s["cats"].add(cat[an["category_id"]])
        s["images"].append(im)
    rng = random.Random(a.graine)
    vides, animaux = defaultdict(list), defaultdict(list)
    for sid in sorted(seqs):
        s = seqs[sid]
        if len(s["cats"]) != 1:
            continue
        c = next(iter(s["cats"]))
        ims = sorted(s["images"], key=lambda i: i["frame_num"])
        im = ims[len(ims) // 2]   # image du milieu de la séquence
        if c == "empty":
            vides[im["location"]].append((c, im))
        elif c in ESPECES_ANIMAL:
            animaux[im["location"]].append((c, im))
    choix = tourniquet(vides, a.vides, rng) + tourniquet(animaux, a.animaux, rng)
    (a.dossier / "images").mkdir(exist_ok=True)

    def prendre(x):
        c, im = x
        local = a.dossier / "images" / im["file_name"]
        if not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            url = BASE + urllib.parse.quote(im["file_name"])
            tmp = local.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(local)
        with Image.open(local) as p:
            w, h = p.size
        return {"image_entiere": f"images/{im['file_name']}", "largeur": w, "hauteur": h, "boites": [], "categorie": c,
                "espece": None, "licence": "CDLA-Permissive-1.0", "site": im["location"], "sequence": im["seq_id"],
                "source": BASE + urllib.parse.quote(im["file_name"])}

    with ThreadPoolExecutor(a.jobs) as ex:
        lignes = list(ex.map(prendre, choix))
    (a.dossier / "frames.jsonl").write_text("\n".join(json.dumps(l, ensure_ascii=False) for l in lignes) + "\n", encoding="utf-8")
    for nom, f in (("vides", lambda l: l["categorie"] == "empty"), ("animaux", lambda l: l["categorie"] != "empty")):
        sel = [l["image_entiere"] for l in lignes if f(l)]
        (a.dossier / f"liste_{nom}.json").write_text(json.dumps({"images": sel}, indent=1), encoding="utf-8")
    nv = [l for l in lignes if l["categorie"] == "empty"]
    print(f"{len(nv)} vides sur {len({l['site'] for l in nv})} sites ; {len(lignes) - len(nv)} avec animal sur "
          f"{len({l['site'] for l in lignes if l['categorie'] != 'empty'})} sites")


if __name__ == "__main__":
    main()
