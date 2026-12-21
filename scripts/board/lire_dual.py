"""Lecture par la J-Link du bi-cœur en marche (g_dual, g_stats, g_chain du HP) : N lectures espacées -> JSON.

    source scripts/board/env.sh
    python scripts/board/lire_dual.py --axf artifacts/firmware/<dossier>/pipeline_dual_hp.axf --n 40 --pause-ms 400

La carte n'est pas arrêtée (lecture à chaud) ; le verrou de la carte est pris pour la durée de la lecture.
Chaque lecture donne la dernière valeur de `e2e_us`, `rtt_us`, etc. : on ne garde que les lectures où `hp_collected`
a changé (une valeur par réponse du HE), pour ne pas compter deux fois la même image. Sans animal, le HE n'est jamais
sollicité : `e2e_us` n'est alors pas mis à jour (valeur du dernier animal, ou 0) et est rapporté à part.
"""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selftest_chain import decoder_resultat, lire, symboles  # noqa: E402

from mountain import carte  # noqa: E402

DUAL = "magic version hp_boot he_ready sync_mode he_arena he_served rtt_us patch_side crop_margin he_rejected he_classified he_boot he_boot_ms he_ready_boot he_stale".split()
STATS = "frame capture_ms preprocess_ms npu_ms decode_us draw_ms loop_ms fps_x10 detections arena_used".split()
HP = "hp_posted hp_collected hp_stalls hp_stall_us_max e2e_us e2e_us_max hp_crop_us hp_dropped".split()
NB, LOGITS = 5, 16
CYCLES_PAR_MS = 400_000  # horloge du M55-HP : 400 MHz
# tprof2/tprof3 ne sont une durée qu'une fois la phase finie ; en cours de phase, la lecture donne l'horodatage de
# début (compteur 32 bits, jusqu'à 2^32 / 400 000 ms = 10 737 ms). Une durée ne peut pas dépasser la période de boucle
# (~183 ms) : au-delà de ce plafond, la valeur est un horodatage et on la rejette.
PLAFOND_TPROF_MS = 200.0


def resume_tprof(rows, champ):
    vals = [r[champ] for r in rows if champ in r]
    ok = [v for v in vals if v <= PLAFOND_TPROF_MS]
    res = resume(ok) or {"n": 0}
    res["lectures_brutes"] = len(vals)
    res["rejetees_au_dessus_du_plafond"] = len(vals) - len(ok)
    return res


def resume(valeurs):
    return {"moyenne": round(statistics.fmean(valeurs), 2), "min": min(valeurs), "max": max(valeurs), "n": len(valeurs)} if valeurs else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--axf", type=Path, required=True, help="pipeline_dual_hp.axf du firmware flashé (symboles)")
    ap.add_argument("--n", type=int, default=40, help="nombre de lectures")
    ap.add_argument("--pause-ms", type=int, default=400)
    ap.add_argument("--sortie", type=Path, help="fichier JSON de sortie (sinon stdout)")
    ap.add_argument("--quoi", default="lecture g_dual/g_stats/g_chain")
    a = ap.parse_args()
    s = symboles(a.axf)
    zones = [("dual", s["g_dual"][0], 0x60), ("stats", s["g_stats"][0], 0x28), ("chain", s["g_chain"][0], s["g_chain"][1])]
    # tprof2 / tprof3 : cycles SysTick du recadrage et du redimensionnement de la capture (SDK, image_processing.c),
    # remis à jour à chaque image. Absents d'un firmware qui ne les a pas : on les saute.
    DT = ("tours sync echecs hook_us hook_us_max attente_us attente_us_max cam_us depasse draw_sautes "
          "capture_us capture_us_min capture_us_max tampon_courant").split()
    if "g_dt_stats" in s:   # double tampon (DUAL_DOUBLE_TAMPON)
        zones += [("dt", s["g_dt_stats"][0], 4 * len(DT))]
    tprofs = [(nom, s[nom][0], 4) for nom in ("tprof2", "tprof3") if nom in s]
    zones += tprofs
    with carte.verrou(a.quoi, attente=900):
        lectures = lire("AE722F80F55D5_HP", zones, repetitions=a.n, pause_ms=a.pause_ms)
    rows = []
    for r in lectures:
        d = struct.unpack_from("<24I", r["dual"])
        row = dict(zip(DUAL, d[:16]))
        row.update(dict(zip(HP, d[16:24])))
        row.update(dict(zip(STATS, struct.unpack("<10I", r["stats"]))))
        if "dt" in r:
            row.update({"dt_" + k: v for k, v in zip(DT, struct.unpack(f"<{len(DT)}I", r["dt"]))})
        row["chain"] = decoder_resultat(r["chain"], 0, NB, LOGITS)
        if "tprof2" in r:
            row["recadrage_cam_ms"] = struct.unpack("<I", r["tprof2"])[0] / CYCLES_PAR_MS
        if "tprof3" in r:
            row["redim_cam_ms"] = struct.unpack("<I", r["tprof3"])[0] / CYCLES_PAR_MS
        rows.append(row)
    # une valeur par réponse du HE
    vues, uniques = set(), []
    for row in rows:
        if row["hp_collected"] not in vues:
            vues.add(row["hp_collected"])
            uniques.append(row)
    der = rows[-1]
    ch = der["chain"]
    n = ch["detections"]
    sortie = {
        "firmware_axf": str(a.axf), "lectures": len(rows), "reponses_distinctes": len(uniques),
        "images_couvertes": rows[-1]["frame"] - rows[0]["frame"],
        "e2e_us": resume([u["e2e_us"] for u in uniques if u["e2e_us"]]),
        "e2e_us_max_firmware": der["e2e_us_max"],
        "rtt_us": resume([u["rtt_us"] for u in uniques if u["rtt_us"]]),
        "classification_he_us": resume([u["chain"]["classifieur_us"] for u in uniques if u["chain"]["classifieur_us"]]),
        "recadrage_hp_us": resume([u["hp_crop_us"] for u in uniques if u["hp_crop_us"]]),
        "tour_ms": resume([r["loop_ms"] for r in rows if r["loop_ms"]]),
        "img_s": resume([r["fps_x10"] / 10 for r in rows if r["fps_x10"]]),
        "detecteur_ms": resume([r["npu_ms"] for r in rows if r["npu_ms"]]),
        "capture_ms": resume([r["capture_ms"] for r in rows]),
        "preprocess_ms": resume([r["preprocess_ms"] for r in rows]),
        "recadrage_cam_ms": resume_tprof(rows, "recadrage_cam_ms"),
        "redim_cam_ms": resume_tprof(rows, "redim_cam_ms"),
        "draw_ms": resume([r["draw_ms"] for r in rows]),
        **({"dt": {
            "hook_us": resume([r["dt_hook_us"] for r in rows]), "attente_us": resume([r["dt_attente_us"] for r in rows]),
            "cam_us": resume([r["dt_cam_us"] for r in rows]),
            "sync": der["dt_sync"], "echecs": der["dt_echecs"], "depasse": der["dt_depasse"],
            "attente_us_max": der["dt_attente_us_max"], "hook_us_max": der["dt_hook_us_max"],
            "tampons_distincts": len({r["dt_tampon_courant"] for r in rows})}} if "dt_tours" in der else {}),
        "hp_stalls": der["hp_stalls"], "hp_stall_us_max": der["hp_stall_us_max"], "hp_dropped": der["hp_dropped"],
        "hp_posted": der["hp_posted"], "hp_collected": der["hp_collected"], "he_served": der["he_served"], "he_rejected": der.get("he_rejected"), "he_classified": der.get("he_classified"),
        "he_boot": der.get("he_boot"), "he_boot_ms": der.get("he_boot_ms"), "he_ready_boot": der.get("he_ready_boot"), "he_stale": der.get("he_stale"),
        "detections_derniere_image": n,
        "especes_derniere_image": [(int(ch["especes"][i]), round(float(ch["scores_especes"][i]), 3)) for i in range(min(n, NB))],
        "boites_derniere_image": [[round(float(x), 1) for x in ch["boites"][i]] for i in range(min(n, NB))],
    }
    texte = json.dumps(sortie, ensure_ascii=False, indent=1)
    if a.sortie:
        a.sortie.write_text(texte, encoding="utf-8")
    print(texte)
    return 0


if __name__ == "__main__":
    sys.exit(main())
