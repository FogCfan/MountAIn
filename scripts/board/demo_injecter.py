#!/usr/bin/env python3
"""Injecte des images JPEG 512 × 512 dans le HP en mode démo (-DDUAL_DEMO=ON, format 2 JPEG), par la J-Link, cœur en
marche. Protocole : cpp/pipeline_dual/demo_feed.h.

    source scripts/board/env.sh
    python scripts/board/carte.py executer --quoi "démo JPEG" -- "$(pwd -W)/.venv/Scripts/python.exe" \\
        scripts/board/demo_injecter.py --axf artifacts/firmware/demo-512-v6.7-2026-12-20/pipeline_dual_hp.axf \\
        --images artifacts/demo/images --cadence 0.8 --boucle --n 20 --json artifacts/res/demo_injection.json

Les adresses de `g_demo` (symbole de l'.axf) et des deux emplacements (`slot_adr[]`, lus dans `g_demo` par la J-Link) ne
sont jamais codées en dur. Par image : une session J-Link qui écrit le JPEG (`loadbin … noreset`), puis `taille[slot]`,
`format[slot]` et `seq[slot]` EN DERNIER, attend `--attente-ms` puis relit `g_demo` (et `g_stats`, `g_dual`,
`g_dt_stats` ; `g_chain` avec `--chaine`). Règle du PC : n'écrire que dans l'emplacement qui n'est pas `courant` et
seulement quand `seq_lu` = dernier `seq` publié (sinon la session se répète après une relecture).
Entrées acceptées : JPEG/PNG (mis en 512 × 512 par `demo_preparer.py`), `.rgb` brut 512 × 512 × 3 (selftest).
"""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import subprocess
import signal
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from demo_preparer import COTE, MAX_OCTETS, QUALITE, encoder, preparer  # noqa: E402
from demo_comparer import CLASSES  # noqa: E402
from selftest_chain import decoder_resultat, symboles  # noqa: E402

from mountain import carte  # noqa: E402

DEVICE = "AE722F80F55D5_HP"
DEMO_MAGIC = 0x44454D4F
DEMO_AUCUN = 0xFFFFFFFF
DEMO_JPEG = 2
# DemoCtl (demo_feed.h), mots de 32 bits dans l'ordre
DEMO = ("magic version largeur hauteur slot_octets slot_adr0 slot_adr1 seq0 seq1 format0 format1 taille0 taille1 "
        "force_camera seq_lu courant traitees nouvelles camera erreurs derniere_erreur decode_us decode_us_max "
        "decodees sautees").split()   # « sautees » absent des builds antérieurs au mode démo JPEG (g_demo de 96 o)
STATS = "frame capture_ms preprocess_ms npu_ms decode_us draw_ms loop_ms fps_x10 detections arena_used".split()
DT = ("tours sync echecs hook_us hook_us_max attente_us attente_us_max cam_us depasse draw_sautes "
      "capture_us capture_us_min capture_us_max tampon_courant").split()
DUAL = ("magic version hp_boot he_ready sync_mode he_arena he_served rtt_us patch_side crop_margin he_rejected "
        "he_classified he_boot he_boot_ms he_ready_boot he_stale hp_posted hp_collected hp_stalls hp_stall_us_max "
        "e2e_us e2e_us_max hp_crop_us hp_dropped").split()
NB, LOGITS = 5, 16
EXT = {".jpg", ".jpeg", ".png", ".rgb"}


class Carte:
    """Accès J-Link au bi-cœur démo : adresses d'après l'.axf, relectures de g_demo & co."""

    def __init__(self, axf: Path, vitesse: int = 4000):
        s = symboles(axf)
        manque = [n for n in ("g_demo", "g_chain", "g_stats", "g_dual") if n not in s]
        if manque:
            sys.exit(f"{axf} : symboles absents ({', '.join(manque)}) : est-ce bien un HP -DDUAL_DEMO=ON ?")
        self.s = s
        self.vitesse = vitesse
        self.n_demo = min(s["g_demo"][1] // 4, len(DEMO))
        self.zones = [("demo", s["g_demo"][0], 4 * self.n_demo), ("stats", s["g_stats"][0], 4 * len(STATS)),
                      ("dual", s["g_dual"][0], 4 * len(DUAL))]
        if "g_dt_stats" in s:
            self.zones.append(("dt", s["g_dt_stats"][0], 4 * len(DT)))
        self.zone_chain = ("chain", s["g_chain"][0], s["g_chain"][1])

    def session(self, commandes: list[str], zones: list, tmp: Path, tag: str) -> tuple[dict, str, float]:
        """Une session J-Link : `commandes`, puis relecture de `zones` (savebin). Rend (octets par zone, sortie, durée s)."""
        script = tmp / f"{tag}.jlink"
        lignes = ["connect"] + commandes
        lignes += [f"savebin {tmp / (tag + '_' + nom + '.bin')}, 0x{adr:08X}, 0x{n:X}" for nom, adr, n in zones]
        script.write_text("\n".join(lignes + ["exit"]) + "\n")
        cmd = [carte.jlink_exe(), "-NoGui", "1", "-device", DEVICE, "-if", "SWD", "-speed", str(self.vitesse),
               "-autoconnect", "1", "-CommandFile", str(script)]
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        dt = time.perf_counter() - t0
        lu = {}
        for nom, _, n in zones:
            f = tmp / f"{tag}_{nom}.bin"
            if f.exists() and f.stat().st_size == n:
                lu[nom] = f.read_bytes()
            f.unlink(missing_ok=True)
        if len(lu) != len(zones):
            sys.exit("lecture J-Link incomplète : carte branchée ? HP sous tension (PD_DBSS) ?\n" + r.stdout[-1200:])
        return lu, r.stdout, dt

    def decoder(self, lu: dict) -> dict:
        d = dict(zip(DEMO, struct.unpack(f"<{self.n_demo}I", lu["demo"])))
        d.setdefault("sautees", 0)
        d["stats"] = dict(zip(STATS, struct.unpack(f"<{len(STATS)}I", lu["stats"])))
        d["dual"] = dict(zip(DUAL, struct.unpack(f"<{len(DUAL)}I", lu["dual"])))
        if "dt" in lu:
            d["dt"] = dict(zip(DT, struct.unpack(f"<{len(DT)}I", lu["dt"])))
        if "chain" in lu:
            c = decoder_resultat(lu["chain"], 0, NB, LOGITS)
            n = min(c["detections"], NB)
            d["chain"] = {"detections": c["detections"],
                          "boites": [[round(float(x), 1) for x in c["boites"][i]] for i in range(n)],
                          "especes": [int(c["especes"][i]) for i in range(n)],
                          "scores": [round(float(c["scores_especes"][i]), 3) for i in range(n)]}
        return d


def lister(entrees: list[str]) -> list[Path]:
    fichiers: list[Path] = []
    for e in entrees:
        p = Path(e)
        if p.is_dir():
            fichiers += sorted(f for f in p.iterdir() if f.suffix.lower() in EXT)
        elif p.exists():
            fichiers.append(p)
        else:
            sys.exit(f"image introuvable : {e}")
    if not fichiers:
        sys.exit("aucune image")
    return fichiers


def en_jpeg(chemin: Path, mode: str, qualite: int = QUALITE, max_octets: int = MAX_OCTETS) -> tuple[bytes, int]:
    if chemin.suffix.lower() == ".rgb":
        from PIL import Image
        brut = chemin.read_bytes()
        if len(brut) != COTE * COTE * 3:
            sys.exit(f"{chemin} : {len(brut)} octets, {COTE * COTE * 3} attendus (RGB888 512 × 512)")
        return encoder(Image.frombytes("RGB", (COTE, COTE), brut), qualite, max_octets)
    return preparer(chemin, mode, qualite, max_octets)


def main() -> int:
    signal.signal(signal.SIGINT, signal.default_int_handler)   # lancé en tâche de fond par bash, SIGINT serait ignoré
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--axf", type=Path, required=True, help="pipeline_dual_hp.axf du HP démo flashé (symboles)")
    ap.add_argument("--images", nargs="+", default=[], help="dossier(s) ou fichier(s) : jpg, png, rgb")
    ap.add_argument("--liste", type=Path, help="fichier texte : un chemin d'image par ligne (lignes vides et # ignorées)")
    ap.add_argument("--pause", type=float, default=0.0, help="arrêt supplémentaire (s) après chaque image, pour lire l'écran")
    ap.add_argument("--cadence", type=float, default=0.0, help="période minimale entre deux publications (s)")
    ap.add_argument("--boucle", action="store_true", help="reprendre la liste en boucle (avec --n ou --duree, sinon infini)")
    ap.add_argument("--n", type=int, help="nombre d'images injectées au plus")
    ap.add_argument("--duree", type=float, help="durée maximale (s)")
    ap.add_argument("--json", type=Path, help="journal JSON (une entrée par image + résumé)")
    ap.add_argument("--mode", choices=("bandes", "recadrer"), default="bandes")
    ap.add_argument("--attente-ms", type=int, default=200,
                    help="attente après publication avant la relecture (≥ 2 tours : l'image est prise, décodée)")
    ap.add_argument("--chaine", action="store_true", help="lire aussi g_chain (avec --attente-ms ≥ 800)")
    ap.add_argument("--qualite", type=int, default=QUALITE, help="qualité JPEG de départ (défaut 85)")
    ap.add_argument("--max-octets", type=int, default=MAX_OCTETS, help="taille maximale d'un JPEG (la qualité baisse sinon)")
    ap.add_argument("--verifier", action="store_true", help="relire chaque emplacement et le comparer au JPEG écrit")
    ap.add_argument("--vitesse", type=int, default=4000, help="vitesse SWD (kHz)")
    ap.add_argument("--rendre-camera", action="store_true", help="en fin de série, force_camera = 1")
    ap.add_argument("--quoi", default="démo JPEG : injection")
    a = ap.parse_args()
    a.attente_ms = max(a.attente_ms, 800) if a.chaine else a.attente_ms

    entrees = list(a.images)
    if a.liste:
        entrees += [l.strip() for l in a.liste.read_text(encoding="utf-8").splitlines()
                    if l.strip() and not l.strip().startswith("#")]
    if not entrees:
        sys.exit("aucune image : --images ou --liste")
    fichiers = lister(entrees)
    t_prep = time.perf_counter()
    jpegs: dict[Path, tuple[bytes, int]] = {}
    for f in fichiers:
        jpegs[f] = en_jpeg(f, a.mode, a.qualite, a.max_octets)
        if len(jpegs[f][0]) > 1.6 * a.max_octets:
            print(f"avertissement : {f.name} fait {len(jpegs[f][0])} o", file=sys.stderr)
    print(f"{len(fichiers)} image(s) préparée(s) en {time.perf_counter() - t_prep:.1f} s", flush=True)

    c = Carte(a.axf, a.vitesse)
    journal: list[dict] = []
    with carte.verrou(a.quoi, attente=900), tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        # 1. g_demo initialisé par le HP (magic en dernier), adresses des emplacements lues sur la carte
        etat = None
        for _ in range(40):
            lu, _, _ = c.session([], c.zones, tmp, "init")
            etat = c.decoder(lu)
            if etat["magic"] == DEMO_MAGIC:
                break
            time.sleep(0.5)
        if etat is None or etat["magic"] != DEMO_MAGIC:
            sys.exit(f"g_demo non initialisé (magic 0x{etat['magic']:08X}) : le HP tourne-t-il, est-ce le HP démo ?")
        if etat["version"] != 2:
            sys.exit(f"g_demo version {etat['version']} : version 2 (JPEG) attendue")
        if (etat["largeur"], etat["hauteur"]) != (COTE, COTE):
            sys.exit(f"le HP attend {etat['largeur']} × {etat['hauteur']}, pas {COTE} × {COTE}")
        slot_adr = [etat["slot_adr0"], etat["slot_adr1"]]
        capacite = etat["slot_octets"]
        print(f"g_demo @ 0x{c.s['g_demo'][0]:08X} ; emplacements 0x{slot_adr[0]:08X} et 0x{slot_adr[1]:08X} "
              f"({capacite} o), courant {etat['courant'] if etat['courant'] != DEMO_AUCUN else 'aucun'}, "
              f"seq {etat['seq0']}/{etat['seq1']}, seq_lu {etat['seq_lu']}", flush=True)
        for adr in slot_adr:
            if adr < 0x63000000 or adr + capacite > 0x64000000:
                sys.exit(f"emplacement 0x{adr:08X} hors SRAM8 : refusé")
        seq = max(etat["seq0"], etat["seq1"])
        dernier_publie = seq
        base = {k: etat[k] for k in ("traitees", "nouvelles", "camera", "erreurs", "decodees", "sautees")}
        base_dt = dict(etat.get("dt", {}))
        debut = t_pub = time.perf_counter()
        t_prec = None
        k = 0
        try:
          while True:
            if a.n is not None and k >= a.n:
                break
            if a.duree is not None and time.perf_counter() - debut >= a.duree:
                break
            if not a.boucle and k >= len(fichiers):
                break
            f = fichiers[k % len(fichiers)]
            octets = jpegs[f][0]
            if len(octets) > capacite:
                sys.exit(f"{f.name} : {len(octets)} o > emplacement ({capacite} o)")
            # 2. emplacement libre : pas `courant` ; seq_lu doit avoir rejoint le dernier seq publié
            for essai in range(60):
                if etat["seq_lu"] == dernier_publie:
                    break
                time.sleep(0.1)
                lu, _, _ = c.session([], c.zones, tmp, "gate")
                etat = c.decoder(lu)
            else:
                sys.exit(f"le HP n'a pas pris l'image seq {dernier_publie} (seq_lu {etat['seq_lu']}) en 6 s")
            courant = etat["courant"]
            if courant == DEMO_AUCUN:
                libre = 0 if etat["seq0"] <= etat["seq1"] else 1   # celui qui n'a pas reçu le dernier seq
            else:
                libre = 1 - courant
            reste = a.cadence - (time.perf_counter() - t_pub)
            if reste > 0:
                time.sleep(reste)
            seq += 1
            fichier = tmp / "image.bin"   # extension .bin : J-Link refuse « .jpg » (format de fichier inconnu)
            fichier.write_bytes(octets)
            adr_demo = c.s["g_demo"][0]
            mot = lambda nom: adr_demo + 4 * DEMO.index(nom)  # noqa: E731
            cmds = [f"loadbin {fichier}, 0x{slot_adr[libre]:08X} noreset",
                    f"w4 0x{mot(f'taille{libre}'):08X} 0x{len(octets):X}",
                    f"w4 0x{mot(f'format{libre}'):08X} 0x{DEMO_JPEG:X}",
                    f"w4 0x{mot(f'seq{libre}'):08X} 0x{seq:X}",     # EN DERNIER : publie l'image
                    f"Sleep {a.attente_ms}"]
            zones = c.zones + ([c.zone_chain] if a.chaine else [])
            verif = a.verifier or k == 0   # relecture de l'emplacement (toujours sur la première image)
            if verif:
                zones = zones + [("relu", slot_adr[libre], len(octets))]
            t0 = time.perf_counter()
            lu, sortie, t_session = c.session(cmds, zones, tmp, "pub")
            t_pub, t_prec = t0, t_pub if k else None
            ecriture_s = t_session - a.attente_ms / 1000
            etat = c.decoder(lu)
            dernier_publie = seq
            if "unsupported" in sortie or "ailed" in sortie or "rror" in sortie.split("J-Link>loadbin", 1)[-1]:
                sys.exit("loadbin a échoué :\n" + sortie.split("J-Link>loadbin", 1)[-1][:600])
            if verif and lu["relu"] != octets:
                sys.exit(f"relecture de l'emplacement {libre} (0x{slot_adr[libre]:08X}) différente de l'image écrite")
            journal.append({
                "k": k, "image": f.name, "slot": libre, "seq": seq, "octets": len(octets), "qualite": jpegs[f][1],
                "ecriture_s": round(ecriture_s, 3), "session_s": round(t_session, 3),
                "periode_s": round(t0 - t_prec, 3) if t_prec is not None else None,
                "pris": etat["seq_lu"] == seq, "courant": etat["courant"],
                "decode_us": etat["decode_us"], "decode_us_max": etat["decode_us_max"], "decodees": etat["decodees"], "sautees": etat["sautees"],
                "erreurs": etat["erreurs"], "derniere_erreur": etat["derniere_erreur"],
                "traitees": etat["traitees"], "nouvelles": etat["nouvelles"], "camera": etat["camera"],
                "loop_ms": etat["stats"]["loop_ms"], "npu_ms": etat["stats"]["npu_ms"],
                "detections": etat["stats"]["detections"], "hp_stalls": etat["dual"]["hp_stalls"],
                "hp_dropped": etat["dual"]["hp_dropped"], "he_classified": etat["dual"]["he_classified"],
                "depasse": etat.get("dt", {}).get("depasse"), "chain": etat.get("chain"),
            })
            e = journal[-1]
            print(f"[{k:3d}] {f.name[:34]:34s} {e['octets']:6d} o  écriture {e['ecriture_s']:.2f} s  "
                  f"decode {e['decode_us'] / 1000:.1f} ms  erreurs {e['erreurs']}  tour {e['loop_ms']} ms  "
                  f"pris {'oui' if e['pris'] else 'non'}", flush=True)
            if e["chain"]:
                ch = e["chain"]
                print("       g_chain : " + (", ".join(f"{CLASSES[s] if 0 <= s < len(CLASSES) else s} {sc}" for s, sc in
                                                      zip(ch["especes"], ch["scores"])) or "aucune détection")
                      + f" ({ch['detections']} détection(s))", flush=True)
            k += 1
            if a.pause > 0:
                time.sleep(a.pause)
                t_pub = time.perf_counter()
        except KeyboardInterrupt:
            print("\nCtrl-C : arrêt de l'injection, journal écrit", flush=True)
        if a.rendre_camera:
            c.session([f"w4 0x{c.s['g_demo'][0] + 4 * DEMO.index('force_camera'):08X} 0x1"], [], tmp, "cam")
        fin = time.perf_counter()

    if not journal:
        sys.exit("aucune image injectée")
    duree = fin - debut
    periodes = [e["periode_s"] for e in journal if e["periode_s"]]
    dec = [e["decode_us"] for e in journal]
    dernier = journal[-1]

    def r(v):
        return round(v, 3) if isinstance(v, float) else v

    resume = {
        "images": len(journal), "duree_s": r(duree),
        "img_s_global": r(len(journal) / duree),
        "periode_s": {"moyenne": r(statistics.fmean(periodes)), "min": min(periodes), "max": max(periodes)} if periodes else None,
        "img_s_periode_moyenne": r(1 / statistics.fmean(periodes)) if periodes else None,
        "ecriture_s_moyenne": r(statistics.fmean(e["ecriture_s"] for e in journal)),
        "octets_moyen": round(statistics.fmean(e["octets"] for e in journal)),
        "decode_us": {"moyenne_relevee": round(statistics.fmean(dec)), "dernier": dec[-1],
                      "max_firmware": dernier["decode_us_max"]},
        "erreurs": dernier["erreurs"] - base["erreurs"], "derniere_erreur": dernier["derniere_erreur"],
        "images_prises": sum(1 for e in journal if e["pris"]),
        "decodees": dernier["decodees"] - base["decodees"], "sautees": dernier["sautees"] - base["sautees"], "nouvelles": dernier["nouvelles"] - base["nouvelles"],
        "camera_servie": dernier["camera"] - base["camera"],
        "tour_ms": {"moyenne": r(statistics.fmean(e["loop_ms"] for e in journal)),
                    "min": min(e["loop_ms"] for e in journal), "max": max(e["loop_ms"] for e in journal)},
        "detecteur_ms": {"moyenne": r(statistics.fmean(e["npu_ms"] for e in journal))},
        "depasse_cumule": (dernier["depasse"] - base_dt.get("depasse", 0)) if dernier["depasse"] is not None else None,
        "dt_tours": (etat["dt"]["tours"] - base_dt.get("tours", 0)) if "dt" in etat else None,
        "hp_stalls": dernier["hp_stalls"], "hp_dropped": dernier["hp_dropped"],
    }
    sortie = {"axf": str(a.axf), "g_demo": f"0x{c.s['g_demo'][0]:08X}",
              "slot_adr": [f"0x{x:08X}" for x in slot_adr], "resume": resume, "images": journal}
    print(json.dumps(resume, ensure_ascii=False, indent=1))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if resume["erreurs"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
