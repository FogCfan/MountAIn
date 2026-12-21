#!/usr/bin/env python3
"""Diaporama de démonstration filmé par la caméra de la carte.

La caméra MT9M114 filme l'écran du PC ; le détecteur 512 ne voit que le **carré central** de la trame 1280×720
(cf. cpp/pipeline_dual/camera_resize.cpp : cropW = srcH = 720, x0 = 280). Chaque image est donc posée, entière
(bandes noires, comme le mode « bandes » de `demo_preparer.py` qui a servi à la référence PC), dans un carré de
côté = hauteur de l'écran, centré. Aucun texte dans ce carré pendant une image ; légendes dans les bandes latérales.

Produit dans artifacts/demo/diaporama/ : index.html (autonome, images copiées dans images/), diaporama.mp4 (si un
encodeur est déjà présent : ffmpeg dans le PATH, sinon rien), et, avec --captures, des PNG de contrôle.

Usage : python scripts/demo/diaporama.py [--toutes] [--duree 5] [--sans-video] [--captures DOSSIER]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RACINE = Path(__file__).resolve().parents[2]
DEMO = RACINE / "artifacts" / "demo"
SORTIE = DEMO / "diaporama"

ESPECES = {"ecureuil": "écureuil", "lievre": "lièvre"}
LICENCES = {"cc-by": "CC BY", "cc0": "CC0", "cdla-permissive-1.0": "CDLA-Permissive-1.0"}
# échecs assumés (SELECTION.md) : numéros d'image
ECHECS = {2, 24, 44}


# ---------------------------------------------------------------- données

def _reparer(s: str) -> str:
    """CREDITS.md contient du texte UTF-8 relu en cp1252 (« HiÃŸ ») : on le répare quand c'est possible."""
    def octet(c: str) -> bytes:
        try:
            return c.encode("cp1252")
        except UnicodeEncodeError:
            return c.encode("latin-1") if ord(c) < 256 else b"?"
    try:
        return b"".join(octet(c) for c in s).decode("utf-8")
    except UnicodeDecodeError:
        return s


def lire_credits() -> dict[str, dict]:
    """Table de CREDITS.md : fichier -> {auteur, licence, espece_col}."""
    res: dict[str, dict] = {}
    for ligne in (DEMO / "CREDITS.md").read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\| \d\d_", ligne):
            continue
        c = [x.strip() for x in ligne.strip().strip("|").split("|")]
        auteur = _reparer(c[2])
        auteur = re.sub(r"^\(c\)\s*", "© ", auteur)
        auteur = re.sub(r",? ?some rights reserved \((CC BY|CC0)\)", "", auteur)
        if auteur.lower().startswith("no rights reserved"):
            auteur = "auteur non renseigné"
        res[c[0]] = {"auteur": auteur, "licence": LICENCES.get(c[3].lower(), c[3]), "attendu_col": c[1], "url": c[4]}
    return res


def lire_sequence() -> list[str]:
    return [Path(l.strip()).name for l in (DEMO / "sequence_video.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def attendu(nom: str) -> str:
    parts = nom.split("_")
    cat = parts[1]
    if cat == "vide":
        return "scène vide : aucune espèce attendue"
    if cat == "agouti":
        return "hors liste (agouti) : rejet attendu"
    if cat == "multi":
        return "deux oiseaux (hors liste), de nuit"
    return "Attendu : " + ESPECES.get(cat, cat)


def construire(toutes: bool) -> list[dict]:
    credits = lire_credits()
    toutes_img = sorted(p.name for p in (DEMO / "images").glob("*.jpg"))
    if toutes:
        ordre = toutes_img
    else:
        ordre = lire_sequence()
        # quelques scènes vides en plus, intercalées (celles qui ne sont pas déjà dans la séquence)
        vides = [n for n in toutes_img if "_vide_" in n and n not in ordre]
        for k, v in enumerate(vides):
            ordre.insert(min(len(ordre), 5 + 7 * k), v)
    manquants = [n for n in ordre if n not in credits or not (DEMO / "images" / n).exists()]
    if manquants:
        sys.exit(f"images ou crédits manquants : {manquants}")
    slides = [{"type": "mire"}]
    for n in ordre:
        c = credits[n]
        num = int(n[:2])
        slides.append({"type": "image", "fichier": n, "num": num, "attendu": attendu(n),
                       "credit": f"{c['auteur']} · {c['licence']}", "auteur": c["auteur"], "licence": c["licence"],
                       "url": c["url"], "echec": num in ECHECS})
    slides.append({"type": "credits"})
    return slides


def lignes_credits(slides: list[dict]) -> list[str]:
    ims = sorted((s for s in slides if s["type"] == "image"), key=lambda s: s["num"])
    return [f"{s['num']:02d}  {s['auteur']} · {s['licence']}" for s in ims]


TEXTE_LICENCES = [
    "Images iNaturalist (jeu inat/faune) : CC BY ou CC0 ; l'attribution est celle de chaque ligne.",
    "Images pièges photographiques : Missouri Camera Traps (LILA BC), CDLA-Permissive-1.0.",
    "Chaîne de détection MegaDetector v6 (YOLOv10-c), classifieur MobileNetV2, Eclipse AIDGE, carte Alif Ensemble E7.",
    "Vidéo publiée sous CC BY 4.0. Crédits complets : artifacts/demo/CREDITS.md.",
]

# ---------------------------------------------------------------- HTML

HTML = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>Diaporama MountAIn</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{margin:0;height:100%;background:#000;color:#bbb;font-family:Arial,Helvetica,sans-serif;overflow:hidden;cursor:default}
body.sanscurseur{cursor:none}
#carre{position:absolute;top:0;left:50%;height:100vh;width:100vh;transform:translateX(-50%);background:#000;overflow:hidden}
#carre img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none}
#carre svg{position:absolute;inset:0;width:100%;height:100%;display:none}
.bande{position:absolute;top:0;height:100vh;width:calc((100vw - 100vh)/2);box-sizing:border-box;padding:2vh 1.2vw;font-size:clamp(11px,1.7vh,20px);line-height:1.35;display:flex;flex-direction:column;justify-content:flex-end;overflow:hidden}
#g{left:0}#d{right:0;text-align:right}
.masque .bande{visibility:hidden}
.petit{opacity:.6;font-size:.85em}
#credits{position:absolute;inset:0;display:none;padding:3vh 3vw;box-sizing:border-box;color:#ccc;overflow:hidden}
#credits h1{font-size:3vh;margin:0 0 1vh;color:#fff}
#credits ul{columns:3;column-gap:2vw;list-style:none;margin:1vh 0;padding:0;font-size:1.55vh;line-height:1.45}
#credits p{font-size:1.9vh;margin:.6vh 0}
@media (max-aspect-ratio:13/10){.bande{display:none}}
</style></head><body>
<div id="carre"><img id="im" alt=""><svg id="mire" viewBox="0 0 720 720" preserveAspectRatio="none"></svg></div>
<div class="bande" id="g"></div><div class="bande" id="d"></div>
<div id="credits"></div>
<script>
const SLIDES=__SLIDES__, CREDITS=__CREDITS__, LICENCES=__LICENCES__;
let i=0, dur=__DUREE__, jeu=false, timer=null;
const $=id=>document.getElementById(id);
function mire(){
  let s='<rect width="720" height="720" fill="#000"/>';
  for(let k=1;k<12;k++){const p=k*60;s+=`<line x1="${p}" y1="0" x2="${p}" y2="720" stroke="#fff" stroke-opacity=".13"/><line x1="0" y1="${p}" x2="720" y2="${p}" stroke="#fff" stroke-opacity=".13"/>`}
  s+='<line x1="360" y1="0" x2="360" y2="720" stroke="#fff" stroke-opacity=".35"/><line x1="0" y1="360" x2="720" y2="360" stroke="#fff" stroke-opacity=".35"/>';
  s+='<circle cx="360" cy="360" r="180" fill="none" stroke="#fff" stroke-opacity=".3"/><circle cx="360" cy="360" r="6" fill="none" stroke="#fff"/>';
  s+='<rect x="2" y="2" width="716" height="716" fill="none" stroke="#fff" stroke-width="4"/>';
  const cs=[[0,0,'#f33'],[720,0,'#3f3'],[0,720,'#38f'],[720,720,'#ff3']];
  for(const [x,y,c] of cs){const sx=x?-1:1, sy=y?-1:1;
    s+=`<path d="M${x} ${y+sy*90}V${y}H${x+sx*90}" fill="none" stroke="${c}" stroke-width="12"/><rect x="${x+sx*28-(sx<0?28:0)}" y="${y+sy*28-(sy<0?28:0)}" width="28" height="28" fill="${c}"/>`}
  $('mire').innerHTML=s;
}
function legende(s){
  const g=$('g'), d=$('d');
  if(s.type==='mire'){
    g.innerHTML='<div>Cadrage</div><div class="petit">Le carré central (720 × 720 de la trame 1280 × 720) est la seule zone vue par le détecteur.</div>';
    d.innerHTML='<div class="petit">Espace : lancer / pause<br>← → : image<br>↑ ↓ : durée ('+dur+' s)<br>F : plein écran<br>C : légendes</div>';
  } else if(s.type==='image'){
    g.innerHTML='<div>'+s.attendu+'</div><div class="petit">'+s.num.toString().padStart(2,'0')+' · '+i+' / '+(SLIDES.length-2)+'</div>';
    d.innerHTML='<div class="petit">'+s.credit+'</div>';
  } else {g.innerHTML='';d.innerHTML='';}
}
function montrer(){
  const s=SLIDES[i];
  $('im').style.display=s.type==='image'?'block':'none';
  $('mire').style.display=s.type==='mire'?'block':'none';
  $('carre').style.display=s.type==='credits'?'none':'block';
  $('credits').style.display=s.type==='credits'?'block':'none';
  if(s.type==='image') $('im').src='images/'+s.fichier;
  legende(s);
}
function aller(n){i=Math.max(0,Math.min(SLIDES.length-1,n));montrer();arm();}
function arm(){clearTimeout(timer);
  if(jeu&&SLIDES[i].type!=='mire'&&i<SLIDES.length-1)timer=setTimeout(()=>aller(i+1),dur*1000);
  else if(jeu&&SLIDES[i].type==='mire')timer=setTimeout(()=>aller(i+1),3000);
  else if(i>=SLIDES.length-1)jeu=false;}
document.addEventListener('keydown',e=>{
  if(e.key==='ArrowRight'||e.key==='PageDown')aller(i+1);
  else if(e.key==='ArrowLeft'||e.key==='PageUp')aller(i-1);
  else if(e.key==='Home')aller(0);
  else if(e.key==='End')aller(SLIDES.length-1);
  else if(e.key===' '){e.preventDefault();jeu=!jeu;arm();}
  else if(e.key==='ArrowUp'){dur=Math.min(60,dur+1);legende(SLIDES[i]);arm();}
  else if(e.key==='ArrowDown'){dur=Math.max(1,dur-1);legende(SLIDES[i]);arm();}
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();}
  else if(e.key==='c'||e.key==='C'){document.body.classList.toggle('masque');}
});
let tm;document.addEventListener('mousemove',()=>{document.body.classList.remove('sanscurseur');clearTimeout(tm);tm=setTimeout(()=>document.body.classList.add('sanscurseur'),2000)});
$('credits').innerHTML='<h1>Crédits</h1><ul>'+CREDITS.map(l=>'<li>'+l+'</li>').join('')+'</ul>'+LICENCES.map(l=>'<p>'+l+'</p>').join('');
mire();montrer();
</script></body></html>
"""


def ecrire_html(slides: list[dict], duree: int) -> int:
    img_dir = SORTIE / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for f in img_dir.glob("*.jpg"):
        f.unlink()
    n = 0
    for s in slides:
        if s["type"] == "image":
            shutil.copy2(DEMO / "images" / s["fichier"], img_dir / s["fichier"])
            n += 1
    js = lambda o: json.dumps(o, ensure_ascii=False).replace("</", "<\\/")
    pour_html = [{k: (html.escape(v) if isinstance(v, str) and k in ("attendu", "credit") else v) for k, v in s.items()} for s in slides]
    page = (HTML.replace("__SLIDES__", js(pour_html))
            .replace("__CREDITS__", js([html.escape(l) for l in lignes_credits(slides)]))
            .replace("__LICENCES__", js([html.escape(l) for l in TEXTE_LICENCES]))
            .replace("__DUREE__", str(duree)))
    (SORTIE / "index.html").write_text(page, encoding="utf-8")
    return n


# ---------------------------------------------------------------- rendu PIL (vidéo et captures)

def police(taille: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for nom in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            pass
    return ImageFont.load_default()


def _texte_bas(d: ImageDraw.ImageDraw, x: int, y_bas: int, largeur: int, lignes: list[tuple[str, int, int]], droite=False):
    """Écrit des (texte, taille, gris) empilés vers le haut depuis y_bas, avec retour à la ligne."""
    for txt, taille, gris in reversed(lignes):
        f = police(taille)
        mots, cur, out = txt.split(), "", []
        for m in mots:
            t = (cur + " " + m).strip()
            if d.textlength(t, font=f) <= largeur:
                cur = t
            else:
                out.append(cur)
                cur = m
        out.append(cur)
        for l in reversed(out):
            y_bas -= int(taille * 1.35)
            w = d.textlength(l, font=f)
            d.text((x + (largeur - w if droite else 0), y_bas), l, font=f, fill=(gris,) * 3)
        y_bas -= int(taille * 0.4)


def rendre(s: dict, credits_l: list[str], W=1920, H=1080, legendes=True, duree=5) -> Image.Image:
    im = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    x0 = (W - H) // 2
    marge = max(12, W // 80)
    bande = x0 - 2 * marge
    if s["type"] == "image":
        src = Image.open(DEMO / "images" / s["fichier"]).convert("RGB")
        f = H / max(src.size)
        nw, nh = round(src.width * f), round(src.height * f)
        im.paste(src.resize((nw, nh), Image.LANCZOS), (x0 + (H - nw) // 2, (H - nh) // 2))
        if legendes and bande > 80:
            t = max(14, H // 50)
            _texte_bas(d, marge, H - marge, bande, [(s["attendu"], t, 190), (f"{s['num']:02d}", int(t * .85), 110)])
            _texte_bas(d, x0 + H + marge, H - marge, bande, [(s["credit"], int(t * .85), 110)], droite=True)
    elif s["type"] == "mire":
        k = H / 720
        P = lambda x, y: (x0 + x * k, y * k)
        for j in range(1, 12):
            c = (34, 34, 34)
            d.line([P(j * 60, 0), P(j * 60, 720)], fill=c)
            d.line([P(0, j * 60), P(720, j * 60)], fill=c)
        d.line([P(360, 0), P(360, 720)], fill=(90, 90, 90))
        d.line([P(0, 360), P(720, 360)], fill=(90, 90, 90))
        d.ellipse([*P(180, 180), *P(540, 540)], outline=(76, 76, 76))
        d.ellipse([*P(354, 354), *P(366, 366)], outline=(255, 255, 255))
        d.rectangle([x0, 0, x0 + H - 1, H - 1], outline=(255, 255, 255), width=4)
        for (x, y, c) in ((0, 0, (255, 51, 51)), (720, 0, (51, 255, 51)), (0, 720, (51, 136, 255)), (720, 720, (255, 255, 51))):
            sx, sy = (1 if x == 0 else -1), (1 if y == 0 else -1)
            d.line([P(x, y + sy * 90), P(x, y), P(x + sx * 90, y)], fill=c, width=12)
            ax, ay = P(x + sx * 28, y + sy * 28)
            bx, by = P(x + sx * 56, y + sy * 56)
            d.rectangle([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], fill=c)
        if legendes and bande > 80:
            t = max(14, H // 50)
            _texte_bas(d, marge, H - marge, bande, [("Cadrage", t, 190), ("Le carré central (720 × 720 de la trame 1280 × 720) est la seule zone vue par le détecteur.", int(t * .85), 110)])
    else:  # générique
        t = H // 30
        y = H // 14
        d.text((W // 20, y), "Crédits", font=police(int(t * 1.3)), fill=(255, 255, 255))
        y += int(t * 2.2)
        n = len(credits_l)
        colonnes = 3
        par = -(-n // colonnes)
        tf = max(12, H // 62)
        f = police(tf)
        cw = (W - W // 10) // colonnes
        for idx, l in enumerate(credits_l):
            c, r = divmod(idx, par)
            d.text((W // 20 + c * cw, y + int(r * tf * 1.5)), l, font=f, fill=(200, 200, 200))
        y += int(par * tf * 1.5) + tf
        for l in TEXTE_LICENCES:
            d.text((W // 20, y), l, font=police(int(tf * 1.15)), fill=(190, 190, 190))
            y += int(tf * 1.9)
    return im


def trouver_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def codec_dispo(ff: str) -> str | None:
    out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    for c in ("libx264", "mpeg4"):
        if re.search(rf"\s{c}\s", out):
            return c
    return None


def faire_video(slides: list[dict], duree: int) -> str:
    ff = trouver_ffmpeg()
    if not ff:
        return "aucun encodeur (ffmpeg absent du PATH) : HTML seul"
    codec = codec_dispo(ff)
    if not codec:
        return "ffmpeg présent mais sans libx264 ni mpeg4 : HTML seul"
    cl = lignes_credits(slides)
    with tempfile.TemporaryDirectory(prefix="diapo_") as tmp:
        tmp = Path(tmp)
        liste = []
        for k, s in enumerate(slides):
            p = tmp / f"{k:03d}.png"
            rendre(s, cl).save(p)
            dur = 3 if s["type"] == "mire" else (10 if s["type"] == "credits" else duree)
            liste.append(f"file '{p.as_posix()}'\nduration {dur}")
        liste.append(f"file '{(tmp / f'{len(slides) - 1:03d}.png').as_posix()}'")
        (tmp / "liste.txt").write_text("\n".join(liste), encoding="utf-8")
        out = SORTIE / "diaporama.mp4"
        opts = ["-c:v", codec, "-q:v", "3"] if codec == "mpeg4" else ["-c:v", codec, "-crf", "20", "-preset", "medium"]
        r = subprocess.run([ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(tmp / "liste.txt"),
                            "-vf", "fps=10,format=yuv420p", *opts, "-movflags", "+faststart", str(out)], capture_output=True, text=True)
        if r.returncode:
            return "échec ffmpeg : " + r.stderr[-300:]
    return f"produit ({codec}, {out.stat().st_size // 1024} Kio)"


def captures(slides: list[dict], dossier: Path) -> list[Path]:
    dossier.mkdir(parents=True, exist_ok=True)
    gi = dossier / ".gitignore"
    if not gi.exists():
        gi.write_text("*\n")
    cl = lignes_credits(slides)
    choix = [("diaporama_mire", slides[0]), ("diaporama_image", next(s for s in slides if s["type"] == "image")),
             ("diaporama_credits", slides[-1])]
    res = []
    for nom, s in choix:
        p = dossier / f"{nom}.png"
        rendre(s, cl).resize((1280, 720), Image.LANCZOS).save(p)
        res.append(p)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--toutes", action="store_true", help="les 52 images (sinon sequence_video.txt + vides)")
    ap.add_argument("--duree", type=int, default=5, help="secondes par image (défaut 5)")
    ap.add_argument("--sans-video", action="store_true")
    ap.add_argument("--captures", type=Path, default=None, help="dossier des PNG de contrôle")
    a = ap.parse_args()
    SORTIE.mkdir(parents=True, exist_ok=True)
    slides = construire(a.toutes)
    n = ecrire_html(slides, a.duree)
    print(f"index.html : {n} images copiées dans {SORTIE / 'images'}")
    if a.captures:
        for p in captures(slides, a.captures):
            print("capture", p)
    mp4 = SORTIE / "diaporama.mp4"
    if a.sans_video:
        print("vidéo : ignorée (--sans-video)")
    else:
        if mp4.exists():
            mp4.unlink()
        print("vidéo :", faire_video(slides, a.duree))


if __name__ == "__main__":
    main()
