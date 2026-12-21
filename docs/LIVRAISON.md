# Livraison : images du bi-cœur (v6.7, code gelé le 2026-12-20)

Ce document dit quelles images livrer, comment les reconstruire à l'identique, comment les programmer sur la carte,
ce qu'on doit voir, et ce qui reste limité. Les chiffres détaillés sont dans le README et dans
les `LISEZMOI.md` des dossiers d'archive.

## 1. Images livrées

Tous les sha256 ont été relus par `sha256sum` sur les fichiers des dossiers d'archive.

| Rôle | Fichier (dossier d'archive) | Taille (o) | Adresse MRAM | sha256 |
|---|---|---|---|---|
| **HP 512, configuration principale** | `artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20/pipeline_dual_hp.mram.bin` | 2 031 744 | `0x80008000` | `750109f73da16696c3f6a53fdb5f46817ce147e14f9746d8181727e63a8ad21c` |
| **HE, classifieur fond12** (commun au 512 et au 416) | `artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20/pipeline_dual_he.mram.bin` | 838 992 | `0x80300000` | `316a2b343cb97aa58357eeb8ad0d66fc483e38a5f68612253f0b406853290c73` |
| Variante d'essai 512 selftest (image d'essai 4-5 animaux, à la place de la caméra) | `artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20/selftest/pipeline_dual_hp.mram.bin` | 2 818 192 | `0x80008000` | `d3575b5f03f8da6c8bc1a83e0a4290b76eb24ecca90ec31c45ce9e2e861c6b06` |
| Annexe Rapide 416 v6.7 (HP) | `artifacts/firmware/rapide-416-v6.7-2026-12-20/hp_416.mram.bin` | 1 985 936 | `0x80008000` | `0ddf5bbf4ca49eda4c54659d215bc26abbbce2b203995862c7107d3e0075e00e` |
| Annexe Rapide 416 v6.7, selftest | `artifacts/firmware/rapide-416-v6.7-2026-12-20/hp_416_selftest.mram.bin` | 2 505 120 | `0x80008000` | `7972a7c39f9bc1dd7decb447045ca6f0deff142b4b33a6092b34ae15f1ada3ed` |

Le HE de l'annexe 416 est le même fichier que celui du 512 (`316a2b34…`, sha identique). Les `.axf` des mêmes dossiers
servent à `lire_dual.py --axf` et à `dual_mem_check.py`.

Image principale : HP 512 + HE. Les variantes selftest servent aux vidéos et aux mesures sans caméra ; elles ne
remplacent pas l'image principale.

## 2. Reconstruction (REQ-028)

Prérequis : l'environnement de la carte (GCC 13.3, CMake, Ninja, J-Link, SETOOLS) décrit dans
`docs/GUIDE_CARTE.md`. Le script ne charge pas `env.sh` : le lancer après `source scripts/board/env.sh`.

Commande unique, depuis la racine du dépôt :

```sh
source scripts/board/env.sh && bash scripts/dev/construire_livraison.sh
```

- **Durée** : environ 7 minutes (cinq builds à neuf, mesurés à 415 s le 2026-12-20).
- **Effets** : efface `build/livraison_*` (et leurs journaux) et rien d'autre, puis reconstruit HP 512, HP 512 selftest,
  HE, HP 416 et HP 416 selftest. Journaux : `build/livraison_<nom>.log`.
- **Contrôles** : taille et sha256 de chaque image comparés à l'archive correspondante (tableau affiché) ; puis
  `dual_mem_check.py` sur les couples (HP 512, HE) et (HP 416, HE) : aucun recouvrement en mémoire ni hors des bornes.
- **Sortie** : code 0 si tous les sha sont identiques et les contrôles passent ; code 1 sinon, avec la fin du journal de
  l'échec ; code 2 pour une mauvaise option.
- **Option `--seulement-512`** : ne construit ni ne contrôle les images 416 (durée réduite, non mesurée).

Les commandes cmake qu'enchaîne le script sont détaillées dans `docs/GUIDE_CARTE.md` §5.

## 3. Programmation de la carte

Sur ce poste, la voie à utiliser est le script du groupe, qui verrouille la carte, vérifie la MRAM et les
recouvrements, écrit la TOC à deux entrées et note l'état (`artifacts/carte/etat.json`) :

```sh
python scripts/board/carte.py flasher --hp <hp>.mram.bin \
    --he <he>.mram.bin@0x80300000 --note "<branche, but>"
```

Exemple pour la livraison principale : `--hp artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20/pipeline_dual_hp.mram.bin`
et `--he artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20/pipeline_dual_he.mram.bin@0x80300000`.

Voie générique SETOOLS (TOC à deux entrées), d'après `docs/GUIDE_CARTE.md` §5 : elle passe par `app-write-mram`, opération
à valider par l'humain (`docs/GUIDE_CARTE.md`, § Flasher). Hors du script `carte.py`, les outils d'écriture
directs sont interdits par le garde de la carte.

**Cavaliers J15** : sur **SEUART** pour flasher. Pour lire la console de l'application (UART2, 115 200 bauds), les
déplacer sur **UART2**, puis les remettre sur SEUART avant de flasher. Le geste est manuel.

## 4. Ce qu'on doit voir

- **LCD** : image de la caméra annotée (rectangles et espèces au-dessus des boîtes), comme REQ-021 et REQ-022.
- **Console** (UART2, 115 200 bauds, REQ-023) : temps par image.
- **Chiffres de référence v6.7** (`artifacts/mesures/`, mesurés sur la carte) :

| Configuration | Tour | Cadence | Autre |
|---|---|---|---|
| 512, scène vide | 109,65 ms | 9,1 img/s | détecteur 105 ms, stalls et drops à 0 |
| 512, selftest 5 animaux | 118,05 ms | | `e2e_us` 230,7 ms (max 262,3 ms), détecteur 108,5 ms |
| Rapide 416, scène vide | 78,65 ms | 12,5 img/s | |
| Rapide 416, selftest 4 animaux | 77,7 ms | 12,7 img/s | `e2e_us` 184,4 ms (max 240,5 ms) |

- **Rejeu** de 48 images (`replay_chain.py`, HP arrêté) : identique à la référence TOSA ; 58 boîtes, rappel 0,8958,
  chaîne 0,7917 pour le 416.

Les mesures de latence valent pour le firmware qui les porte : les relire après chaque reflash.

## 5. Limites connues

- **Arène du HE** : 29 Kio de marge (264 592 o occupés, 293 888 o réservés en SRAM0). À revoir pour tout nouveau
  classifieur.
- **`DUAL_PATCH_HASH` OFF** dans la v6.5 et après : le HE ne vérifie plus l'intégrité des imagettes.
- **Variante 640** : non livrée. Elle demande `-DDUAL_HE_ARENA_SRAM0=OFF` (arène du HE de nouveau en SRAM1).
- **REQ-034 (≤ 150 mW)** : consommation non mesurée.
- **Journal UART** : une ligne d'état toutes les 16 images.
- **Avertissement RWX** de l'éditeur de liens sur le `.axf` du HP : sans effet sur le fonctionnement.

## 6. Vérification

```sh
python scripts/dev/verifier.py
```

Sept contrôles : pytest, compileall, et les parités C++ ↔ Python (décodeur YOLOv10, recadrage, vote, boîte aux
lettres, augmentation terrain). Dernier résultat vert : 7/7 (2026-12-20).
