#!/bin/bash
# Mesure E3 sur v6.7 : détecteur 640 + fond12 sur la carte.
# À lancer en UNE SEULE commande sous le verrou de la carte (le verrou se relâche entre deux commandes) :
#   source scripts/board/env.sh && python scripts/board/carte.py executer --attendre 1800 \
#     --quoi "E3 640 sur v6.7 : vide, selftest, rejeu 48, remise v6.7" -- bash scripts/board/e3_640.sh
# Les flashs passent par carte.py flasher (réentrant sous le verrou). Aucune opération interdite.
# Le Python du venv est donné en chemin absolu : `carte.py executer` lance un Python sans numpy.
set -u
PY="$(pwd -W)/.venv/Scripts/python.exe"
F=artifacts/firmware
D=$F/qualite-640-v6.7-2026-12-20          # HP 640 + HE 640 (HE @0x80300000)
R=$F/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20
OUT=artifacts/res
mkdir -p "$OUT"
rc=0

"$PY" scripts/board/carte.py statut

flash() {  # $1 = HP.bin  $2 = HE.bin@adresse  $3 = note
  "$PY" scripts/board/carte.py flasher --attendre 900 --hp "$1" --he "$2" --note "$3"
}

# La remise de la v6.7 est faite quoi qu'il arrive (trap), pour ne pas laisser la carte sur le 640.
remise() {
  echo "=== 4. remise v6.7 ==="
  flash "$R/pipeline_dual_hp.mram.bin" "$R/pipeline_dual_he.mram.bin@0x80300000" "remise v6.7 apres E3 640" || rc=1
  "$PY" scripts/board/carte.py statut
}
trap remise EXIT

echo "=== 1. scène vide (HP 640 + HE 640) ==="
flash "$D/pipeline_dual_hp.mram.bin" "$D/pipeline_dual_he.mram.bin@0x80300000" "E3 640 + fond12, scene vide" || { rc=1; exit $rc; }
sleep 20
"$PY" scripts/board/lire_dual.py --n 40 --pause-ms 400 --axf "$D/pipeline_dual_hp.axf" --sortie "$OUT/e3_v67_vide.json" || rc=1

echo "=== 2. selftest 5 animaux (HE @0x80370000) ==="
flash "$D/selftest/pipeline_dual_hp.mram.bin" "$D/selftest/pipeline_dual_he.mram.bin@0x80370000" "E3 640 selftest" || rc=1
sleep 20
"$PY" scripts/board/lire_dual.py --n 40 --pause-ms 400 --axf "$D/selftest/pipeline_dual_hp.axf" --sortie "$OUT/e3_v67_selftest.json" || rc=1

echo "=== 3. rejeu 48 images (HP 640 reflashé) ==="
flash "$D/pipeline_dual_hp.mram.bin" "$D/pipeline_dual_he.mram.bin@0x80300000" "E3 rejeu 640" || rc=1
"$PY" scripts/board/replay_chain.py --build "$D" --axf pipeline_dual_hp.axf --dataset data/datasets/inat/faune --max-per-class 5 \
  --detector exports/npu/exp-det640-2026-12-16 --classifier exports/npu/fond12-2026-12-16-he \
  --reference artifacts/res/ref_tosa_fond12_m8_640_c109.json --out "$OUT/rejeu_640_v67.json" || rc=1

exit $rc
