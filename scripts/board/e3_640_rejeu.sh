#!/bin/bash
# Rejeu seul du E3 640 (reprise après un échec J-Link du rejeu dans e3_640.sh), puis remise de la v6.7.
# source scripts/board/env.sh && python scripts/board/carte.py executer --attendre 1800 --quoi "E3 640 rejeu" -- bash scripts/board/e3_640_rejeu.sh
set -u
PY="$(pwd -W)/.venv/Scripts/python.exe"
D=artifacts/firmware/qualite-640-v6.7-2026-12-20
R=artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20
remise() { "$PY" scripts/board/carte.py flasher --attendre 900 --hp "$R/pipeline_dual_hp.mram.bin" --he "$R/pipeline_dual_he.mram.bin@0x80300000" --note "remise v6.7 apres E3 640 (rejeu)"; "$PY" scripts/board/carte.py statut; }
trap remise EXIT
"$PY" scripts/board/carte.py flasher --attendre 900 --hp "$D/pipeline_dual_hp.mram.bin" --he "$D/pipeline_dual_he.mram.bin@0x80300000" --note "E3 rejeu 640 (reprise)" || exit 1
sleep 30
"$PY" scripts/board/replay_chain.py --build "$D" --axf pipeline_dual_hp.axf --dataset data/datasets/inat/faune --max-per-class 5 \
  --detector exports/npu/exp-det640-2026-12-16 --classifier exports/npu/fond12-2026-12-16-he \
  --reference artifacts/res/ref_tosa_fond12_m8_640_c109.json --out artifacts/res/rejeu_640_v67.json
