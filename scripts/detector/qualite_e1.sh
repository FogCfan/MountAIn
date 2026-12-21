#!/usr/bin/env bash
# Annexe « Qualité », étape E1 : int8 TOSA 640 contre 512 sur les
# Missouri 1 006 images, réduction caméra (--camera), seuils 0,25 et 0,15. ~3,4 h sur 16 cœurs, relançable :
# le cache TOSA (artifacts/cache_tosa) reprend où l'on s'est arrêté ; un JSON par détecteur ; enregistrement
# PC à la fin. Variables d'essai : E1_MAX_IMAGES=<n>, E1_PREFIXE=<chemin>, E1_JOBS=<n>, E1_ESSAI=1.
#   cd <dépôt> && source scripts/board/env.sh && bash scripts/detector/qualite_e1.sh
set -euo pipefail
P="${E1_PREFIXE:-artifacts/res/qualite-e1-ct1006-int8-camera}"
J="${E1_JOBS:-16}"
EXTRA=()
[ -n "${E1_MAX_IMAGES:-}" ] && EXTRA+=(--max-images "$E1_MAX_IMAGES")
declare -A DET=( [512]=exports/npu/exp-resolution-2026-12-16-sq512 [640]=exports/npu/exp-det640-2026-12-16 )
for t in 640 512; do
  if [ ! -s "$P-$t.json" ]; then
    python scripts/detector/eval_camera_traps.py --detector "${DET[$t]}" --camera \
      --dataset data/datasets/camera_traps/missouri --conf 0.25 0.15 --jobs "$J" "${EXTRA[@]}" --out "$P-$t.json"
  fi
done
[ -n "${E1_ESSAI:-}" ] && exec python scripts/detector/qualite_e1_mesures.py "$P" --essai
python scripts/detector/qualite_e1_mesures.py "$P"
