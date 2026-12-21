#!/usr/bin/env bash
# Vidéo de démonstration, UNE commande sous le verrou de la carte :
#   source scripts/board/env.sh
#   python scripts/board/carte.py executer --quoi "demo video" -- bash scripts/board/demo_video.sh [--cadence 1.0] [--pause 2.5] [--tours N]
# Flashe le HP démo + le HE v6.7, prépare les JPEG (qualité 70) de artifacts/demo/sequence_video.txt, les injecte en boucle
# (Ctrl-C ou --tours N pour finir) et remet la v6.7 à la sortie (trap EXIT, y compris sur Ctrl-C).
set -u
source scripts/board/env.sh
PY="$(pwd -W)/.venv/Scripts/python.exe"
DEMO=artifacts/firmware/demo-512-v6.7-2026-12-20
V67=artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20
LISTE=artifacts/demo/sequence_video.txt
JSON=artifacts/res/demo_video_c158.json
CADENCE=1.0; PAUSE=0; TOURS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cadence) CADENCE="$2"; shift 2;;
    --pause) PAUSE="$2"; shift 2;;
    --tours) TOURS="$2"; shift 2;;
    --json) JSON="$2"; shift 2;;
    *) echo "option inconnue : $1 (--cadence S --pause S --tours N --json F)"; exit 2;;
  esac
done
mkdir -p "$(dirname "$JSON")"

remettre_v67() {
  trap '' INT
  echo "== remise de la v6.7 (HP 750109f7 + HE 316a2b34)"
  "$PY" scripts/board/carte.py flasher --hp "$V67/pipeline_dual_hp.mram.bin" \
      --he "$V67/pipeline_dual_he.mram.bin@0x80300000" --note "demo video : remise v6.7"
  "$PY" scripts/board/carte.py statut
}
trap remettre_v67 EXIT
ENFANT=""
arreter() {   # bash ne traite un signal qu'après la fin de son enfant natif : l'enfant tourne donc en tâche de fond (wait)
  echo "== arrêt demandé ($1)"
  if [ -n "$ENFANT" ]; then
    WINPID=$(ps -p "$ENFANT" 2>/dev/null | awk 'NR==2{print $4}')
    [ -n "$WINPID" ] && taskkill //T //F //PID "$WINPID" > /dev/null 2>&1
  fi
  exit 130
}
trap 'arreter INT' INT
trap 'arreter TERM' TERM

"$PY" scripts/board/carte.py statut
echo "== flash du HP démo + HE v6.7"
"$PY" scripts/board/carte.py flasher --hp "$DEMO/pipeline_dual_hp.mram.bin" \
    --he "$DEMO/pipeline_dual_he.mram.bin@0x80300000" --note "demo video : HP -DDUAL_DEMO + HE v6.7" || exit 1
sleep 8

N=$(grep -cv '^\s*\(#\|$\)' "$LISTE")
ARGS=(--axf "$DEMO/pipeline_dual_hp.axf" --liste "$LISTE" --qualite 70 --max-octets 40000
      --cadence "$CADENCE" --pause "$PAUSE" --boucle --chaine --json "$JSON" --quoi "demo video")
[ -n "$TOURS" ] && ARGS+=(--n $((TOURS * N)))
echo "== injection : $N images par tour, cadence $CADENCE s, pause $PAUSE s, tours ${TOURS:-sans fin (Ctrl-C)}"
"$PY" scripts/board/demo_injecter.py "${ARGS[@]}" &
ENFANT=$!
wait $ENFANT
echo "== fin de la démo"
