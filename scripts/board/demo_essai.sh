#!/usr/bin/env bash
# Essai carte du mode démo JPEG, en UNE SEULE commande sous le verrou de la carte :
#   source scripts/board/env.sh
#   python scripts/board/carte.py executer --quoi "demo JPEG essai" -- bash scripts/board/demo_essai.sh
# Flashe le HP démo + le HE v6.7, injecte le selftest (g_chain comparée à la référence), 5 animaux, puis 20 images en
# continu (cadence, decode_us, depasse, stalls/drops, tour), et remet la v6.7 à la sortie (trap EXIT, carte.py flasher).
set -u
source scripts/board/env.sh
PY="$(pwd -W)/.venv/Scripts/python.exe"
DEMO=artifacts/firmware/demo-512-v6.7-2026-12-20
V67=artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20
RES=artifacts/res
ST=exports/npu/exp-resolution-2026-12-16-selftest512
mkdir -p "$RES"

"$PY" scripts/board/carte.py statut

remettre_v67() {
  echo "== remise de la v6.7 (HP 750109f7 + HE 316a2b34)"
  "$PY" scripts/board/carte.py flasher --hp "$V67/pipeline_dual_hp.mram.bin" \
      --he "$V67/pipeline_dual_he.mram.bin@0x80300000" --note "démo JPEG : remise v6.7"
  "$PY" scripts/board/carte.py statut
}
trap remettre_v67 EXIT

echo "== flash du HP démo + HE v6.7"
"$PY" scripts/board/carte.py flasher --hp "$DEMO/pipeline_dual_hp.mram.bin" \
    --he "$DEMO/pipeline_dual_he.mram.bin@0x80300000" --note "démo JPEG : HP -DDUAL_DEMO + HE v6.7" || exit 1
sleep 8
INJ="$PY scripts/board/demo_injecter.py --axf $DEMO/pipeline_dual_hp.axf"

echo "== 1. selftest (image à 5 animaux, 512 RGB888 -> JPEG), qualité 85 puis 70"
for Q in 85 70; do
  MAXO=60000; [ "$Q" = 70 ] && MAXO=40000
  $INJ --images "$ST/selftest_512.rgb" --n 1 --chaine --attente-ms 1200 --qualite $Q --max-octets $MAXO \
      --json "$RES/demo_c156_selftest_q$Q.json" || echo "injecteur selftest q$Q : code $?"
  "$PY" scripts/board/demo_comparer.py --journal "$RES/demo_c156_selftest_q$Q.json" --image selftest_512 \
      --ref-boites "$ST/selftest.json" --ref-carte "$RES/lire_c136_porte_he_arrete.json" \
      --sortie "$RES/demo_c156_selftest_q${Q}_cmp.json"
done

echo "== 2. cinq animaux (g_chain relue image par image, qualité 85)"
$INJ --images artifacts/demo/images/02_bouquetin_373046472.jpg artifacts/demo/images/03_cerf_447238023.jpg \
    artifacts/demo/images/05_chamois_450830211.jpg artifacts/demo/images/13_sanglier_372429607.jpg \
    artifacts/demo/images/10_marmotte_235343560.jpg --chaine --attente-ms 1200 --json "$RES/demo_c156_cinq.json" \
    || echo "injecteur cinq animaux : code $?"

echo "== 3. cadence : 20 images en continu, qualité 85 (≤ 60 Kio) puis qualité 70 (≤ 40 Kio)"
FICHIERS=$(ls artifacts/demo/images/*.jpg | head -20)
$INJ --images $FICHIERS --n 20 --json "$RES/demo_c156_cadence.json" || echo "injecteur cadence q85 : code $?"
$INJ --images $FICHIERS --n 20 --qualite 70 --max-octets 40000 --json "$RES/demo_c156_cadence_q70.json" \
    || echo "injecteur cadence q70 : code $?"

echo "== fin de l'essai"
