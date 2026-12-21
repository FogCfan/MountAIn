#!/usr/bin/env bash
# Reconstruit à neuf les images de livraison du bi-cœur (REQ-028) et les compare aux images archivées.
#
# Usage (depuis la racine du dépôt) :
#   source scripts/board/env.sh && bash scripts/dev/construire_livraison.sh [--seulement-512]
#
# Images produites (dossiers build/livraison_* effacés avant le build) :
#   - 512 v6.7 par défaut : HP (pipeline_dual_hp) et HE (pipeline_dual_he)
#   - HP 512 selftest (image d'essai 512, DUAL_SELFTEST_FEED)
#   - HP Rapide 416 et HP Rapide 416 selftest (DUAL_DETECTOR=416)
# Le HE est le même pour les deux détecteurs (build par défaut).
#
# Contrôles : sha256 et taille de chaque image comparés à l'archive
# (artifacts/firmware/…v6.7…), puis dual_mem_check.py sur (HP 512, HE) et (HP 416, HE).
# Code de sortie : 0 si tout est identique et les contrôles passent, 1 sinon, 2 pour un usage incorrect.
set -u

RACINE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$RACINE" || exit 2

SEULEMENT_512=0
for arg in "$@"; do
    case "$arg" in
        --seulement-512) SEULEMENT_512=1 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "Option inconnue : $arg (voir --help)" >&2; exit 2 ;;
    esac
done

if ! command -v cmake >/dev/null 2>&1; then
    echo "cmake introuvable : lancer « source scripts/board/env.sh » avant ce script." >&2
    exit 2
fi
if ! command -v ninja >/dev/null 2>&1; then
    echo "ninja introuvable : vérifier scripts/board/env.sh." >&2
    exit 2
fi

ABS="$(pwd -W 2>/dev/null || pwd)"   # chemin Windows absolu pour cmake (Git Bash)
ARCH_512="artifacts/firmware/bicoeur-512-fond12-v6.7-arene-he-sram0-2026-12-20"
ARCH_416="artifacts/firmware/rapide-416-v6.7-2026-12-20"
IMG_ST_512="$ABS/exports/npu/exp-resolution-2026-12-16-selftest512/selftest_512.rgb"
IMG_ST_416="$ABS/exports/npu/orch-01-2026-12-19-rapide-selftest416/selftest_416.rgb"
CMK=(-DTARGET_BOARD=AppKit-e7 -DALIF_CAMERA_MODULE=MT9M114)

ECHEC=0
SECONDES_DEBUT=$SECONDS

# Nettoyage : seuls les dossiers et journaux build/livraison_* sont effacés.
for chemin in build/livraison_*; do
    [ -e "$chemin" ] && rm -rf "$chemin"
done
mkdir -p build

# construire <nom> <options cmake...> : configure et compile build/livraison_<nom>.
construire() {
    local nom="$1"; shift
    local dossier="build/livraison_$nom"
    local journal="build/livraison_$nom.log"
    echo ">> build $nom (journal : $journal)"
    if ! { cmake -S cpp/pipeline_dual -B "$dossier" -G Ninja "${CMK[@]}" "$@" \
           && cmake --build "$dossier" -j8; } >"$journal" 2>&1; then
        echo "ÉCHEC du build $nom ; fin du journal :"
        tail -n 20 "$journal"
        ECHEC=1
    fi
}

construire hp512      -DALIF_SUBSYSTEM=HP
construire hp512_st   -DALIF_SUBSYSTEM=HP -DDUAL_DETECTOR=512 -DDUAL_SELFTEST_FEED=ON \
                      -DDUAL_SELFTEST_IMAGE="$IMG_ST_512"
construire he         -DALIF_SUBSYSTEM=HE
if [ "$SEULEMENT_512" -eq 0 ]; then
    construire hp416    -DALIF_SUBSYSTEM=HP -DDUAL_DETECTOR=416
    construire hp416_st -DALIF_SUBSYSTEM=HP -DDUAL_DETECTOR=416 -DDUAL_SELFTEST_FEED=ON \
                        -DDUAL_SELFTEST_IMAGE="$IMG_ST_416"
fi

echo
printf "%-26s %12s  %-64s  %s\n" "image" "taille (o)" "sha256 obtenu" "identique à l'archive ?"
printf "%s\n" "----------------------------------------------------------------------------------------------------------"

# comparer <libellé> <fichier construit> <fichier archivé>
comparer() {
    local libelle="$1" obtenu="$2" archive="$3"
    if [ ! -f "$obtenu" ]; then
        printf "%-26s %12s  %-64s  %s\n" "$libelle" "-" "-" "ABSENT (build en échec)"
        ECHEC=1
        return
    fi
    local taille sha sha_archive taille_archive verdict
    taille=$(stat -c %s "$obtenu")
    sha=$(sha256sum "$obtenu" | cut -d' ' -f1)
    sha_archive=$(sha256sum "$archive" | cut -d' ' -f1)
    taille_archive=$(stat -c %s "$archive")
    if [ "$sha" = "$sha_archive" ] && [ "$taille" = "$taille_archive" ]; then
        verdict="OUI"
    else
        verdict="NON (archive : $sha_archive, $taille_archive o)"
        ECHEC=1
    fi
    printf "%-26s %12s  %-64s  %s\n" "$libelle" "$taille" "$sha" "$verdict"
}

comparer "HP 512 (défaut)"       build/livraison_hp512/pipeline_dual_hp.mram.bin   "$ARCH_512/pipeline_dual_hp.mram.bin"
comparer "HP 512 selftest"       build/livraison_hp512_st/pipeline_dual_hp.mram.bin "$ARCH_512/selftest/pipeline_dual_hp.mram.bin"
comparer "HE (classifieur fond12)" build/livraison_he/pipeline_dual_he.mram.bin     "$ARCH_512/pipeline_dual_he.mram.bin"
if [ "$SEULEMENT_512" -eq 0 ]; then
    comparer "HP 416 (Rapide)"          build/livraison_hp416/pipeline_dual_hp.mram.bin    "$ARCH_416/hp_416.mram.bin"
    comparer "HP 416 selftest"          build/livraison_hp416_st/pipeline_dual_hp.mram.bin "$ARCH_416/hp_416_selftest.mram.bin"
    comparer "HE (vu par le 416)"       build/livraison_he/pipeline_dual_he.mram.bin       "$ARCH_416/pipeline_dual_he.mram.bin"
fi

echo
echo "Contrôles de mémoire (dual_mem_check.py, sur les .axf) :"
controle() {
    local libelle="$1" hp="$2" he="$3"
    if [ ! -f "$hp" ] || [ ! -f "$he" ]; then
        echo "  $libelle : ÉCHEC (fichier .axf absent)"
        ECHEC=1
        return
    fi
    if python scripts/board/dual_mem_check.py --hp "$hp" --he "$he"; then
        echo "  $libelle : OK"
    else
        echo "  $libelle : ÉCHEC"
        ECHEC=1
    fi
}
controle "HP 512 + HE"  build/livraison_hp512/pipeline_dual_hp.axf  build/livraison_he/pipeline_dual_he.axf
if [ "$SEULEMENT_512" -eq 0 ]; then
    controle "HP 416 + HE" build/livraison_hp416/pipeline_dual_hp.axf build/livraison_he/pipeline_dual_he.axf
fi

echo
echo "Durée : $((SECONDS - SECONDES_DEBUT)) s"
if [ "$ECHEC" -eq 0 ]; then
    echo "RÉSULTAT : tout identique à l'archive, contrôles OK."
    exit 0
fi
echo "RÉSULTAT : ÉCHEC (voir les lignes ci-dessus et les journaux build/livraison_*.log)."
exit 1
