# Les deux images du bi-cœur HP + HE (REQ-024 à REQ-026), construites deux fois avec ce même projet :
#   * HP : le détecteur (cpp/detector_runner : caméra, détecteur, décodage, LCD), sans classifieur : avec lui, l'image
#     fait 3,21 Mo et ne tient pas dans les 2,97 Mio du HP ;
#   * HE : le classifieur (U55-128), sans caméra ni LCD.
# Squelette de la tâche T1 : la boîte aux lettres et la chaîne complète viennent ensuite.
#
#   source scripts/board/env.sh
#   python -m alif_aidge_sdk.gen_model --export-dir <export> --out <export>/generated      # un par modèle, --target hp / he
#   cmake -S cpp/pipeline_dual -B build/pipeline_dual_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
#         -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/exports/npu/<détecteur HP>/generated
#   cmake -S cpp/pipeline_dual -B build/pipeline_dual_he -DALIF_SUBSYSTEM=HE -DTARGET_BOARD=AppKit-e7 \
#         -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/exports/npu/<classifieur HE>/generated
#   cmake --build build/pipeline_dual_hp -j8   # -> pipeline_dual_hp.mram.bin
#   cmake --build build/pipeline_dual_he -j8   # -> pipeline_dual_he.mram.bin
#   python scripts/board/carte.py flasher --hp .../pipeline_dual_hp.mram.bin --he .../pipeline_dual_he.mram.bin@0x80300000
cmake_minimum_required(VERSION 3.21)

get_filename_component(ALIF_SDK_DEFAULT "${CMAKE_CURRENT_LIST_DIR}/../../external/organisateur/alif_aidge_sdk" ABSOLUTE)
set(ALIF_SDK "${ALIF_SDK_DEFAULT}" CACHE PATH "SDK du porteur (alif_aidge_sdk)")
if (NOT EXISTS "${ALIF_SDK}/cmake/alif_runner.cmake")
    message(FATAL_ERROR "ALIF_SDK = ${ALIF_SDK} : alif_aidge_sdk introuvable (option -DALIF_SDK=<chemin>)")
endif()

include(${ALIF_SDK}/cmake/alif_toolchain.cmake)
project(pipeline_dual LANGUAGES C CXX ASM)
include(${ALIF_SDK}/cmake/alif_runner.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../keep_debug/keep_debug.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/dual.cmake)

# Configuration par défaut (décision du 2026-12-16) : détecteur 512 × 512 sur HP, classifieur fond12 (rejet du fond, marge -8) sur HE ; fond11 (marge -16) reste sélectionnable.
# Les sources générées (non versionnées, `exports/` est partagé) se refont par alif-aidge-gen-model, voir
# docs/GUIDE_CARTE.md §5. DUAL_DETECTOR=416 et DUAL_CLASSIFIER=ancien redonnent l'image T8 ; -DMODEL_DIR=… prime.
set(DUAL_DETECTOR "512" CACHE STRING "HP : résolution du détecteur par défaut, 512, 416, 320 ou 640")
set(DUAL_CLASSIFIER "fond12" CACHE STRING "HE : classifieur par défaut, fond12, fond11, terrain03 ou ancien")
set_property(CACHE DUAL_DETECTOR PROPERTY STRINGS 512 416 320 640)
set_property(CACHE DUAL_CLASSIFIER PROPERTY STRINGS fond12 fond11 terrain03 ancien)
set(DUAL_REJET_MARGE "" CACHE STRING "HE : marge de rejet du fond (c[fond] - max c[espèces] >= marge) ; vide = sans rejet")
set(DUAL_EXPORTS ${CMAKE_CURRENT_LIST_DIR}/../../exports/npu)
if (DUAL_DETECTOR STREQUAL "512")
    set(DUAL_HP_DEFAULT ${DUAL_EXPORTS}/exp-detecteur512-bicoeur-2026-12-16-generated)
elseif (DUAL_DETECTOR STREQUAL "416")
    set(DUAL_HP_DEFAULT ${DUAL_EXPORTS}/ref-win-2026-12-16-detecteur-416/generated)
elseif (DUAL_DETECTOR STREQUAL "320")
    # annexe « Rapide » (2026-12-19) : export 320 --cls-range 16 --silu-table --rescale-maxpool
    set(DUAL_HP_DEFAULT ${DUAL_EXPORTS}/orch-01-2026-12-19-rapide-sq320-hp-generated)
elseif (DUAL_DETECTOR STREQUAL "640")
    # Annexe Qualité (E3) : carte mémoire de qualite640.ld / dual_shared_640.ld, double tampon coupé (RVB 640² trop gros pour la DTCM)
    set(DUAL_HP_DEFAULT ${DUAL_EXPORTS}/exp-det640-2026-12-16-generated)
else()
    message(FATAL_ERROR "DUAL_DETECTOR = ${DUAL_DETECTOR} : attendu 512, 416, 320 ou 640")
endif()
if (DUAL_CLASSIFIER STREQUAL "terrain03")
    set(DUAL_HE_DEFAULT ${DUAL_EXPORTS}/exp-detecteur512-bicoeur-2026-12-16-terrain03-he-generated)
elseif (DUAL_CLASSIFIER STREQUAL "fond12")
    # 10 espèces + « fond », export MAX, avec rejet du fond par marge, -8 par défaut (DUAL_REJET_MARGE)
    set(DUAL_HE_DEFAULT ${DUAL_EXPORTS}/fond12-2026-12-16-he-generated)
    if ("${DUAL_REJET_MARGE}" STREQUAL "")
        set(DUAL_REJET_MARGE -8)
    endif()
elseif (DUAL_CLASSIFIER STREQUAL "fond11")
    # 10 espèces + « fond », avec rejet du fond par marge, -16 par défaut (DUAL_REJET_MARGE)
    set(DUAL_HE_DEFAULT ${DUAL_EXPORTS}/exp-rejet-inconnus-2026-12-16-fond11-he-generated)
    if ("${DUAL_REJET_MARGE}" STREQUAL "")
        set(DUAL_REJET_MARGE -16)
    endif()
elseif (DUAL_CLASSIFIER STREQUAL "ancien")
    set(DUAL_HE_DEFAULT ${DUAL_EXPORTS}/orch-02-2026-12-16-dual-he-classifieur-generated)
else()
    message(FATAL_ERROR "DUAL_CLASSIFIER = ${DUAL_CLASSIFIER} : attendu fond12, fond11, terrain03 ou ancien")
endif()
get_filename_component(DUAL_HE_DEFAULT "${DUAL_HE_DEFAULT}" ABSOLUTE)
get_filename_component(DUAL_HP_DEFAULT "${DUAL_HP_DEFAULT}" ABSOLUTE)
# Rejet du fond sur le HE : désactivé par défaut ; -DDUAL_REJET_MARGE=<m> (classifieur dont la dernière classe est « fond »)
if (DUAL_REJET_MARGE STREQUAL "")
    set(DUAL_REJET_DEFINES "")
else()
    set(DUAL_REJET_DEFINES DUAL_REJET_MARGE=${DUAL_REJET_MARGE})
endif()
set(MODEL_DIR "" CACHE PATH "Sortie d'alif-aidge-gen-model : détecteur pour HP, classifieur pour HE (défaut : voir DUAL_DETECTOR / DUAL_CLASSIFIER)")
if (NOT MODEL_DIR)
    if (ALIF_SUBSYSTEM STREQUAL "HP")
        set(MODEL_DIR ${DUAL_HP_DEFAULT})
    else()
        set(MODEL_DIR ${DUAL_HE_DEFAULT})
    endif()
endif()
set(DETECTION_MAX_DET "5" CACHE STRING "Détections retenues par image, au plus (REQ-012)")
set(LCD_IMAGE_SCALE "1" CACHE STRING "Zoom entier de l'image du modèle sur le LCD (HP)")
if (NOT EXISTS "${MODEL_DIR}/model_io.hpp")
    message(FATAL_ERROR "MODEL_DIR = ${MODEL_DIR} : sources générées absentes (alif-aidge-gen-model, docs/GUIDE_CARTE.md §5)")
endif()

set(CPP_DIR ${CMAKE_CURRENT_LIST_DIR}/..)
option(DUAL_TRIAL "HP : firmware d'essai d'aller-retour (tâche T4) au lieu du détecteur" OFF)
# Hachage FNV-1a des imagettes (HP les calcule, HE les contrôle), seulement en essai ou en rejeu
option(DUAL_PATCH_HASH "HP et HE : calcul et contrôle du hachage FNV-1a des imagettes (hors chemin nominal)" OFF)
set(DUAL_HASH_DEFINES "")
if (DUAL_PATCH_HASH)
    set(DUAL_HASH_DEFINES DUAL_PATCH_HASH=1)
endif()
if (ALIF_SUBSYSTEM STREQUAL "HP" AND DUAL_TRIAL)
    alif_add_runner(pipeline_dual_hp
        SOURCES main_hp_trial.cpp dual_hp_boot.cpp
        MODEL_DIR ${MODEL_DIR}
        ACTIVATION_BUF_SZ 0x00040000)
    set(DUAL_TARGET pipeline_dual_hp)
elseif (ALIF_SUBSYSTEM STREQUAL "HP")
    # Variante de mesure : chaque capture est remplacée par une image d'essai embarquée (RGB888 brut, 416 x 416), pour
    # mesurer e2e_us sur une scène chargée sans geste humain. Désactivée par défaut : le build normal ne change pas.
    set(DUAL_FEED_SOURCES "")
    set(DUAL_FEED_DEFINES "")
    option(DUAL_SELFTEST_FEED "HP : remplace chaque capture par l'image d'essai DUAL_SELFTEST_IMAGE (mesure)" OFF)
    set(DUAL_SELFTEST_IMAGE "" CACHE FILEPATH "Image d'essai RGB888 brute pour DUAL_SELFTEST_FEED")
    if (DUAL_SELFTEST_FEED)
        if (NOT EXISTS "${DUAL_SELFTEST_IMAGE}")
            message(FATAL_ERROR "DUAL_SELFTEST_FEED demande -DDUAL_SELFTEST_IMAGE=<fichier .rgb existant>")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${DUAL_SELFTEST_IMAGE})
        file(SIZE ${DUAL_SELFTEST_IMAGE} FEED_BYTES)
        file(READ ${DUAL_SELFTEST_IMAGE} FEED_HEX HEX)
        string(REGEX REPLACE "(................................)" "\\1\n" FEED_HEX "${FEED_HEX}")
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," FEED_HEX "${FEED_HEX}")
        file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/dual_feed_image.cc @ONLY CONTENT
"// Image d'essai de DUAL_SELFTEST_FEED, générée par CMake. Ne pas modifier.
#include <cstdint>
extern \"C\" {
extern const uint8_t g_dual_feed_image[${FEED_BYTES}];
extern const uint32_t g_dual_feed_image_len;
const uint8_t g_dual_feed_image[${FEED_BYTES}] = {
${FEED_HEX}
};
const uint32_t g_dual_feed_image_len = ${FEED_BYTES}u;
}
")
        set(DUAL_FEED_SOURCES ${CMAKE_BINARY_DIR}/generated/dual_feed_image.cc)
        set(DUAL_FEED_DEFINES DUAL_SELFTEST_FEED=1)
        message(STATUS "Alimentation d'essai : ${DUAL_SELFTEST_IMAGE} (${FEED_BYTES} octets)")
    endif()
    # Noms des espèces pour l'affichage (REQ-022) : le HP n'embarque pas le classifieur, on en recopie la liste
    # kClasses depuis son model_io.hpp (par défaut celui du classifieur HE par défaut).
    set(DUAL_SPECIES_DIR "" CACHE PATH "generated/ du classifieur (HE) : source des noms d'espèces affichés par le HP (défaut : celui de DUAL_CLASSIFIER)")
    if (NOT DUAL_SPECIES_DIR)
        set(DUAL_SPECIES_DIR ${DUAL_HE_DEFAULT})
    endif()
    set(SPECIES_LIST "")
    if (DUAL_SPECIES_DIR)
        file(READ ${DUAL_SPECIES_DIR}/model_io.hpp SPECIES_IO)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${DUAL_SPECIES_DIR}/model_io.hpp)
        if (SPECIES_IO MATCHES "kClasses\\[[0-9]+\\] = \\{([^}]*)\\}")
            set(SPECIES_LIST "${CMAKE_MATCH_1}")
        else()
            message(FATAL_ERROR "kClasses introuvable dans ${DUAL_SPECIES_DIR}/model_io.hpp")
        endif()
    endif()
    if (NOT SPECIES_LIST)
        set(SPECIES_LIST "\"\"")   # tableau jamais vide ; un nom vide s'affiche « #<n°> »
    endif()
    file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/dual_species_names.hpp @ONLY CONTENT
"// Noms des espèces affichés par le HP, générés par CMake (DUAL_SPECIES_DIR). Ne pas modifier.
#pragma once
constexpr const char* kDualSpeciesNames[] = {@SPECIES_LIST@};
constexpr int kDualSpeciesCount = static_cast<int>(sizeof kDualSpeciesNames / sizeof kDualSpeciesNames[0]);
")
    # Redimensionnement de la trame caméra (1280 × 720 RGB565 → entrée du détecteur) : get_image_data() du SDK est
    # remplacée par --wrap (camera_wrap.c → camera_resize.cpp), octet pour octet identique, sans modifier le SDK.
    option(DUAL_FAST_RESIZE "HP : redimensionnement caméra séparable (Helium) à la place de celui du SDK" ON)
    set(DUAL_RESIZE_SOURCES "")
    set(DUAL_RESIZE_INCLUDES "")
    if (DUAL_FAST_RESIZE)
        set(DUAL_RESIZE_SOURCES camera_resize.cpp camera_wrap.c)
        set(DUAL_RESIZE_INCLUDES ${ALIF_SDK}/third_party/mlek/camera/source/alif/include)
    endif()
    # Mode démo : la trame caméra est remplacée par une image écrite par le PC (J-Link) dans deux emplacements
    # de SRAM8 (demo_feed.cpp, protocole dans demo_feed.h). OFF : image inchangée à l'octet.
    option(DUAL_DEMO "HP : images injectées par la J-Link (SRAM8) à la place de la caméra, démonstration" OFF)
    set(DUAL_DEMO_SOURCES "")
    set(DUAL_DEMO_DEFINES "")
    set(DUAL_DEMO_INCLUDES "")
    if (DUAL_DEMO)
        if (NOT DUAL_FAST_RESIZE OR DUAL_SELFTEST_FEED OR DUAL_DETECTOR STREQUAL "640")
            message(FATAL_ERROR "DUAL_DEMO demande DUAL_FAST_RESIZE=ON (le --wrap de get_image_data), DUAL_SELFTEST_FEED=OFF et un détecteur autre que 640 (SRAM8 y sert déjà)")
        endif()
        # TJpgDec (ChaN, R0.03, cpp/third_party/tjpgd) pour le format JPEG de la démo ; sans l'option, rien n'est compilé en plus
        set(DUAL_DEMO_SOURCES demo_feed.cpp demo_jpeg.cpp ${CMAKE_CURRENT_LIST_DIR}/../third_party/tjpgd/tjpgd.c)
        set(DUAL_DEMO_INCLUDES ${CMAKE_CURRENT_LIST_DIR}/../third_party/tjpgd)
        # DETECTOR_RAW_SRAM8 : main.cpp met SRAM8 sous tension et dans la MPU avant tout accès (sans toucher à son code)
        set(DUAL_DEMO_DEFINES DUAL_DEMO=1 DETECTOR_RAW_SRAM8)
    endif()
    # Prétraitement RGB -> codes int8 en Helium (gather dans la table), identique à la boucle du SDK (audit point 1).
    option(DUAL_FAST_PREPROCESS "HP : prétraitement RGB -> int8 en Helium à la place de la boucle octet par octet du SDK" ON)
    set(DUAL_PRE_SOURCES "")
    set(DUAL_PRE_DEFINES "")
    if (DUAL_FAST_PREPROCESS)
        set(DUAL_PRE_SOURCES preprocess_helium.cpp)
        set(DUAL_PRE_DEFINES DUAL_FAST_PREPROCESS=1)
    endif()
    # Affichage de l'image N-1 pendant que le NPU calcule l'image N (crochet ethosu_semaphore_take, npu_hook.c)
    option(DUAL_DRAW_UNDER_NPU "HP : dessine l'affichage dans l'attente du NPU (crochet ethosu_semaphore_take)" ON)
    set(DUAL_HOOK_SOURCES "")
    set(DUAL_HOOK_DEFINES "")
    if (DUAL_DRAW_UNDER_NPU)
        set(DUAL_HOOK_SOURCES npu_hook.c)
        set(DUAL_HOOK_DEFINES DUAL_DRAW_UNDER_NPU=1)
    endif()
    # Image RGB du détecteur en DTCM (rgb_dtcm.ld), audit point 2
    option(DUAL_RGB_DTCM "HP : place rgb_image (786 Ko) en DTCM au lieu de SRAM0" OFF)
    # Double tampon RGB : l'image N+1 est redimensionnée sous le NPU de l'image N (double_tampon.cpp, rgb_b_dtcm.ld ;
    # OFF : l'image HP reste la v5 à l'octet.
    if (DUAL_DETECTOR STREQUAL "640")
        set(DUAL_DT_DEFAUT OFF)
    else()
        set(DUAL_DT_DEFAUT ON)
    endif()
    option(DUAL_DOUBLE_TAMPON "HP : second tampon RGB (DTCM), image suivante redimensionnée sous le NPU" ${DUAL_DT_DEFAUT})
    set(DUAL_DT_SOURCES "")
    set(DUAL_DT_DEFINES "")
    if (DUAL_DOUBLE_TAMPON)
        if (NOT DUAL_DRAW_UNDER_NPU OR NOT DUAL_FAST_RESIZE OR DUAL_RGB_DTCM)
            message(FATAL_ERROR "DUAL_DOUBLE_TAMPON demande DUAL_DRAW_UNDER_NPU=ON, DUAL_FAST_RESIZE=ON et DUAL_RGB_DTCM=OFF")
        endif()
        set(DUAL_DT_SOURCES double_tampon.cpp)
        set(DUAL_DT_DEFINES DUAL_DOUBLE_TAMPON=1)
    endif()
    set(DUAL_ARENE_HP 0x00200000)
    set(DUAL_Q640_DEFINES "")
    if (DUAL_DETECTOR STREQUAL "640")
        set(DUAL_ARENE_HP 0x00361000)   # 3 542 016 o ≥ 3 539 200 o (Vela : 3 456,25 Kio) ; finit où commence la zone partagée
        set(DUAL_Q640_DEFINES DETECTOR_RAW_SRAM8)
    endif()
    # État Défaut du HP : faute -> compteur, 2 s, reset du cœur ; OFF : `return 1`, image v6.3 à l'octet
    option(DUAL_HP_DEFAUT "HP : transition Défaut -> Démarrage après 2 s au lieu d'arrêter le HP" ON)
    set(DUAL_DEFAUT_DEFINES "")
    if (DUAL_HP_DEFAUT)
        set(DUAL_DEFAUT_DEFINES DUAL_HP_DEFAUT=1)
    endif()
    # Recadrage des imagettes à positions précalculées (crop_fast.cpp), identique à l'octet à crop.cpp
    option(DUAL_FAST_CROP "HP : recadrage rapide des imagettes (crop_fast.cpp) à la place de crop::resize_rgb888" ON)
    set(DUAL_CROP_SOURCES "")
    set(DUAL_CROP_DEFINES "")
    if (DUAL_FAST_CROP)
        set(DUAL_CROP_SOURCES crop_fast.cpp)
        set(DUAL_CROP_DEFINES DUAL_FAST_CROP=1)
    endif()
    # Recadrage différé : recadrage + publication de l'image N-1 en tête du crochet NPU de l'image N ; OFF : v6.5 à l'octet
    option(DUAL_CROP_SOUS_NPU "HP : recadrer les imagettes sous le NPU de l'image suivante (demande le double tampon)" ON)
    if (DUAL_CROP_SOUS_NPU AND NOT DUAL_DOUBLE_TAMPON)
        message(WARNING "DUAL_CROP_SOUS_NPU demande DUAL_DOUBLE_TAMPON : option ignorée")
        set(DUAL_CROP_SOUS_NPU OFF)
    endif()
    if (DUAL_CROP_SOUS_NPU)
        list(APPEND DUAL_CROP_DEFINES DUAL_CROP_SOUS_NPU=1)
    endif()
    alif_add_runner(pipeline_dual_hp
        SOURCES ${CPP_DIR}/detector_runner/main.cpp ${DUAL_PRE_SOURCES} ${CPP_DIR}/yolov10_decode/yolov10_decode.cpp ${CPP_DIR}/crop/crop.cpp ${DUAL_CROP_SOURCES} dual_hp_boot.cpp
                dual_hp_publish.cpp ${DUAL_FEED_SOURCES} ${DUAL_RESIZE_SOURCES} ${DUAL_HOOK_SOURCES} ${DUAL_DT_SOURCES} ${DUAL_DEMO_SOURCES}
        MODEL_DIR ${MODEL_DIR}
        ACTIVATION_BUF_SZ ${DUAL_ARENE_HP}
        INCLUDE_DIRS ${CPP_DIR}/yolov10_decode ${CPP_DIR}/crop ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_BINARY_DIR}/generated
                     ${DUAL_RESIZE_INCLUDES} ${DUAL_DEMO_INCLUDES}
        DEFINES DUAL_PUBLISH ${DUAL_Q640_DEFINES} ${DUAL_FEED_DEFINES} DETECTION_MAX_DET=${DETECTION_MAX_DET} LCD_IMAGE_SCALE=${LCD_IMAGE_SCALE} ${DUAL_PRE_DEFINES} ${DUAL_HOOK_DEFINES} ${DUAL_DT_DEFINES} ${DUAL_DEFAUT_DEFINES} ${DUAL_CROP_DEFINES} ${DUAL_HASH_DEFINES} ${DUAL_DEMO_DEFINES})
    set(DUAL_TARGET pipeline_dual_hp)
    # R6 : NPU calmé avant l'activation de son IRQ (dual_hp_boot.cpp)
    target_link_options(pipeline_dual_hp PRIVATE "LINKER:--wrap=arm_ethosu_npu_init")
    if (DUAL_RGB_DTCM)
        target_link_options(pipeline_dual_hp BEFORE PRIVATE "SHELL:-T ${CMAKE_CURRENT_LIST_DIR}/rgb_dtcm.ld")
        set_property(TARGET pipeline_dual_hp APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/rgb_dtcm.ld)
    endif()
    if (DUAL_DOUBLE_TAMPON)
        target_link_options(pipeline_dual_hp BEFORE PRIVATE "SHELL:-T ${CMAKE_CURRENT_LIST_DIR}/rgb_b_dtcm.ld")
        set_property(TARGET pipeline_dual_hp APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/rgb_b_dtcm.ld)
    endif()
    if (DUAL_FAST_RESIZE)
        target_link_options(pipeline_dual_hp PRIVATE "LINKER:--wrap=get_image_data")
    endif()
    if (DUAL_DEMO)
        include(${CMAKE_CURRENT_LIST_DIR}/../extended_sram/extended_sram.cmake)
        extended_sram_enable(pipeline_dual_hp)   # emplacements de démo en SRAM8 ; main.cpp l'alimente (DETECTOR_RAW_SRAM8)
    endif()
    if (DUAL_DETECTOR STREQUAL "640")
        include(${CMAKE_CURRENT_LIST_DIR}/../extended_sram/extended_sram.cmake)
        extended_sram_enable(pipeline_dual_hp)   # déclare SRAM8 (MEMORY) ; main.cpp la met sous tension (DETECTOR_RAW_SRAM8)
        target_link_options(pipeline_dual_hp BEFORE PRIVATE "SHELL:-T ${CMAKE_CURRENT_LIST_DIR}/qualite640.ld")
        set_property(TARGET pipeline_dual_hp APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/qualite640.ld)
    endif()
else()
    # HE : conversions de l'imagette (droite et miroir) en Helium, identiques à la voie C
    option(DUAL_HE_FAST_PREPROCESS "HE : conversions de l'imagette en Helium (gather) à la place des boucles octet par octet" ON)
    set(DUAL_HE_PRE_SOURCES "")
    set(DUAL_HE_PRE_DEFINES "")
    if (DUAL_HE_FAST_PREPROCESS)
        set(DUAL_HE_PRE_SOURCES preprocess_helium.cpp)
        set(DUAL_HE_PRE_DEFINES DUAL_HE_FAST_PREPROCESS=1)
        # Miroir Helium : OFF par défaut, il fige le HE dans ethosu_wait sur la carte (cause non trouvée)
        option(DUAL_HE_MIRROR_MVE "HE : miroir de l'imagette en Helium (bloque le HE sur la carte)" OFF)
        if (DUAL_HE_MIRROR_MVE)
            message(WARNING "DUAL_HE_MIRROR_MVE : l'option fige le HE dans ethosu_wait sur la carte (cause non trouvée) ; mesurer avant de l'activer.")
            list(APPEND DUAL_HE_PRE_DEFINES DUAL_HE_MIRROR_MVE=1)
        endif()
    endif()
    # R2 (REQ-035) : NPU du HE calmé avant l'activation de son IRQ (dual_he_boot.cpp), comme le HP depuis la v6.1 (R6)
    option(DUAL_HE_NPU_CALM "HE : calmer l'Ethos-U avant d'activer son IRQ (reset du HE seul pendant une inférence)" ON)
    set(DUAL_HE_BOOT_DEFINES "")
    if (DUAL_HE_NPU_CALM)
        set(DUAL_HE_BOOT_DEFINES DUAL_HE_NPU_CALM=1)
    endif()
    # Arène du HE en SRAM0 libre (he_arena_sram0.ld) au lieu de SRAM1, partagée avec l'arène du détecteur du HP
    # (contention sous le NPU du HP). OFF : image inchangée à l'octet.
    option(DUAL_HE_ARENA_SRAM0 "HE : arène TFLM en SRAM0 (0x023B8400, 293 888 o) au lieu de SRAM1" ON)
    if (DUAL_DETECTOR STREQUAL "640" AND DUAL_HE_ARENA_SRAM0)
        message(FATAL_ERROR
            "DUAL_DETECTOR=640 + DUAL_HE_ARENA_SRAM0=ON : recouvrement en SRAM0.\n"
            "  La zone partagée 640 (dual_shared_640.ld) va de 0x02361000 à 0x023DA000 ;\n"
            "  l'arène du HE (he_arena_sram0.ld) va de 0x023B8400 à 0x02400000 : elles se recouvrent de 0x023B8400 à 0x023DA000.\n"
            "  Ajouter -DDUAL_HE_ARENA_SRAM0=OFF pour garder l'arène du HE en SRAM1 (comme avant la v6.7).")
    endif()
    set(DUAL_HE_ARENE_SZ 0x00080000)
    if (DUAL_HE_ARENA_SRAM0)
        set(DUAL_HE_ARENE_SZ 0x00047C00)
    endif()
    alif_add_runner(pipeline_dual_he
        SOURCES main_he.cpp dual_he_boot.cpp ${CPP_DIR}/pipeline_runner/tflm_model.cpp ${DUAL_HE_PRE_SOURCES}
        MODEL_DIR ${MODEL_DIR}
        ACTIVATION_BUF_SZ ${DUAL_HE_ARENE_SZ}
        INCLUDE_DIRS ${CPP_DIR}/pipeline_runner ${CPP_DIR}/crop ${CPP_DIR}/dual_mailbox ${CMAKE_CURRENT_LIST_DIR}
        DEFINES ${DUAL_REJET_DEFINES} ${DUAL_HE_PRE_DEFINES} ${DUAL_HE_BOOT_DEFINES} ${DUAL_HASH_DEFINES})
    set(DUAL_TARGET pipeline_dual_he)
    if (DUAL_HE_ARENA_SRAM0)
        target_link_options(pipeline_dual_he BEFORE PRIVATE "SHELL:-T ${CMAKE_CURRENT_LIST_DIR}/he_arena_sram0.ld")
        set_property(TARGET pipeline_dual_he APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/he_arena_sram0.ld)
    endif()
    if (DUAL_HE_NPU_CALM)
        target_link_options(pipeline_dual_he PRIVATE "LINKER:--wrap=arm_ethosu_npu_init")
    endif()
endif()
dual_enable(${DUAL_TARGET})
keep_debug_enable(${DUAL_TARGET})
