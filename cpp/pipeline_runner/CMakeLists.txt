# Chaîne complète sur la carte : caméra -> détecteur -> décodage -> recadrage -> classifieur -> espèces sur le LCD
# (cf. REQ-007 à REQ-015, REQ-021 à REQ-023). Les deux modèles tournent sur le même cœur, l'un après l'autre.
# Construit avec le SDK du porteur, non modifié.
#
# Deux modèles, donc deux sorties d'alif-aidge-gen-model :
#   * le détecteur (scripts/npu/sdk_eval_detector.py) passe par alif_add_runner(MODEL_DIR ...), comme dans
#     cpp/detector_runner/ : espace de noms model, données g_model_data ;
#   * le classifieur (scripts/npu/sdk_export_classifier.py) ne peut pas porter les mêmes noms. Son model_io.hpp
#     est recopié dans le dossier de build sous l'espace de noms classifier_model, et son model_data.cc est
#     compilé avec g_model_data renommé en g_classifier_model_data.
# Les deux doivent avoir été exportés pour le cœur compilé (--target hp ou he).
#
#   source scripts/board/env.sh
#   cmake -S cpp/pipeline_runner -B build/pipeline_runner_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
#         -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/exports/npu/<détecteur>/generated \
#         -DCLASSIFIER_MODEL_DIR=$PWD/exports/npu/<classifieur>/generated
#   cmake --build build/pipeline_runner_hp -j8       # -> build/pipeline_runner_hp/pipeline_runner.mram.bin
#
# Avec -DPIPELINE_SELFTEST_IMAGE=<fichier>, le firmware embarque une image d'essai (RGB888 brut, à la taille
# d'entrée du détecteur) et lui applique la chaîne au démarrage : scripts/board/selftest_chain.py relit le
# résultat par la J-Link et le compare à la référence de l'hôte. Suite : docs/GUIDE_CARTE.md.
#
# Avec -DPIPELINE_VOTE=ON, l'espèce affichée est votée sur plusieurs images (cpp/vote/, -DVOTE_KEEP,
# -DVOTE_MIN_MARGIN) ; le vote est gardé dans g_vote, g_chain reste le résultat de l'image seule.
#
# Avec -DPIPELINE_FLIP=ON, le classifieur voit chaque imagette telle quelle puis retournée gauche-droite (deux
# inférences par animal) ; la référence se calcule alors avec sdk_eval_chain.py --miroir.
#
# Avec -DPIPELINE_PROBE=ON en plus, le firmware s'arrête après cet essai et garde toutes les sorties du détecteur
# dans l'arène : pour un détecteur exporté avec des sondes (sdk_eval_detector.py --taps), scripts/board/probe_npu.py
# compare chaque tenseur à celui du modèle de référence TOSA. Ce firmware ne sert qu'à ce diagnostic.
cmake_minimum_required(VERSION 3.21)

get_filename_component(ALIF_SDK_DEFAULT "${CMAKE_CURRENT_LIST_DIR}/../../external/organisateur/alif_aidge_sdk" ABSOLUTE)
set(ALIF_SDK "${ALIF_SDK_DEFAULT}" CACHE PATH "SDK du porteur (alif_aidge_sdk)")
if (NOT EXISTS "${ALIF_SDK}/cmake/alif_runner.cmake")
    message(FATAL_ERROR "ALIF_SDK = ${ALIF_SDK} : alif_aidge_sdk introuvable (option -DALIF_SDK=<chemin>)")
endif()

include(${ALIF_SDK}/cmake/alif_toolchain.cmake)
project(pipeline_runner LANGUAGES C CXX ASM)
include(${ALIF_SDK}/cmake/alif_runner.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../keep_debug/keep_debug.cmake)

set(MODEL_DIR "" CACHE PATH "Détecteur : sortie d'alif-aidge-gen-model (model_data.cc, model_io.hpp)")
set(CLASSIFIER_MODEL_DIR "" CACHE PATH "Classifieur : sortie d'alif-aidge-gen-model")
set(DETECTION_MAX_DET "5" CACHE STRING "Détections retenues par image, au plus (REQ-012)")
set(PIPELINE_ARENA "0x00200000" CACHE STRING "Arène TFLM des deux modèles, en octets (ACTIVATION_BUF_SZ)")
set(CLASSIFIER_ARENA "0x00080000" CACHE STRING "Part de l'arène réservée au classifieur, en octets (multiple de 16)")
set(PIPELINE_SELFTEST_IMAGE "" CACHE FILEPATH "Image d'essai embarquée (RGB888 brut), vide pour aucune")
option(PIPELINE_KEEP_DEBUG "Garder PD_DBSS sous tension pour la J-Link" ON)
option(PIPELINE_VOTE "Voter l'espèce affichée sur plusieurs images (cpp/vote)" OFF)
set(VOTE_KEEP "192" CACHE STRING "Vote : facteur d'oubli du cumul, en 1/256")
set(VOTE_MIN_MARGIN "0" CACHE STRING "Vote : écart moyen (codes int8) sous lequel l'espèce n'est pas affichée")
option(PIPELINE_FLIP "Classer aussi chaque imagette retournée gauche-droite" OFF)
option(PIPELINE_PROBE "S'arrêter après l'essai et garder toutes les sorties du détecteur (diagnostic du NPU)" OFF)
if (NOT MODEL_DIR OR NOT CLASSIFIER_MODEL_DIR)
    message(FATAL_ERROR "Indiquer les deux modèles : -DMODEL_DIR=<détecteur>/generated "
                        "-DCLASSIFIER_MODEL_DIR=<classifieur>/generated")
endif()
if (NOT EXISTS ${CLASSIFIER_MODEL_DIR}/model_io.hpp OR NOT EXISTS ${CLASSIFIER_MODEL_DIR}/model_data.cc)
    message(FATAL_ERROR "Pas de modèle dans ${CLASSIFIER_MODEL_DIR} (alif-aidge-gen-model --export-dir <export> --out ...)")
endif()

# --- le classifieur, second modèle du firmware
set(GENERATED_DIR ${CMAKE_BINARY_DIR}/generated)
file(READ ${CLASSIFIER_MODEL_DIR}/model_io.hpp CLASSIFIER_IO)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CLASSIFIER_MODEL_DIR}/model_io.hpp)
# alif_add_runner() vérifie le cœur visé par le détecteur ; même contrôle ici pour le classifieur
string(REGEX MATCH "kTargetSubsystem = \"([A-Z]+)\"" UNUSED "${CLASSIFIER_IO}")
if (NOT CMAKE_MATCH_1 STREQUAL ALIF_SUBSYSTEM)
    message(FATAL_ERROR "Le classifieur de ${CLASSIFIER_MODEL_DIR} est compilé par Vela pour le cœur "
                        "« ${CMAKE_MATCH_1} », ce build vise ${ALIF_SUBSYSTEM} : refaire l'export avec --target.")
endif()
foreach (ATTENDU "namespace model {" "}  // namespace model" "g_model_data" "kCropMargin")
    string(FIND "${CLASSIFIER_IO}" "${ATTENDU}" POSITION)
    if (POSITION EQUAL -1)
        message(FATAL_ERROR "${CLASSIFIER_MODEL_DIR}/model_io.hpp : « ${ATTENDU} » introuvable. Le fichier vient-il "
                            "de scripts/npu/sdk_export_classifier.py puis d'alif-aidge-gen-model ?")
    endif()
endforeach()
string(REPLACE "namespace model {" "namespace classifier_model {\n\nusing model::TensorInfo;" CLASSIFIER_IO "${CLASSIFIER_IO}")
string(REPLACE "}  // namespace model" "}  // namespace classifier_model" CLASSIFIER_IO "${CLASSIFIER_IO}")
string(REPLACE "g_model_data" "g_classifier_model_data" CLASSIFIER_IO "${CLASSIFIER_IO}")
file(CONFIGURE OUTPUT ${GENERATED_DIR}/classifier_model_io.hpp CONTENT "${CLASSIFIER_IO}" @ONLY)

# --- l'image d'essai, s'il y en a une : un tableau C dans la MRAM
set(SELFTEST_SOURCES "")
set(SELFTEST_DEFINES "")
if (PIPELINE_SELFTEST_IMAGE)
    if (NOT EXISTS ${PIPELINE_SELFTEST_IMAGE})
        message(FATAL_ERROR "PIPELINE_SELFTEST_IMAGE = ${PIPELINE_SELFTEST_IMAGE} : fichier introuvable")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PIPELINE_SELFTEST_IMAGE})
    file(SIZE ${PIPELINE_SELFTEST_IMAGE} SELFTEST_BYTES)
    file(READ ${PIPELINE_SELFTEST_IMAGE} SELFTEST_HEX HEX)
    string(REGEX REPLACE "(................................)" "\\1\n" SELFTEST_HEX "${SELFTEST_HEX}")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," SELFTEST_HEX "${SELFTEST_HEX}")
    file(CONFIGURE OUTPUT ${GENERATED_DIR}/selftest_image.cc @ONLY CONTENT
"// Image d'essai de la chaîne, générée par CMake depuis PIPELINE_SELFTEST_IMAGE. Ne pas modifier.
#include <cstdint>

extern \"C\" {
extern const uint8_t g_selftest_image[${SELFTEST_BYTES}];
extern const uint32_t g_selftest_image_len;
const uint8_t g_selftest_image[${SELFTEST_BYTES}] = {
${SELFTEST_HEX}
};
const uint32_t g_selftest_image_len = ${SELFTEST_BYTES}u;
}
")
    set(SELFTEST_SOURCES ${GENERATED_DIR}/selftest_image.cc)
    set(SELFTEST_DEFINES PIPELINE_SELFTEST=1)
    message(STATUS "Image d'essai    : ${PIPELINE_SELFTEST_IMAGE} (${SELFTEST_BYTES} octets)")
endif()
if (PIPELINE_PROBE)
    if (NOT PIPELINE_SELFTEST_IMAGE)
        message(FATAL_ERROR "PIPELINE_PROBE demande une image d'essai : -DPIPELINE_SELFTEST_IMAGE=<fichier>")
    endif()
    list(APPEND SELFTEST_DEFINES PIPELINE_PROBE=1)
endif()

set(YOLOV10_DECODE_DIR ${CMAKE_CURRENT_LIST_DIR}/../yolov10_decode)
set(CROP_DIR ${CMAKE_CURRENT_LIST_DIR}/../crop)
set(VOTE_DIR ${CMAKE_CURRENT_LIST_DIR}/../vote)
set(VOTE_SOURCES "")
set(VOTE_DEFINES "")
if (PIPELINE_VOTE)
    set(VOTE_SOURCES ${VOTE_DIR}/vote.cpp)
    set(VOTE_DEFINES PIPELINE_VOTE=1 VOTE_KEEP=${VOTE_KEEP} VOTE_MIN_MARGIN=${VOTE_MIN_MARGIN})
endif()
if (PIPELINE_FLIP)
    list(APPEND VOTE_DEFINES PIPELINE_FLIP=1)
endif()
alif_add_runner(pipeline_runner
    SOURCES main.cpp tflm_model.cpp ${YOLOV10_DECODE_DIR}/yolov10_decode.cpp ${CROP_DIR}/crop.cpp
            ${CLASSIFIER_MODEL_DIR}/model_data.cc ${SELFTEST_SOURCES} ${VOTE_SOURCES}
    MODEL_DIR ${MODEL_DIR}
    ACTIVATION_BUF_SZ ${PIPELINE_ARENA}
    INCLUDE_DIRS ${YOLOV10_DECODE_DIR} ${CROP_DIR} ${VOTE_DIR} ${GENERATED_DIR}
    DEFINES DETECTION_MAX_DET=${DETECTION_MAX_DET}
            CLASSIFIER_ARENA=${CLASSIFIER_ARENA}
            ${SELFTEST_DEFINES} ${VOTE_DEFINES})
# Les données du classifieur sous un autre nom que celles du détecteur
set_source_files_properties(${CLASSIFIER_MODEL_DIR}/model_data.cc PROPERTIES
    COMPILE_DEFINITIONS "g_model_data=g_classifier_model_data;g_model_data_len=g_classifier_model_data_len")
if (PIPELINE_KEEP_DEBUG)
    keep_debug_enable(pipeline_runner)
endif()
