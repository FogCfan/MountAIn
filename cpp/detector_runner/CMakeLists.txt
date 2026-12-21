# Détecteur sur la carte : caméra -> MDv6-YOLOv10-c sur l'Ethos-U -> décodage sur le M55 -> boîtes sur le LCD
# (cf. REQ-007 à REQ-012, REQ-021, REQ-023, REQ-024). Construit avec le SDK du porteur, non modifié ; le
# décodeur est celui de cpp/yolov10_decode/, comparé sur hôte à la référence Python.
#
# Le modèle vient de scripts/npu/sdk_eval_detector.py, qui écrit dans model_io.json les constantes du décodeur
# (classes, pas, seuils, plancher des logits de classe), puis d'alif-aidge-gen-model.
#
#   source scripts/board/env.sh
#   cmake -S cpp/detector_runner -B build/detector_runner_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
#         -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/exports/npu/<export>/generated
#   cmake --build build/detector_runner_hp -j8       # -> build/detector_runner_hp/detector_runner.mram.bin
#
# Suite (flash, lecture des mesures par la J-Link) : docs/GUIDE_CARTE.md.
cmake_minimum_required(VERSION 3.21)

get_filename_component(ALIF_SDK_DEFAULT "${CMAKE_CURRENT_LIST_DIR}/../../external/organisateur/alif_aidge_sdk" ABSOLUTE)
set(ALIF_SDK "${ALIF_SDK_DEFAULT}" CACHE PATH "SDK du porteur (alif_aidge_sdk)")
if (NOT EXISTS "${ALIF_SDK}/cmake/alif_runner.cmake")
    message(FATAL_ERROR "ALIF_SDK = ${ALIF_SDK} : alif_aidge_sdk introuvable (option -DALIF_SDK=<chemin>)")
endif()

include(${ALIF_SDK}/cmake/alif_toolchain.cmake)
project(detector_runner LANGUAGES C CXX ASM)
include(${ALIF_SDK}/cmake/alif_runner.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../keep_debug/keep_debug.cmake)

set(MODEL_DIR "" CACHE PATH "Sortie d'alif-aidge-gen-model (model_data.cc, model_io.hpp)")
set(DETECTION_MAX_DET "5" CACHE STRING "Détections retenues par image, au plus (REQ-012)")
set(LCD_IMAGE_SCALE "1" CACHE STRING "Zoom entier de l'image du modèle sur le LCD")
set(DETECTOR_ARENA "0x00200000" CACHE STRING "Arène TFLM en octets (ACTIVATION_BUF_SZ)")
option(DETECTOR_KEEP_DEBUG "Garder PD_DBSS sous tension pour la J-Link" ON)
if (NOT MODEL_DIR)
    message(FATAL_ERROR "Indiquer le modèle : -DMODEL_DIR=<export>/generated")
endif()

set(YOLOV10_DECODE_DIR ${CMAKE_CURRENT_LIST_DIR}/../yolov10_decode)
alif_add_runner(detector_runner
    SOURCES main.cpp ${YOLOV10_DECODE_DIR}/yolov10_decode.cpp
    MODEL_DIR ${MODEL_DIR}
    ACTIVATION_BUF_SZ ${DETECTOR_ARENA}
    INCLUDE_DIRS ${YOLOV10_DECODE_DIR}
    DEFINES DETECTION_MAX_DET=${DETECTION_MAX_DET}
            LCD_IMAGE_SCALE=${LCD_IMAGE_SCALE})
if (DETECTOR_KEEP_DEBUG)
    keep_debug_enable(detector_runner)
endif()

# Banc de débit du NPU (annexe « Qualité », E0) : bloc mémoire de l'arène,
# sans toucher au SDK. sram1 = comme le SDK ; sram0 / sram8 = section déplacée par un script d'édition de liens.
set(DETECTOR_ARENA_BANK "sram1" CACHE STRING "Arène TFLM : sram1 (SDK), sram0 ou sram8")
if (DETECTOR_ARENA_BANK STREQUAL "sram0")
    target_link_options(detector_runner BEFORE PRIVATE "SHELL:-T ${CMAKE_CURRENT_LIST_DIR}/arene_sram.ld")
    set_property(TARGET detector_runner APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/arene_sram.ld)
elseif (DETECTOR_ARENA_BANK STREQUAL "sram8")
    include(${CMAKE_CURRENT_LIST_DIR}/../extended_sram/extended_sram.cmake)
    extended_sram_enable(detector_runner)
    target_link_options(detector_runner BEFORE PRIVATE "SHELL:-T ${CMAKE_CURRENT_LIST_DIR}/arene_sram8.ld")
    set_property(TARGET detector_runner APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/arene_sram8.ld)
    target_compile_definitions(detector_runner PRIVATE DETECTOR_ARENA_SRAM8)
elseif (NOT DETECTOR_ARENA_BANK STREQUAL "sram1")
    message(FATAL_ERROR "DETECTOR_ARENA_BANK : sram1, sram0 ou sram8")
endif()
