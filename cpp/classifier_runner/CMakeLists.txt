# Classifieur sur la carte : l'exemple mobilenetv2 du SDK du porteur, sans modification, avec le modèle de son choix
# et, en option, le sous-système de débogage gardé sous tension pour lire les temps mesurés par la J-Link.
#
# Le main.cpp de l'exemple tient ses mesures (temps caméra, prétraitement, NPU, affichage, images par seconde) dans
# la structure g_stats, « lisible avec un débogueur ». Mais le profil d'exécution du SDK coupe PD_DBSS : la J-Link
# ne voit alors plus le cœur, et il ne reste que la console UART2, qui demande de déplacer les cavaliers J15.
# cpp/keep_debug/ ajoute PD_DBSS au profil au moment où le SDK le demande au Secure Enclave (cf. REQ-023).
#
#   source scripts/board/env.sh
#   cmake -S cpp/classifier_runner -B build/classifier_runner_hp -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
#         -DALIF_CAMERA_MODULE=MT9M114 -DMODEL_DIR=$PWD/exports/npu/<export>/generated
#   cmake --build build/classifier_runner_hp -j8     # -> build/classifier_runner_hp/classifier_runner.mram.bin
#
# Lecture des mesures : docs/GUIDE_CARTE.md, « Mesures par la J-Link ».
cmake_minimum_required(VERSION 3.21)

get_filename_component(ALIF_SDK_DEFAULT "${CMAKE_CURRENT_LIST_DIR}/../../external/organisateur/alif_aidge_sdk" ABSOLUTE)
set(ALIF_SDK "${ALIF_SDK_DEFAULT}" CACHE PATH "SDK du porteur (alif_aidge_sdk)")
if (NOT EXISTS "${ALIF_SDK}/cmake/alif_runner.cmake")
    message(FATAL_ERROR "ALIF_SDK = ${ALIF_SDK} : alif_aidge_sdk introuvable (option -DALIF_SDK=<chemin>)")
endif()

include(${ALIF_SDK}/cmake/alif_toolchain.cmake)
project(classifier_runner LANGUAGES C CXX ASM)
include(${ALIF_SDK}/cmake/alif_runner.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../keep_debug/keep_debug.cmake)

set(MODEL_DIR "" CACHE PATH "Sortie d'alif-aidge-gen-model (model_data.cc, model_io.hpp)")
set(LCD_IMAGE_SCALE "3" CACHE STRING "Zoom entier de l'image du modèle sur le LCD")
set(CLASSIFIER_ARENA "0x00200000" CACHE STRING "Arène TFLM en octets (ACTIVATION_BUF_SZ)")
option(CLASSIFIER_KEEP_DEBUG "Garder PD_DBSS sous tension pour la J-Link" ON)
if (NOT MODEL_DIR)
    message(FATAL_ERROR "Indiquer le modèle : -DMODEL_DIR=<export>/generated")
endif()

alif_add_runner(classifier_runner
    SOURCES ${ALIF_SDK}/examples/mobilenetv2/main.cpp
    MODEL_DIR ${MODEL_DIR}
    ACTIVATION_BUF_SZ ${CLASSIFIER_ARENA}
    DEFINES LCD_IMAGE_SCALE=${LCD_IMAGE_SCALE})
if (CLASSIFIER_KEEP_DEBUG)
    keep_debug_enable(classifier_runner)
endif()
