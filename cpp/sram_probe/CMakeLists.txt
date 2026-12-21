# Sonde de la SRAM étendue (SRAM6 à SRAM9) : firmware sans modèle pour le cœur
# HP. Met les blocs sous tension, les déclare dans la MPU, les teste et mesure
# leur débit ; affiche le résultat à l'écran et sur la console. Cf. README.md.
#
#   source scripts/board/env.sh
#   cmake -S cpp/sram_probe -B build/sram_probe -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 \
#         -DALIF_CAMERA_MODULE=MT9M114
#   cmake --build build/sram_probe -j8     # -> build/sram_probe/sram_probe.mram.bin
cmake_minimum_required(VERSION 3.21)

get_filename_component(ALIF_SDK_DEFAULT "${CMAKE_CURRENT_LIST_DIR}/../../external/organisateur/alif_aidge_sdk" ABSOLUTE)
set(ALIF_SDK "${ALIF_SDK_DEFAULT}" CACHE PATH "SDK du porteur (alif_aidge_sdk)")
if (NOT EXISTS "${ALIF_SDK}/cmake/alif_runner.cmake")
    message(FATAL_ERROR "ALIF_SDK = ${ALIF_SDK} : alif_aidge_sdk introuvable (option -DALIF_SDK=<chemin>)")
endif()

include(${ALIF_SDK}/cmake/alif_toolchain.cmake)
project(sram_probe LANGUAGES C CXX ASM)
include(${ALIF_SDK}/cmake/alif_runner.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../extended_sram/extended_sram.cmake)

# Garder le sous-système de débogage (PD_DBSS) sous tension : le profil
# d'exécution du SDK le coupe, et la J-Link ne voit alors plus les cœurs.
option(SRAM_PROBE_KEEP_DEBUG "Garder PD_DBSS sous tension pour la J-Link" ON)
if (SRAM_PROBE_KEEP_DEBUG)
    set(SRAM_PROBE_KEEP_DEBUG_VALUE 1)
else()
    set(SRAM_PROBE_KEEP_DEBUG_VALUE 0)
endif()

# Arène de 1 Mio dans SRAM1 : sans modèle, elle sert de tampon de référence.
alif_add_runner(sram_probe
    SOURCES main.cpp
    ACTIVATION_BUF_SZ 0x00100000
    DEFINES SRAM_PROBE_KEEP_DEBUG=${SRAM_PROBE_KEEP_DEBUG_VALUE})
extended_sram_enable(sram_probe)
