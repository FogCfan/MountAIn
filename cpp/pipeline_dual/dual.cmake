# Découpe de la mémoire entre les deux images du bi-cœur (REQ-024 à REQ-026), sans modifier le SDK du porteur.
#
#   include(<dépôt>/cpp/pipeline_dual/dual.cmake)
#   alif_add_runner(mon_firmware SOURCES ...)
#   dual_enable(mon_firmware)
#
# Le script d'édition de liens du SDK est lu, ses constantes sont remplacées (la génération échoue si un motif
# manque), et le résultat prend la place de la source de la cible <cible>_linkerfile de alif_add_runner(). Un second
# -T ne suffirait pas : il ne peut redéfinir ni MEMORY ni __ROM_BASE. La carte mémoire du bi-cœur est décrite dans dual_shared.ld.
#
#   HP : MRAM 0x80008000 + 0x2F8000 ; SRAM0 3,25 Mio dès 0x02000000 ; SRAM1 2 Mio dès 0x08000000
#   HE : MRAM 0x80300000 + 0x170000 ; SRAM0 512 Kio dès 0x02380000 ; SRAM1 512 Kio dès 0x08200000
#   zone partagée : 768 Kio au plus dès 0x02340000 (dual_shared.ld, dans les deux images)
set(DUAL_DIR ${CMAKE_CURRENT_LIST_DIR})

# Découpe de la MRAM (défauts = carte du 512 et du 640 de référence, images inchangées à l'octet). Variante « selftest 640 »
# (image d'essai de 1,2 Mio dans la MRAM du HP) : -DDUAL_HP_MRAM_SIZE=0x368000 -DDUAL_HE_MRAM_BASE=0x80370000
# -DDUAL_HE_MRAM_SIZE=0x10F000 dans les DEUX builds ; le HE se flashe alors à 0x80370000.
set(DUAL_HP_MRAM_SIZE 0x002F8000 CACHE STRING "taille de la MRAM du HP")
set(DUAL_HE_MRAM_BASE 0x80300000 CACHE STRING "adresse de la MRAM du HE")
set(DUAL_HE_MRAM_SIZE 0x00170000 CACHE STRING "taille de la MRAM du HE")

function(dual_replace VAR MOTIF REMPLACEMENT)
    string(FIND "${${VAR}}" "${MOTIF}" POSITION)
    if (POSITION EQUAL -1)
        message(FATAL_ERROR "Script d'édition de liens du SDK : « ${MOTIF} » introuvable (le SDK a-t-il changé ?)")
    endif()
    string(REPLACE "${MOTIF}" "${REMPLACEMENT}" ${VAR} "${${VAR}}")
    set(${VAR} "${${VAR}}" PARENT_SCOPE)
endfunction()

function(dual_enable TARGET)
    set(SDK_LD ${ALIF_SDK}/linker/AE722F80F55D5-RTSS-${ALIF_SUBSYSTEM}.ld)
    file(READ ${SDK_LD} LD)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${SDK_LD})
    if (ALIF_SUBSYSTEM STREQUAL "HP")
        dual_replace(LD "__ROM_SIZE = 0x00477000;" "__ROM_SIZE = ${DUAL_HP_MRAM_SIZE};")
        if (DUAL_DETECTOR STREQUAL "640")   # carte « Qualité » : SRAM0 = arène du 640 seule (qualite640.ld)
            dual_replace(LD "SRAM0 (rwx) : ORIGIN = 0x02000000, LENGTH = 0x00400000"
                            "SRAM0 (rwx) : ORIGIN = 0x02000000, LENGTH = 0x00361000")
        else()
            dual_replace(LD "SRAM0 (rwx) : ORIGIN = 0x02000000, LENGTH = 0x00400000"
                            "SRAM0 (rwx) : ORIGIN = 0x02000000, LENGTH = 0x00340000")
        endif()
        dual_replace(LD "SRAM1 (rwx) : ORIGIN = 0x08000000, LENGTH = 0x00280000"
                        "SRAM1 (rwx) : ORIGIN = 0x08000000, LENGTH = 0x00200000")
    else()
        dual_replace(LD "__ROM_BASE = 0x80008000;" "__ROM_BASE = ${DUAL_HE_MRAM_BASE};")
        dual_replace(LD "__ROM_SIZE = 0x0047F000;" "__ROM_SIZE = ${DUAL_HE_MRAM_SIZE};")
        if (DUAL_DETECTOR STREQUAL "640")   # la zone partagée occupe 0x02361000-0x023DA000
            dual_replace(LD "SRAM0 (rwx) : ORIGIN = 0x02000000, LENGTH = 0x00400000"
                            "SRAM0 (rwx) : ORIGIN = 0x023E0000, LENGTH = 0x00020000")
        else()
            dual_replace(LD "SRAM0 (rwx) : ORIGIN = 0x02000000, LENGTH = 0x00400000"
                            "SRAM0 (rwx) : ORIGIN = 0x02380000, LENGTH = 0x00080000")
        endif()
        dual_replace(LD "SRAM1 (rwx) : ORIGIN = 0x08000000, LENGTH = 0x00280000"
                        "SRAM1 (rwx) : ORIGIN = 0x08200000, LENGTH = 0x00080000")
    endif()
    set(NOUVEAU ${CMAKE_BINARY_DIR}/AE722F80F55D5-RTSS-${ALIF_SUBSYSTEM}-dual.ld)
    file(CONFIGURE OUTPUT ${NOUVEAU} CONTENT "${LD}" @ONLY)
    set_source_files_properties(${NOUVEAU} PROPERTIES LANGUAGE C)
    set_property(TARGET ${TARGET}_linkerfile PROPERTY SOURCES ${NOUVEAU})

    target_sources(${TARGET} PRIVATE ${DUAL_DIR}/dual_shared.cpp)
    target_include_directories(${TARGET} PRIVATE ${DUAL_DIR} ${DUAL_DIR}/../dual_mailbox)
    # SHELL et BEFORE : voir cpp/extended_sram/extended_sram.cmake
    if (DUAL_DETECTOR STREQUAL "640")
        set(DUAL_SHARED_LD ${DUAL_DIR}/dual_shared_640.ld)
    else()
        set(DUAL_SHARED_LD ${DUAL_DIR}/dual_shared.ld)
    endif()
    target_link_options(${TARGET} BEFORE PRIVATE "SHELL:-T ${DUAL_SHARED_LD}")
    set_property(TARGET ${TARGET} APPEND PROPERTY LINK_DEPENDS ${DUAL_SHARED_LD})
endfunction()
