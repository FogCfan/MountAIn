# Module SRAM étendue (SRAM6 à SRAM9) pour un firmware construit par
# alif_add_runner() du SDK du porteur : source, en-tête et script d'édition de
# liens complémentaire, passé après celui du SDK sans le modifier.
#
#   include(<dépôt>/cpp/extended_sram/extended_sram.cmake)
#   alif_add_runner(mon_firmware SOURCES main.cpp ...)
#   extended_sram_enable(mon_firmware)
#
# Mode d'emploi côté code : extended_sram.hpp.
set(EXTENDED_SRAM_DIR ${CMAKE_CURRENT_LIST_DIR})

function(extended_sram_enable TARGET)
    target_sources(${TARGET} PRIVATE ${EXTENDED_SRAM_DIR}/extended_sram.cpp)
    target_include_directories(${TARGET} PRIVATE ${EXTENDED_SRAM_DIR})
    # SHELL: garde « -T » et le chemin ensemble ; sinon CMake fusionne ce « -T »
    # avec celui du SDK, et le script ne serait plus qu'un fichier d'entrée.
    # BEFORE : ld n'accepte INSERT AFTER .bss.sram1 que si la section visée est
    # déclarée par un script lu *après* celui qui contient l'INSERT.
    target_link_options(${TARGET} BEFORE PRIVATE "SHELL:-T ${EXTENDED_SRAM_DIR}/extended_sram.ld")
    set_property(TARGET ${TARGET} APPEND PROPERTY LINK_DEPENDS ${EXTENDED_SRAM_DIR}/extended_sram.ld)
endfunction()
