# Garde le sous-système de débogage (PD_DBSS) sous tension dans un firmware construit par alif_add_runner() du SDK
# du porteur, sans modifier ce SDK : la J-Link voit alors le cœur et lit les mesures du firmware (g_stats).
#
#   include(<dépôt>/cpp/keep_debug/keep_debug.cmake)
#   alif_add_runner(mon_firmware SOURCES main.cpp ...)
#   keep_debug_enable(mon_firmware)
#
# Explication dans keep_debug.c ; lecture des mesures dans docs/GUIDE_CARTE.md §6.
set(KEEP_DEBUG_DIR ${CMAKE_CURRENT_LIST_DIR})

function(keep_debug_enable TARGET)
    target_sources(${TARGET} PRIVATE ${KEEP_DEBUG_DIR}/keep_debug.c)
    # --wrap : les appels à SERVICES_set_run_cfg passent par __wrap_SERVICES_set_run_cfg (keep_debug.c)
    target_link_options(${TARGET} PRIVATE "LINKER:--wrap=SERVICES_set_run_cfg")
endfunction()
