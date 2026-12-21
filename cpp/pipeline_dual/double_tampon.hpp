// Double tampon RGB du HP (DUAL_DOUBLE_TAMPON) : l'image N+1 est redimensionnée pendant que le NPU calcule l'image N.
// Invariants I1 à I5 : voir double_tampon.cpp.
#pragma once
#include <cstdint>

struct DtStats {                       // lisible par la J-Link (g_dt_stats), 14 mots
    volatile uint32_t tours;           // images rendues par dt_image_courante()
    volatile uint32_t sync;            // dont captures synchrones : 1 au démarrage ; plus = replis
    volatile uint32_t echecs;          // captures en échec sous le NPU
    volatile uint32_t hook_us;         // dernier travail sous le NPU, complet
    volatile uint32_t hook_us_max;
    volatile uint32_t attente_us;      // dernière attente de la trame sous le NPU (0 = la caméra est en avance)
    volatile uint32_t attente_us_max;
    volatile uint32_t cam_us;          // attente + vidage du cache + redimensionnement + relance
    volatile uint32_t depasse;         // tours où le travail a fini après le NPU
    volatile uint32_t draw_sautes;     // réservé (DUAL_DRAW_SKIP_LATE, non implémenté)
    volatile uint32_t capture_us;      // réservé (DUAL_DT_MESURE_CAPTURE, non implémenté)
    volatile uint32_t capture_us_min;
    volatile uint32_t capture_us_max;
    volatile uint32_t tampon_courant;  // adresse de l'image du tour
};
extern "C" DtStats g_dt_stats;

// Début du tour : l'image N (capture synchrone si aucune n'est prête). nullptr = pas d'image ce tour ;
// *fatal = la caméra ne redémarre pas (main.cpp rend alors 1, comme avant).
uint8_t* dt_image_courante(bool* fatal);
bool dt_image_prete();
// Sous le NPU : attend la trame, la redimensionne dans l'autre tampon, relance la capture.
void dt_capturer_suivante();
// Fin du travail sous le NPU : durées et débord.
void dt_fin_travail(uint64_t debut_cycles, bool npu_fini);
