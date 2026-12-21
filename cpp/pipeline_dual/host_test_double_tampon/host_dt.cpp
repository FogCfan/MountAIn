// Test hôte de l'alternance du double tampon : le HAL et la caméra sont simulés (cf. plan §5 étape 3).
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "double_tampon.hpp"

namespace {
uint8_t g_a[64];            // tampon interne du HAL (« A »)
uint8_t* g_set = g_a;       // tampon mémorisé par hal_camera_set_buffer
bool g_en_cours = false;    // une capture est lancée
bool g_start_echoue = false;
bool g_wait_echoue = false;
uint32_t g_numero = 0;      // numéro de la prochaine capture
uint64_t g_cycles = 0;
}  // namespace

extern "C" bool hal_camera_set_buffer(uint8_t* b, const uint32_t) { g_set = b; return true; }
extern "C" bool camera_image_ready(void) { return true; }
namespace board {
bool camera_start() {
    if (g_start_echoue) return false;
    g_en_cours = true;
    return true;
}
uint8_t* camera_wait(uint32_t* n) {
    *n = 64;
    if (!g_en_cours) return nullptr;
    g_en_cours = false;
    if (g_wait_echoue) { g_wait_echoue = false; return nullptr; }
    ++g_numero;
    std::memcpy(g_set, &g_numero, 4);
    return g_set;
}
uint64_t cycles() { return g_cycles += 100; }
uint32_t core_clock_hz() { return 1000000; }
}

#define VERIF(c, ...) do { if (!(c)) { std::printf("ECHEC ligne %d : ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); return 1; } } while (0)

static uint32_t numero(const uint8_t* p) { uint32_t k; std::memcpy(&k, p, 4); return k; }

int main() {
    g_en_cours = true;   // main() lance une capture avant la boucle
    const uint8_t* prec = nullptr;
    uint32_t k_prec = 0, nuls = 0;
    for (int tour = 0; tour < 1000; ++tour) {
        // Tour 200 : échec sous le NPU du tour 199 PUIS échec de la capture synchrone du tour 200 (image nulle, une
        // fois). Tour 100 : un seul échec sous le NPU, repris par la voie synchrone du tour 100.
        if (tour == 99 || tour == 199) g_wait_echoue = true;
        bool fatal = false;
        if (tour == 200) g_wait_echoue = true;
        uint8_t* p = dt_image_courante(&fatal);
        VERIF(!fatal, "fatal inattendu au tour %d", tour);
        if (!p) {   // échec synchrone : le tour est perdu, le suivant repart
            VERIF(tour == 200, "image nulle inattendue au tour %d", tour);
            ++nuls;
            p = dt_image_courante(&fatal);
            VERIF(p && !fatal, "pas de reprise après l'échec synchrone");
        }
        const uint32_t k = numero(p);
        if (prec) {
            VERIF(p != prec, "même tampon deux tours de suite (tour %d)", tour);
            VERIF(k == k_prec + 1, "numéro %u après %u (tour %d) : image perdue ou rendue deux fois", k, k_prec, tour);
        }
        dt_capturer_suivante();   // les échecs 99 et 199 sont injectés dans cet appel, juste avant
        VERIF(numero(p) == k, "image du tour modifiée sous le NPU (I3, tour %d)", tour);
        prec = p;
        k_prec = k;
    }
    VERIF(nuls == 1, "images nulles : %u (1 attendue)", nuls);
    VERIF(g_dt_stats.echecs == 2, "échecs sous le NPU : %u (2 attendus)", static_cast<unsigned>(g_dt_stats.echecs));
    VERIF(g_dt_stats.sync == 3, "sync : %u (1 + 2 replis attendus)", static_cast<unsigned>(g_dt_stats.sync));
    VERIF(g_dt_stats.tours == 1000, "tours : %u", static_cast<unsigned>(g_dt_stats.tours));
    // camera_start en échec : fatal
    g_start_echoue = true;
    g_wait_echoue = false;
    dt_capturer_suivante();   // rend g_pret faux (start échoue)
    bool fatal = false;
    dt_image_courante(&fatal);
    VERIF(fatal, "camera_start en échec : fatal attendu");
    std::printf("OK : 1000 tours, %u image nulle, sync %u, échecs %u\n", nuls,
                static_cast<unsigned>(g_dt_stats.sync), static_cast<unsigned>(g_dt_stats.echecs));
    return 0;
}
