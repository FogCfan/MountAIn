// Double tampon RGB du HP. Invariants :
//  I1 camera_start() n'est appelée qu'après la fin du redimensionnement : le CPI n'écrit jamais raw_image pendant
//     que le CPU la lit.
//  I2 un tampon RGB n'est écrit que par le redimensionnement, et c'est toujours g_buf[g_w] avec g_pret == false.
//  I3 le tampon rendu par dt_image_courante() n'est jamais écrit avant l'appel suivant (hors J-Link et
//     DUAL_SELFTEST_FEED, en début de tour).
//  I5 premier tour et échec de capture sous le NPU : g_pret == false, dt_image_courante() refait la capture
//     synchrone d'avant ; g_dt_stats.sync vaut 1 en régime normal.
#include "double_tampon.hpp"

#ifdef DT_HOTE   // test hôte : cpp/pipeline_dual/host_test_double_tampon/
constexpr uint32_t kOctets = 64;
#define DT_SECTION
static void attendre_evenement() {}
#else
#include "model_io.hpp"
constexpr uint32_t kOctets = model::kInputWidth * model::kInputHeight * 3;
#define DT_SECTION __attribute__((aligned(32), section(".bss.dual_rgb_b"), used))
static void attendre_evenement() { __asm volatile("wfe" ::: "memory"); }
#endif

namespace board {   // SDK/runtime/board.hpp, mêmes signatures (redéclarées pour que le test hôte les simule)
uint8_t* camera_wait(uint32_t* bytes);
bool camera_start();
uint64_t cycles();
uint32_t core_clock_hz();
}
extern "C" {
bool hal_camera_set_buffer(uint8_t* buffer, const uint32_t size);   // SDK : mlek/camera/include/hal_camera.h:75
bool camera_image_ready(void);                                      // HAL/camera.c:371, sans effet de bord
DT_SECTION uint8_t g_dual_rgb_b[kOctets];
DtStats g_dt_stats;
}

namespace {
uint8_t* g_buf[2] = {nullptr, g_dual_rgb_b};   // [0] = tampon du HAL (SRAM0), appris à la première capture
int g_w = 0;            // indice du tampon que la prochaine capture écrira
bool g_pret = false;    // g_buf[g_w] porte une image complète, pas encore rendue
bool g_lancee = true;   // une capture est en cours ou finie (main() en lance une avant la boucle)

uint32_t us(uint64_t c) { return static_cast<uint32_t>(c * 1000000u / board::core_clock_hz()); }
}  // namespace

bool dt_image_prete() { return g_pret; }

uint8_t* dt_image_courante(bool* fatal) {
    *fatal = false;
    if (!g_pret) {   // I5 : premier tour ou échec sous le NPU, capture synchrone d'avant
        if (g_buf[0] && !hal_camera_set_buffer(g_buf[g_w], kOctets)) return nullptr;
        uint32_t octets = 0;
        uint8_t* p = board::camera_wait(&octets);
        g_lancee = board::camera_start();
        if (!g_lancee) { *fatal = true; return nullptr; }
        if (!p || octets != kOctets) return nullptr;
        if (!g_buf[0]) g_buf[0] = p;          // première capture : le HAL a écrit dans son propre tampon
        if (p != g_buf[g_w]) return nullptr;
        g_dt_stats.sync = g_dt_stats.sync + 1;
    }
    uint8_t* image = g_buf[g_w];
    g_w ^= 1;          // I3 : la prochaine capture écrira l'autre tampon
    g_pret = false;
    g_dt_stats.tours = g_dt_stats.tours + 1;
    g_dt_stats.tampon_courant = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(image));
    return image;
}

void dt_capturer_suivante() {
    const uint64_t a = board::cycles();
    g_pret = false;
    if (!g_buf[0] || !g_lancee || !hal_camera_set_buffer(g_buf[g_w], kOctets)) {
        g_dt_stats.echecs = g_dt_stats.echecs + 1;
        return;
    }
    while (!camera_image_ready()) attendre_evenement();   // même attente que wait_for_capture() du HAL, mais mesurée
    const uint64_t b = board::cycles();
    uint32_t octets = 0;
    uint8_t* p = board::camera_wait(&octets);   // I2 : vidage du cache, redimensionnement raw_image -> g_buf[g_w]
    g_lancee = board::camera_start();           // I1 : capture suivante seulement après le redimensionnement
    g_pret = g_lancee && p == g_buf[g_w] && octets == kOctets;
    if (!g_pret) g_dt_stats.echecs = g_dt_stats.echecs + 1;
    const uint32_t attente = us(b - a);
    g_dt_stats.attente_us = attente;
    if (attente > g_dt_stats.attente_us_max) g_dt_stats.attente_us_max = attente;
    g_dt_stats.cam_us = us(board::cycles() - a);
}

void dt_fin_travail(uint64_t debut_cycles, bool npu_fini) {
    const uint32_t d = us(board::cycles() - debut_cycles);
    g_dt_stats.hook_us = d;
    if (d > g_dt_stats.hook_us_max) g_dt_stats.hook_us_max = d;
    if (npu_fini) g_dt_stats.depasse = g_dt_stats.depasse + 1;
}
