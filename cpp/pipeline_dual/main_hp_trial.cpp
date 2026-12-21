// Firmware d'essai du M55-HP (tâche T4) : 1 000 allers-retours par la boîte aux lettres, en scrutation, avec le HE.
// Le résultat est dans g_trial, lisible par la J-Link (mem32 &g_trial). Latence mesurée au compteur de cycles DWT.
#include <cstdint>
#include <cstdio>

extern "C" {
#include "platform_drivers.h"
}
#include "RTE_Components.h"
#include CMSIS_device_header
#include "dual_shared.hpp"

struct DualTrial {
    uint32_t magic;          // 0x54524C31 « TRL1 » quand l'essai est fini
    uint32_t state;          // 0 démarré, 1 attente du HE, 2 essai en cours, 3 fini, 4 HE absent
    uint32_t planned;        // allers-retours prévus
    uint32_t sent;
    uint32_t ok;
    uint32_t errors;         // réponse fausse (image, nombre de boîtes ou statut)
    uint32_t timeouts;
    uint32_t cycles_min;
    uint32_t cycles_max;
    uint32_t cycles_avg;
    uint32_t us_min_x10;     // dixièmes de µs
    uint32_t us_max_x10;
    uint32_t us_avg_x10;
    uint32_t core_hz;
    uint32_t he_ready;
    uint32_t he_served;
};
extern "C" {
__attribute__((used)) DualTrial g_trial;
}

namespace {
constexpr uint32_t kRounds = 1000;
constexpr uint32_t kSpins = 100000000u;   // ~0,5 s à 400 MHz par attente

uint32_t to_us_x10(uint32_t cycles) {
    return static_cast<uint32_t>(static_cast<uint64_t>(cycles) * 10u / (SystemCoreClock / 1000000u));
}
}  // namespace

int main() {
    if (platform_init() != 0) return 1;
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    g_trial.planned = kRounds;
    g_trial.core_hz = SystemCoreClock;
    g_trial.state = 1;
    for (uint32_t i = 0; i < kSpins * 10u && g_dual.he_ready == 0; ++i) {   // le HE publie he_ready à la fin de son init
        __asm volatile("" ::: "memory");
    }
    g_trial.he_ready = g_dual.he_ready;
    if (g_dual.he_ready == 0) {
        g_trial.state = 4;
        g_trial.magic = 0x54524C31;
        for (;;) __asm volatile("wfi");
    }
    g_trial.state = 2;
    dual::DualMailbox box(&g_dual.box);
    uint64_t sum = 0;
    g_trial.cycles_min = 0xFFFFFFFFu;
    for (uint32_t i = 1; i <= kRounds; ++i) {
        dual::Request req{};
        req.frame = i;
        req.n_boxes = i % (dual::kMaxBoxes + 1);
        for (uint32_t k = 0; k < req.n_boxes; ++k) req.boxes[k] = {static_cast<float>(i), 1.0f, 2.0f, 3.0f, 0.5f, k};
        dual::Response rsp{};
        const uint32_t t0 = DWT->CYCCNT;
        const bool sent = box.post(req, kSpins);
        const bool got = sent && box.wait_response(rsp, kSpins);
        const uint32_t dt = DWT->CYCCNT - t0;
        if (sent) ++g_trial.sent;
        if (!got) {
            ++g_trial.timeouts;
            break;
        }
        if (rsp.frame != i || rsp.n_boxes != req.n_boxes || rsp.status != 0) ++g_trial.errors;
        else ++g_trial.ok;
        if (dt < g_trial.cycles_min) g_trial.cycles_min = dt;
        if (dt > g_trial.cycles_max) g_trial.cycles_max = dt;
        sum += dt;
    }
    if (g_trial.ok + g_trial.errors) g_trial.cycles_avg = static_cast<uint32_t>(sum / (g_trial.ok + g_trial.errors));
    g_trial.us_min_x10 = to_us_x10(g_trial.cycles_min);
    g_trial.us_max_x10 = to_us_x10(g_trial.cycles_max);
    g_trial.us_avg_x10 = to_us_x10(g_trial.cycles_avg);
    g_trial.he_served = g_dual.he_served;
    g_trial.state = 3;
    g_trial.magic = 0x54524C31;
    printf("T4 : %u ok, %u erreurs, %u délais\n", static_cast<unsigned>(g_trial.ok),
           static_cast<unsigned>(g_trial.errors), static_cast<unsigned>(g_trial.timeouts));
    for (;;) __asm volatile("wfi");
}
