// Côté HE : démarrage (R2, REQ-035). Deux choses, sans modifier le SDK :
//  1. un constructeur qui lance le compteur de cycles DWT avant platform_init() : main() en déduit la durée de la plateforme
//     (services du Secure Enclave, profil d'alimentation, NPU), à publier dans g_dual.he_boot_ms ;
//  2. le calme de l'Ethos-U avant l'activation de son IRQ (--wrap=arm_ethosu_npu_init, option DUAL_HE_NPU_CALM), comme
//     dual_hp_boot.cpp l'a fait pour le HP (R6) : un reset du HE seul pendant une inférence laisse sinon le NPU lever son
//     interruption avant que le pilote existe (npu_calm.hpp).
#include <cstdint>

#include "RTE_Components.h"
#include CMSIS_device_header
#include "npu_calm.hpp"

namespace {
__attribute__((constructor)) void dual_he_boot_early() {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}
}  // namespace

#ifdef DUAL_HE_NPU_CALM
namespace {
struct HeNpuRegs {   // NPU_HE_BASE et NPU_HE_IRQ_IRQn : mêmes valeurs que côté HP dans la carte des adresses de chaque cœur
    static constexpr uintptr_t kBase = 0x400E1000u;
    static constexpr uint32_t kIrq = 55u;
    void npu_write_cmd(uint32_t v) { *reinterpret_cast<volatile uint32_t*>(kBase + dual::kNpuCmdOffset) = v; }
    void dsb() { __asm volatile("dsb" ::: "memory"); }
    void nvic_clear_pending() {
        *reinterpret_cast<volatile uint32_t*>(0xE000E280u + 4u * (kIrq / 32u)) = 1u << (kIrq % 32u);   // NVIC ICPR
    }
    void dsb_isb() { __asm volatile("dsb\n isb" ::: "memory"); }
};
}  // namespace

extern "C" {
int __real_arm_ethosu_npu_init(void);
int __wrap_arm_ethosu_npu_init(void) {
    HeNpuRegs regs;
    dual::calm_npu(regs);
    return __real_arm_ethosu_npu_init();
}
}
#endif
