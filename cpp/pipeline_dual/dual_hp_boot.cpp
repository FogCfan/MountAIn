// Côté HP : initialise la zone partagée avant main() (le magic en dernier), sans toucher au firmware du détecteur.
#include <cstdint>

#include "dual_shared.hpp"

// R6 (audit du HP seul) : un reset du seul cœur HP ne remet pas le NPU à zéro. Si l'Ethos-U a une
// interruption en attente, arm_ethosu_npu_init() active l'IRQ AVANT ethosu_init() : le HP entre dans ethosu_irq_handler
// avec un pilote non initialisé et reste dans FaultDump. On calme donc le NPU juste avant (--wrap=arm_ethosu_npu_init,
// voir CMakeLists.txt), à un moment où son domaine est alimenté. Même séquence que scripts/board/jlink/reset_hp_npu_calme.jlink.
extern "C" {
int __real_arm_ethosu_npu_init(void);
int __wrap_arm_ethosu_npu_init(void) {
    constexpr uintptr_t kNpuBase = 0x400E1000u;   // NPU_HP_BASE
    constexpr uint32_t kNpuIrq = 55u;             // NPU_HP_IRQ_IRQn
    // CMD (0x08) : transition_to_running_state = 0 (arrêt), clear_irq = 1, clock_q_enable = 1, power_q_enable = 1
    *reinterpret_cast<volatile uint32_t*>(kNpuBase + 0x08u) = 0x0Eu;
    __asm volatile("dsb" ::: "memory");
    *reinterpret_cast<volatile uint32_t*>(0xE000E280u + 4u * (kNpuIrq / 32u)) = 1u << (kNpuIrq % 32u);   // NVIC ICPR
    __asm volatile("dsb\n isb" ::: "memory");
    return __real_arm_ethosu_npu_init();
}
}

#ifdef DUAL_HP_DEFAUT
// État Défaut : la faute est notée, puis le cœur HP est réinitialisé seul (SYSRESETREQ) après 2 s d'attente.
// Choix : reset du cœur plutôt qu'une réinitialisation « propre » en place : caméra, LCD, NPU et TFLM repartent de
// zéro par le chemin de démarrage déjà validé (R6, __wrap_arm_ethosu_npu_init calme le NPU) ; les reprises du HP seul
// sont validées 10/10. g_dual_inject_fault : variable .bss, remise à 0 par le reset.
extern "C" {
volatile uint32_t g_dual_inject_fault = 0;
void dual_hp_defaut_noter(uint32_t code) {
    g_dual.hp_faults = g_dual.hp_faults + 1;
    g_dual.hp_fault_code = code;
    g_dual.hp_fault_mark = kFaultMark;
    dual::port::clean(&g_dual.boot_id, 32);   // la ligne de boot_id porte ces trois champs
    __asm volatile("dsb" ::: "memory");
}
[[noreturn]] void dual_hp_defaut_reset() {
    __asm volatile("dsb\n isb" ::: "memory");
    *reinterpret_cast<volatile uint32_t*>(0xE000ED0Cu) = 0x05FA0004u;   // SCB->AIRCR : VECTKEY | SYSRESETREQ
    for (;;) __asm volatile("dsb");
}
}
#endif

namespace {
__attribute__((constructor)) void dual_hp_boot() {
    // Magic à 0 en premier : un HE resté sur l'ancien démarrage (zone NOLOAD) doit s'arrêter avant la remise à zéro.
    g_dual.magic = 0;
#ifdef DUAL_HP_DEFAUT
    if (g_dual.hp_fault_mark == kFaultMark) {
        g_dual.hp_fault_mark = 0;               // reprise après Défaut : hp_faults et hp_fault_code sont conservés
    } else {
        g_dual.hp_faults = 0;                   // démarrage à froid (zone NOLOAD : valeurs aléatoires)
        g_dual.hp_fault_code = 0;
    }
#endif
    g_dual.boot_id = 0;
    dual::port::clean(&g_dual.boot_id, sizeof g_dual.boot_id);   // le HE voit tout de suite que le HP redémarre
    __asm volatile("dsb" ::: "memory");
    g_dual.version = 1;
    g_dual.hp_boot = g_dual.hp_boot + 1;
    g_dual.he_ready = 0;
    g_dual.sync_mode = 0;
    g_dual.he_served = 0;
    g_dual.he_rejected = 0;     // compteurs du HE, remis à zéro ici (zone NOLOAD) avant que le HE ne lise le magic
    g_dual.he_classified = 0;
    // Zone NOLOAD : aucun compteur n'est nul au démarrage à froid, il faut tous les remettre à zéro.
    g_dual.rtt_us = 0;
    g_dual.hp_posted = 0;
    g_dual.hp_collected = 0;
    g_dual.hp_stalls = 0;
    g_dual.hp_stall_us_max = 0;
    g_dual.e2e_us = 0;
    g_dual.e2e_us_max = 0;
    g_dual.hp_crop_us = 0;
    g_dual.hp_dropped = 0;
    dual::DualMailbox(&g_dual.box).reset();
    __asm volatile("dsb" ::: "memory");
    g_dual.magic = kDualMagic;
    // Identifiant de ce démarrage (hp_boot a changé, donc l'identifiant aussi) : le HE le mémorise et s'arrête s'il change.
    g_dual.boot_id = g_dual.hp_boot != 0 ? g_dual.hp_boot : 1u;
    dual::port::clean(&g_dual.boot_id, sizeof g_dual.boot_id);
    __asm volatile("dsb" ::: "memory");
}
}  // namespace
