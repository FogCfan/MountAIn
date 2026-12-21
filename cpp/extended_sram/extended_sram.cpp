#include "extended_sram.hpp"

#include "RTE_Components.h"
#include CMSIS_device_header
#include "platform_drivers.h"  // set_power_run_profile(), run_profile_t et masques (aipm.h)

// Profil d'exécution appliqué par platform_init(). Le SDK prévoit de le modifier
// puis de le réappliquer (commentaire de set_power_profiles(), platform_drivers.c).
extern "C" run_profile_t default_runprof;

namespace extended_sram {
namespace {

// Adresses et tailles : global_map.h de cmsis-alif (AE722F80F55D5). SRAM9_A
// (256 Kio) et SRAM9_B (512 Kio) sont contigus et partagent un bit
// d'alimentation ; SRAM7 en a trois. Les commentaires d'aipm.h nomment SRAM6A/B
// « Modem ITCM/DTCM » et SRAM7 « XTENSA ITCM » ; platform_drivers.c appelle
// l'ensemble « modem RAM ».
constexpr Bank kBanks[kBankCount] = {
    {"SRAM9", 0x60000000u, 0x000C0000u, SRAM9_MASK},
    {"SRAM6A", 0x62000000u, 0x00100000u, SRAM6A_MASK},
    {"SRAM6B", 0x62400000u, 0x00100000u, SRAM6B_MASK},
    {"SRAM7", 0x63000000u, 0x00080000u, SRAM7_1_MASK | SRAM7_2_MASK | SRAM7_3_MASK},
    {"SRAM8", 0x63200000u, 0x00200000u, SRAM8_MASK},
};

// Une seule région MPU couvre les cinq blocs (les trous entre eux ne sont jamais adressés).
constexpr uint32_t kMpuBase = 0x60000000u;
constexpr uint32_t kMpuLimit = 0x633FFFFFu;
// Index MAIR 0 : mémoire normale, write-through, read-allocate. C'est l'attribut
// que MPU_Load_Regions() (platform_drivers.c) donne à SRAM0 et SRAM1.
constexpr uint32_t kMairNormalWriteThrough = 0;

int g_region = -1;

}  // namespace

const Bank& bank(int index) { return kBanks[index]; }

size_t total_size() {
    size_t total = 0;
    for (const Bank& b : kBanks) total += b.size;
    return total;
}

uint32_t power_on(uint32_t extra_power_domains) {
    run_profile_t profile = default_runprof;
    for (const Bank& b : kBanks) profile.memory_blocks |= b.power_mask;
    // Les bits de memory_blocks ne suffisent pas : sans ces deux domaines, le
    // Secure Enclave accepte le profil mais laisse SRAM6 à SRAM9 hors tension
    // (FAQ d'Alif, « How do I enable SRAM6 through SRAM9 in an application? »).
    // Constaté sur la carte le 2026-11-20 : la première lecture de SRAM9 bloque
    // alors le cœur, sans erreur de bus.
    profile.power_domains |= PD_SRAM_CTRL_AON_MASK | PD_SRAMS_MASK | extra_power_domains;
    const uint32_t err = set_power_run_profile(profile);
    if (err == 0) default_runprof = profile;  // le SDK et l'application gardent la même copie
    return err;
}

int map_in_mpu() {
    if (g_region >= 0) return g_region;
    const uint32_t count = (MPU->TYPE & MPU_TYPE_DREGION_Msk) >> MPU_TYPE_DREGION_Pos;
    int free_region = -1;
    for (uint32_t r = 0; r < count; ++r) {
        MPU->RNR = r;
        const uint32_t rlar = MPU->RLAR;
        if ((rlar & MPU_RLAR_EN_Msk) == 0) {
            if (free_region < 0) free_region = static_cast<int>(r);
            continue;
        }
        // Deux régions qui se chevauchent : toute adresse commune lève une MemManage fault.
        const uint32_t base = MPU->RBAR & MPU_RBAR_BASE_Msk;
        const uint32_t limit = (rlar & MPU_RLAR_LIMIT_Msk) | 0x1Fu;
        if (base <= kMpuLimit && limit >= kMpuBase) return -2;
    }
    if (free_region < 0) return -1;
    __DMB();
    ARM_MPU_SetRegion(static_cast<uint32_t>(free_region),
                      ARM_MPU_RBAR(kMpuBase, ARM_MPU_SH_NON, 0 /* RW */, 1 /* NP */, 1 /* XN */),
                      ARM_MPU_RLAR(kMpuLimit, kMairNormalWriteThrough));
    __DSB();
    __ISB();
    g_region = free_region;
    return g_region;
}

bool readable(uintptr_t address) {
    // CCR.BFHFNMIGN avec FAULTMASK : à la priorité -1, une BusFault précise sur un
    // chargement est ignorée au lieu d'arrêter le cœur ; il ne reste que le
    // drapeau dans CFSR. La MPU doit déjà couvrir l'adresse : une MemManage fault
    // à cette priorité bloquerait le cœur (lockup).
    const uint32_t ccr = SCB->CCR;
    SCB->CFSR = SCB_CFSR_BUSFAULTSR_Msk;  // drapeaux effacés en écrivant 1
    SCB->CCR = ccr | SCB_CCR_BFHFNMIGN_Msk;
    __DSB();
    __ISB();
    __set_FAULTMASK(1);
    (void)*reinterpret_cast<volatile uint32_t*>(address);
    __DSB();
    __set_FAULTMASK(0);
    SCB->CCR = ccr;
    __DSB();
    __ISB();
    const uint32_t bus_faults = SCB->CFSR & SCB_CFSR_BUSFAULTSR_Msk;
    SCB->CFSR = bus_faults;
    return bus_faults == 0;
}

}  // namespace extended_sram
