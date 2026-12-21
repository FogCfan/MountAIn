// Garde le sous-système de débogage (PD_DBSS) sous tension, sans modifier le SDK du porteur.
//
// platform_init() demande au Secure Enclave un profil d'exécution sans PD_DBSS : le domaine dbgtop est alors coupé
// et la J-Link ne trouve plus les cœurs. L'éditeur de liens (option
// --wrap=SERVICES_set_run_cfg, keep_debug.cmake) fait passer chaque demande de profil par la fonction ci-dessous, qui
// ajoute le domaine avant de transmettre la demande telle quelle.
#include <stdint.h>

#include "aipm.h"

uint32_t __real_SERVICES_set_run_cfg(uint32_t handle, run_profile_t *profile, uint32_t *error_code);

uint32_t __wrap_SERVICES_set_run_cfg(uint32_t handle, run_profile_t *profile, uint32_t *error_code) {
    profile->power_domains |= PD_DBSS_MASK;
    return __real_SERVICES_set_run_cfg(handle, profile, error_code);
}
