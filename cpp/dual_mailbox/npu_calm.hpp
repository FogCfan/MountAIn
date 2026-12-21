// Calme de l'Ethos-U avant l'activation de son IRQ (R6 sur le HP ; même défaut possible sur le HE, R2).
//
// Un reset du seul cœur ne remet pas son NPU à zéro. Si l'Ethos-U finit une inférence pendant que le cœur redémarre, son
// interruption reste levée ; arm_ethosu_npu_init() active l'IRQ AVANT ethosu_init() : le cœur entre dans
// ethosu_irq_handler avec un pilote non initialisé et reste dans FaultDump. Preuve sur le HP : 14 resets sur 14 en faute
// sans ce calme. Le HE est en service à ~75 % du temps (NPU occupé une part de cela) : un reset du HE seul tombe
// pendant une inférence de NPU une fois sur plusieurs, d'où des reprises « jamais ».
//
// Séquence (R : maquette ou registres réels) : CMD = arrêt + effacement de l'IRQ + queues d'horloge et d'alimentation,
// puis effacement de l'IRQ en attente dans le NVIC. Testée sur l'hôte avec une maquette (host_he_resume.cpp).
#pragma once

#include <cstdint>

namespace dual {

constexpr uint32_t kNpuCmdOffset = 0x08u;
// CMD : transition_to_running_state = 0 (arrêt), clear_irq = 1, clock_q_enable = 1, power_q_enable = 1
constexpr uint32_t kNpuCmdCalm = 0x0Eu;

template <class R>
inline void calm_npu(R& r) {
    r.npu_write_cmd(kNpuCmdCalm);
    r.dsb();
    r.nvic_clear_pending();
    r.dsb_isb();
}

}  // namespace dual
