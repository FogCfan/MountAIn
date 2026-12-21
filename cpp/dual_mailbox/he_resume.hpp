// Reprise du HE après un reset du HE seul (R2 de l'audit, REQ-035) : logique pure, sans matériel, testée sur l'hôte
// (cpp/dual_mailbox/host_test/host_he_resume.cpp).
//
// Constat : un reset du HE seul laisse he_ready à 1 (zone NOLOAD) et les demandes déjà publiées dans leurs emplacements.
// Pendant le démarrage du HE (plateforme, modèle : plus d'une seconde), le HP continue donc de publier jusqu'à remplir les
// deux emplacements, attend 300 ms, abandonne, puis tombe en mode « suspect » ; au retour, le HE classe d'abord ces
// demandes périmées (~90 ms chacune) avant de servir une demande utile, et rien ne sépare dans les mesures le démarrage
// du HE de la republication du HP. Règle retenue :
//   1. dès l'entrée de main() (plateforme initialisée) : he_ready = 0 et he_boot + 1 (le HP cesse de publier : image sans
//      espèce, hp_dropped, comme tout HE absent) ;
//   2. une fois le modèle prêt : toutes les demandes encore en attente sont refermées par une réponse d'état 4, sans être
//      classées (leur image est déjà passée ; le HP les acquitte, comme orphelines ou comme réponses sans espèce) ;
//   3. seulement alors : he_ready_boot = he_boot, puis he_ready = 1.
// Le HP n'est pas modifié : une réponse d'état ≠ 0 est déjà acquittée sans espèce (dual_hp_publish.cpp, pump()).
#pragma once

#include <cstdint>
#include <cstring>

#include "dual_mailbox.hpp"

namespace dual {

constexpr uint32_t kStatusStale = 4;   // Response::status : demande périmée refermée au démarrage du HE, non classée

// Referme les demandes en attente (au plus kSlots) ; rend leur nombre. Ni attente ni lecture d'imagette.
inline uint32_t drain_stale(DualMailbox& box) {
    uint32_t n = 0;
    while (n < kSlots) {
        Slot* s = box.take_pending();
        if (!s) break;
        Response& r = s->response;
        const uint32_t frame = s->request.frame;
        std::memset(&r, 0, sizeof r);
        r.frame = frame;
        r.status = kStatusStale;
        for (uint32_t k = 0; k < kMaxBoxes; ++k) r.class_id[k] = -1;
        box.complete(s);
        ++n;
    }
    return n;
}

constexpr uint32_t clamp16(uint32_t v) { return v > 0xFFFFu ? 0xFFFFu : v; }

// S : DualShared, ou une maquette portant he_ready, he_boot, he_boot_ms, he_ready_boot, he_stale.
// Étape 1 : à l'entrée de main(), `plat_ms` = durée estimée constructeur -> main().
template <class S>
inline void he_enter_main(S& g, uint32_t plat_ms) {
    g.he_ready = 0;
    g.he_boot = g.he_boot + 1;
    g.he_boot_ms = clamp16(plat_ms);
}
// Étapes 2 et 3 : `init_ms` = durée du chargement du modèle ; `ok` = classifieur prêt.
template <class S>
inline void he_become_ready(S& g, DualMailbox& box, uint32_t init_ms, bool ok) {
    g.he_stale = g.he_stale + drain_stale(box);
    g.he_boot_ms = (g.he_boot_ms & 0xFFFFu) | (clamp16(init_ms) << 16);
    g.he_ready_boot = g.he_boot;
    g.he_ready = ok ? 1u : 0u;   // jamais « prêt » par héritage de l'ancien démarrage
}

}  // namespace dual
