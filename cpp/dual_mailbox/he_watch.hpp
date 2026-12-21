// Surveillance du HE côté HP (R2 de l'audit du HE, REQ-035) : logique pure, sans matériel, testable sur l'hôte
// avec une horloge simulée (cpp/dual_mailbox/host_test/host_he_watch.cpp).
//
// Principe : une demande publiée dont la réponse n'arrive pas dans `deadline` cycles (300 ms) est abandonnée avec toutes
// celles qui la suivent ; le HE est alors « suspect ». En mode suspect le HP n'attend plus jamais. Les réponses des demandes
// abandonnées (le HE peut les servir plus tard, ou après un reset : il relit done_seq en SRAM) sont des orphelines : on
// les acquitte sans les utiliser, dans l'ordre. La première réponse reçue, orpheline ou non, lève le soupçon.
#pragma once
#include <cstdint>

namespace dual {

struct HeWatch {
    uint64_t deadline = 0;      // cycles
    bool suspect = false;
    uint32_t abandoned = 0;     // demandes abandonnées dont la réponse n'a pas encore été purgée
    uint32_t timeouts = 0;      // nombre d'échéances dépassées
    uint32_t orphans = 0;       // réponses orphelines purgées

    static constexpr uint32_t kDeadlineMs = 300;
    void init(uint32_t clock_hz) { deadline = static_cast<uint64_t>(clock_hz) / 1000u * kDeadlineMs; }

    // Une demande postée à `t_posted` n'a pas de réponse à `now` : est-elle en retard ?
    bool expired(uint64_t now, uint64_t t_posted) const { return now - t_posted > deadline; }
    // Abandon de `n_in_flight` demandes : le HE devient suspect.
    void abandon(uint32_t n_in_flight) {
        abandoned += n_in_flight;
        suspect = true;
        ++timeouts;
    }
    // Une réponse est prête : si des demandes ont été abandonnées, c'est la plus ancienne d'entre elles (ordre FIFO).
    bool response_is_orphan() const { return abandoned > 0; }
    void orphan_purged() { --abandoned; ++orphans; suspect = false; }
    void answered() { suspect = false; }
    // Peut-on attendre le HE (blocage permis) ? Jamais en mode suspect.
    bool may_wait() const { return !suspect; }
};

}  // namespace dual
