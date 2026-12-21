// Test hôte de la logique d'échéance et du mode « HE suspect » (he_watch.hpp), horloge simulée à 400 MHz.
// Un mini-modèle du HP (file de demandes, réponses FIFO) rejoue les scénarios de l'audit : HE nominal, HE muet puis
// de retour, réponses orphelines.
#include <cstdio>
#include <deque>

#include "../he_watch.hpp"

namespace {
int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("ECHEC ligne %d : %s\n", __LINE__, #c); ++g_fail; } } while (0)
constexpr uint32_t kHz = 400000000u;
constexpr uint64_t ms(uint32_t n) { return static_cast<uint64_t>(kHz) / 1000u * n; }

// Modèle : `in_flight` = demandes publiées non acquittées (dates de publication) ; `ready` = réponses déjà écrites par le HE.
struct Model {
    dual::HeWatch w;
    std::deque<uint64_t> pending;   // demandes attendues par le HP (images en file)
    uint32_t in_flight = 0, ready = 0, used = 0, orphan_acks = 0;
    Model() { w.init(kHz); }
    void post(uint64_t now) { pending.push_back(now); ++in_flight; }
    // équivalent de pump() pour la tête de file ; rend vrai si une image a été rendue avec espèce
    bool pump(uint64_t now) {
        while (w.response_is_orphan() && ready > 0) { --ready; --in_flight; ++orphan_acks; w.orphan_purged(); }
        if (pending.empty()) return false;
        if (ready > 0) { --ready; --in_flight; pending.pop_front(); w.answered(); ++used; return true; }
        if (w.expired(now, pending.front())) {
            w.abandon(static_cast<uint32_t>(pending.size()));
            pending.clear();
        }
        return false;
    }
};
}  // namespace

int main() {
    {   // nominal : réponse en 100 ms, jamais d'échéance
        Model m; m.post(0); m.ready = 1;
        CHECK(m.pump(ms(100))); CHECK(!m.w.suspect); CHECK(m.w.timeouts == 0);
    }
    {   // HE muet : l'échéance tombe à 300 ms, pas avant
        Model m; m.post(0);
        CHECK(!m.pump(ms(299))); CHECK(!m.w.suspect);
        CHECK(!m.pump(ms(301))); CHECK(m.w.suspect); CHECK(m.w.timeouts == 1); CHECK(m.w.abandoned == 1);
        CHECK(!m.w.may_wait());   // plus d'attente en mode suspect
    }
    {   // le HE revient : la réponse orpheline est purgée, le soupçon levé, la demande suivante est servie normalement
        Model m; m.post(0); m.post(ms(50));
        m.pump(ms(400));   // deux demandes abandonnées
        CHECK(m.w.abandoned == 2);
        m.ready = 2;       // le HE sert (tard) les deux anciennes
        m.post(ms(900)); m.pump(ms(900));
        CHECK(m.orphan_acks == 2 && m.w.abandoned == 0 && !m.w.suspect && m.w.orphans == 2);
        CHECK(m.in_flight == 1 && m.used == 0);   // la nouvelle demande reste attendue, rien n'a été pris à tort
        m.ready = 1; CHECK(m.pump(ms(1000))); CHECK(m.used == 1);
    }
    {   // réponse orpheline qui arrive avant une nouvelle demande : jamais attribuée à l'image suivante
        Model m; m.post(0); m.pump(ms(350));
        m.post(ms(360)); m.ready = 1;   // le HE n'a répondu qu'à l'ancienne
        CHECK(!m.pump(ms(361))); CHECK(m.used == 0 && m.w.orphans == 1);
    }
    {   // plusieurs échéances d'affilée : le compteur suit, le HE reste suspect
        Model m; m.post(0); m.pump(ms(301)); m.post(ms(310)); m.pump(ms(700));
        CHECK(m.w.timeouts == 2 && m.w.abandoned == 2 && m.w.suspect);
    }
    std::printf(g_fail ? "he_watch : %d échec(s)\n" : "he_watch : OK\n", g_fail);
    return g_fail ? 1 : 0;
}
