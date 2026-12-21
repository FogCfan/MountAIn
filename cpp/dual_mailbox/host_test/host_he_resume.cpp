// Test hôte de la reprise du HE après un reset du HE seul (R2, REQ-035) : he_resume.hpp, npu_calm.hpp, take_pending().
// Un mini-HP (mêmes règles que dual_hp_publish.cpp : échéance de 300 ms, mode suspect, orphelines) et un mini-HE
// rejouent, sur la vraie boîte aux lettres, les scénarios de l'audit (section « R2 — correctif »).
//   S1 deux demandes en vol au reset      S2 demandes déjà abandonnées par le HP (orphelines)
//   S3 réponse à moitié écrite            S4 reset après la réponse, avant sa lecture
//   S5 repères de démarrage               S6 chronologie : ancien comportement contre nouveau
//   S7 NPU en vol au reset (maquette)
#define DUAL_HOST 1
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>

#include "../he_resume.hpp"
#include "../he_watch.hpp"
#include "../npu_calm.hpp"

using namespace dual;

namespace {
int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("ECHEC ligne %d : %s\n", __LINE__, #c); ++g_fail; } } while (0)

constexpr uint32_t kHz = 400000000u;
constexpr uint64_t cyc(uint32_t ms) { return static_cast<uint64_t>(kHz) / 1000u * ms; }

struct Shared {   // maquette des champs de g_dual utilisés par he_resume.hpp
    uint32_t he_ready = 1, he_boot = 0, he_boot_ms = 0, he_ready_boot = 0, he_stale = 0;
};

struct Box {
    DualMailboxMem* mem;
    DualMailbox box;
    Box() : mem(static_cast<DualMailboxMem*>(std::calloc(1, sizeof(DualMailboxMem)))), box(mem) {}
    ~Box() { std::free(mem); }
    // HP : publie une demande à `frame` (une imagette).
    bool post(uint32_t frame) {
        Slot* s = box.try_acquire();
        if (!s) return false;
        std::memset(&s->request, 0, sizeof s->request);
        s->request.frame = frame;
        s->request.n_boxes = 1;
        s->request.patch_side = kPatchSide;
        box.publish(s, 1);
        return true;
    }
    // HE : sert la demande suivante normalement (état 0).
    bool serve_one() {
        Slot* s = box.take(1);
        if (!s) return false;
        std::memset(&s->response, 0, sizeof s->response);
        s->response.frame = s->request.frame;
        s->response.n_boxes = 1;
        s->response.classified = 1;
        s->response.class_id[0] = 3;
        box.complete(s);
        return true;
    }
};

// ---- S1..S4 : scénarios unitaires sur la boîte ----
void s1_deux_en_vol() {
    Box b; Shared g;
    CHECK(b.post(10)); CHECK(b.post(11)); CHECK(!b.post(12));   // les deux emplacements sont pris
    he_enter_main(g, 700);
    CHECK(g.he_ready == 0);
    he_become_ready(g, b.box, 500, true);
    CHECK(g.he_stale == 2 && g.he_ready == 1);
    const Slot* s = b.box.poll_response();
    CHECK(s && s->response.status == kStatusStale && s->response.frame == 10 && s->response.class_id[0] == -1);
    b.box.ack();
    s = b.box.poll_response();
    CHECK(s && s->response.status == kStatusStale && s->response.frame == 11);
    b.box.ack();
    CHECK(b.box.in_flight() == 0 && b.box.poll_response() == nullptr);
    CHECK(b.post(12) && b.serve_one());                         // la demande suivante est servie normalement
    s = b.box.poll_response();
    CHECK(s && s->response.status == 0 && s->response.frame == 12 && s->response.classified == 1);
}

void s2_orphelines() {   // le HP a déjà abandonné les deux demandes (HE muet > 300 ms) : réponses purgées, soupçon levé
    Box b; Shared g; HeWatch w; w.init(kHz);
    b.post(20); b.post(21);
    w.abandon(2);
    CHECK(w.suspect && w.abandoned == 2);
    he_enter_main(g, 900);
    he_become_ready(g, b.box, 400, true);
    uint32_t purged = 0;
    while (w.response_is_orphan() && b.box.poll_response()) { b.box.ack(); w.orphan_purged(); ++purged; }
    CHECK(purged == 2 && !w.suspect && w.abandoned == 0 && b.box.in_flight() == 0);
    CHECK(b.post(22));                                          // le HP peut publier de nouveau
}

void s3_reponse_a_moitie() {   // reset du HE pendant serve() : réponse partielle, done_seq pas avancé
    Box b; Shared g;
    b.post(30);
    Slot* s = b.box.take(1);
    CHECK(s);
    s->response.frame = 30; s->response.status = 0; s->response.classified = 2; s->response.class_id[0] = 7;   // ... reset ici
    he_become_ready(g, b.box, 300, true);
    const Slot* r = b.box.poll_response();
    CHECK(r && r->response.status == kStatusStale && r->response.frame == 30 && r->response.classified == 0 &&
          r->response.class_id[0] == -1);
}

void s4_reset_apres_reponse() {   // réponse publiée, pas encore lue : le reset ne la perd pas
    Box b; Shared g;
    b.post(40); b.serve_one();
    he_become_ready(g, b.box, 300, true);
    CHECK(g.he_stale == 0);
    const Slot* r = b.box.poll_response();
    CHECK(r && r->response.status == 0 && r->response.frame == 40 && r->response.class_id[0] == 3);
}

void s5_reperes() {
    Shared g;
    g.he_boot = 4; g.he_ready_boot = 4;   // démarrage précédent
    Box b;
    he_enter_main(g, 1234);
    CHECK(g.he_boot == 5 && g.he_ready == 0 && g.he_boot_ms == 1234 && g.he_ready_boot == 4);   // pas encore « prêt »
    he_become_ready(g, b.box, 777, true);
    CHECK(g.he_ready_boot == g.he_boot && g.he_ready == 1 && (g.he_boot_ms & 0xFFFF) == 1234 && (g.he_boot_ms >> 16) == 777);
    he_enter_main(g, 70000);   // dépassement : borné, pas de débordement sur le champ « modèle »
    CHECK((g.he_boot_ms & 0xFFFF) == 0xFFFF && (g.he_boot_ms >> 16) == 0);
    he_become_ready(g, b.box, 1, false);   // classifieur en échec : jamais « prêt »
    CHECK(g.he_ready == 0 && g.he_ready_boot == g.he_boot);
}

// ---- S6 : chronologie à la milliseconde ----
struct World {
    Box b; Shared sh; HeWatch w; std::deque<std::pair<uint32_t, uint64_t>> q;   // (image, instant de publication)
    uint32_t t = 0, frame = 0, dropped = 0, species = 0, no_species = 0, orphans = 0, t_first_species = 0;
    uint32_t reset_at = 0;
    World() { w.init(kHz); }

    const Slot* next_response() {
        for (;;) {
            const Slot* s = b.box.poll_response();
            if (!s || !w.response_is_orphan()) return s;
            b.box.ack(); w.orphan_purged(); ++orphans;
        }
    }
    void pump() {
        while (w.response_is_orphan() && b.box.poll_response()) { b.box.ack(); w.orphan_purged(); ++orphans; }
        while (!q.empty()) {
            const Slot* s = next_response();
            if (!s) {
                if (w.expired(cyc(t), q.front().second)) { w.abandon(static_cast<uint32_t>(q.size())); q.clear(); }
                break;
            }
            w.answered();
            if (s->response.frame == q.front().first && s->response.status == 0) {
                ++species;
                if (reset_at && t > reset_at && !t_first_species) t_first_species = t;
            } else {
                ++no_species;
            }
            b.box.ack(); q.pop_front();
        }
    }
    void hp_frame() {   // toutes les 110 ms : une image avec animal
        pump();
        ++frame;
        Slot* slot = sh.he_ready ? b.box.try_acquire() : nullptr;
        if (!slot) { ++dropped; return; }
        b.box.publish(slot, 1);   // frame renseignée ci-dessous
        slot->request.frame = frame;   // (la demande est lue par le HE seulement après publication : simple maquette)
        q.emplace_back(frame, cyc(t));
    }
};

// Rejoue un reset du HE seul à `reset_at` ; `nouveau` : he_enter_main + drain (sinon comportement antérieur au correctif).
// Rend l'instant de la première réponse avec espèce après le reset, moins l'instant du reset.
struct Resultat { uint32_t recovery_ms, dropped, orphans, no_species; };
Resultat chronologie(bool nouveau, uint32_t plat_ms, uint32_t init_ms, uint32_t reset_at) {
    constexpr uint32_t kFrame = 110, kService = 90;
    World wd;
    wd.reset_at = reset_at;
    bool he_busy = false, he_down = false, he_prepared = false;
    uint32_t busy_until = 0, t_main = 0, t_up = 0;
    Slot* current = nullptr;
    for (wd.t = 1; wd.t < reset_at + 8000; ++wd.t) {
        const uint32_t t = wd.t;
        if (t == reset_at) {   // le reset perd le service en cours et l'état du cœur ; la SRAM partagée reste
            he_down = true; he_busy = false; current = nullptr;
            t_main = t + plat_ms; t_up = t_main + init_ms;
        }
        if (he_down) {
            if (nouveau && t == t_main) { he_enter_main(wd.sh, plat_ms); }
            if (t == t_up) {
                he_down = false;
                if (nouveau) he_become_ready(wd.sh, wd.b.box, init_ms, true);
                he_prepared = true;
            }
        } else {
            if (he_busy && t >= busy_until) {
                std::memset(&current->response, 0, sizeof current->response);
                current->response.frame = current->request.frame;
                current->response.n_boxes = 1;
                wd.b.box.complete(current);
                he_busy = false;
            }
            if (!he_busy) {
                if (Slot* s = wd.b.box.take(1)) { current = s; he_busy = true; busy_until = t + kService; }
            }
        }
        if (t % kFrame == 0) wd.hp_frame();
    }
    (void)he_prepared;
    Resultat r{};
    r.recovery_ms = wd.t_first_species ? wd.t_first_species - reset_at : 0;
    r.dropped = wd.dropped; r.orphans = wd.orphans; r.no_species = wd.no_species;
    return r;
}

void s6_chronologie() {
    // reset à 1000 ms, HE mid-service ; démarrage 700 ms (plateforme) + 500 ms (modèle) = 1,2 s
    const Resultat ancien = chronologie(false, 700, 500, 1000);
    const Resultat nouveau = chronologie(true, 700, 500, 1000);
    std::printf("  S6 reset 1,2 s : reprise ancien %u ms, nouveau %u ms (surcoût de republication : %d et %d ms)\n",
                ancien.recovery_ms, nouveau.recovery_ms, static_cast<int>(ancien.recovery_ms) - 1200,
                static_cast<int>(nouveau.recovery_ms) - 1200);
    CHECK(nouveau.recovery_ms > 0 && ancien.recovery_ms > 0);
    // nouveau : démarrage + une période d'image (publication) + service + une période (lecture) au plus
    CHECK(nouveau.recovery_ms <= 1200 + 110 + 90 + 110);
    CHECK(nouveau.recovery_ms < ancien.recovery_ms);   // les demandes périmées n'occupent plus le HE ni les emplacements
    CHECK(nouveau.recovery_ms < 2000);                 // REQ-035 tenue pour un démarrage de 1,2 s
    // démarrage plus long (2,5 s) : le surcoût de republication reste le même, indépendant de la durée du démarrage
    const Resultat long_n = chronologie(true, 1500, 1000, 1000);
    CHECK(long_n.recovery_ms > 0 && long_n.recovery_ms <= 2500 + 110 + 90 + 110);
    // reset à un autre instant du service : même borne
    for (uint32_t r : {1003u, 1045u, 1099u}) {
        const Resultat x = chronologie(true, 700, 500, r);
        CHECK(x.recovery_ms > 0 && x.recovery_ms <= 1200 + 110 + 90 + 110);
    }
}

// ---- S7 : NPU en vol au reset (maquette de l'hypothèse « NPU laissé en vol ») ----
struct MockNpu {
    bool running = false, irq_line = false, nvic_pending = false, driver_ready = false, fault = false;
    void npu_write_cmd(uint32_t v) {
        if (!(v & 1u)) running = false;     // arrêt : plus d'inférence en cours
        if (v & 2u) irq_line = false;       // clear_irq
    }
    void dsb() {}
    void nvic_clear_pending() { nvic_pending = false; }
    void dsb_isb() {}
    // Le NPU finit son inférence pendant que le cœur redémarre : l'IRQ reste levée (le NVIC la voit en attente)
    void npu_finishes() { if (running) { running = false; irq_line = true; nvic_pending = true; } }
    // arm_ethosu_npu_init() : IRQ activée AVANT ethosu_init()
    void arm_ethosu_npu_init() { if ((irq_line || nvic_pending) && !driver_ready) fault = true; driver_ready = true; }
};

void s7_npu_en_vol() {
    {   // sans calme : faute
        MockNpu n; n.running = true; n.npu_finishes(); n.arm_ethosu_npu_init();
        CHECK(n.fault);
    }
    {   // avec calme, l'inférence finit avant le calme (pendant platform_init)
        MockNpu n; n.running = true; n.npu_finishes(); calm_npu(n); n.arm_ethosu_npu_init();
        CHECK(!n.fault && n.driver_ready);
    }
    {   // avec calme, l'inférence tourne encore au moment du calme
        MockNpu n; n.running = true; calm_npu(n); n.npu_finishes(); n.arm_ethosu_npu_init();
        CHECK(!n.fault && !n.running);
    }
    {   // NPU au repos : le calme ne change rien
        MockNpu n; calm_npu(n); n.arm_ethosu_npu_init();
        CHECK(!n.fault && n.driver_ready);
    }
    CHECK(kNpuCmdCalm == 0x0Eu && kNpuCmdOffset == 0x08u);   // mêmes valeurs que __wrap_arm_ethosu_npu_init du HP
}
}  // namespace

int main() {
    s1_deux_en_vol();
    s2_orphelines();
    s3_reponse_a_moitie();
    s4_reset_apres_reponse();
    s5_reperes();
    s6_chronologie();
    s7_npu_en_vol();
    std::printf(g_fail ? "he_resume : %d échec(s)\n" : "he_resume : OK\n", g_fail);
    return g_fail ? 1 : 0;
}
