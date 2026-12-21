// Test hôte de la boîte aux lettres à double tampon : deux fils d'exécution jouent le HP et le HE (cf. REQ-026).
//   host_mailbox   -> code de sortie 0 si tout passe
// Le HE est plus lent que le HP (attente active après la lecture) ; le HE relit les imagettes après son attente et
// vérifie qu'elles n'ont pas changé : un emplacement réécrit par le HP pendant la lecture serait vu.
#define DUAL_HOST 1
#include <atomic>
#include <cstdio>
#include <cstring>
#include <thread>

#include "dual_mailbox.hpp"

using namespace dual;

static std::atomic<int> g_fail{0};
#define CHECK(c) do { if (!(c)) { std::printf("ÉCHEC ligne %d : %s\n", __LINE__, #c); ++g_fail; } } while (0)

static uint32_t mix(uint32_t frame, uint32_t k, uint32_t i) { return (frame * 2654435761u) ^ (k * 40503u) ^ (i * 2246822519u); }

static uint32_t patch_sum(const uint8_t* p, uint32_t n) {
    uint32_t s = 2166136261u;
    for (uint32_t i = 0; i < n; ++i) s = (s ^ p[i]) * 16777619u;
    return s;
}

// Imagette de test : octets dépendant de (image, rang) ; seuls quelques octets sont écrits (assez pour trahir un
// mélange entre images), le reste garde son contenu précédent.
static constexpr uint32_t kTouched = 64;
static void fill(Slot* s, uint32_t frame, uint32_t n) {
    s->request.frame = frame;
    s->request.n_boxes = n;
    s->request.patch_side = kPatchSide;
    for (uint32_t k = 0; k < n; ++k) {
        for (uint32_t i = 0; i < kTouched; ++i) s->patches[k][i * 7] = static_cast<uint8_t>(mix(frame, k, i));
        s->patches[k][kPatchBytes - 1] = static_cast<uint8_t>(frame);
        s->request.patch_hash[k] = patch_sum(s->patches[k], kPatchBytes);
    }
}

static void run(uint32_t n, uint32_t he_delay, uint32_t hp_delay) {
    static DualMailboxMem mem;
    std::memset(&mem, 0, sizeof mem);
    DualMailbox hp(&mem), he(&mem);
    hp.reset();
    std::atomic<uint32_t> he_done{0};
    std::thread t_he([&] {
        for (uint32_t i = 1; i <= n; ++i) {
            Slot* s = he.take(2000000000u);
            if (!s) { CHECK(false); return; }
            CHECK(s->request.frame == i);   // ni perte ni inversion
            const uint32_t nb = s->request.n_boxes;
            uint32_t before[kMaxBoxes];
            for (uint32_t k = 0; k < nb; ++k) {
                before[k] = patch_sum(s->patches[k], kPatchBytes);
                CHECK(before[k] == s->request.patch_hash[k]);
            }
            for (volatile uint32_t d = 0; d < he_delay; ++d) {}   // le HE est lent
            for (uint32_t k = 0; k < nb; ++k) CHECK(patch_sum(s->patches[k], kPatchBytes) == before[k]);   // pas réécrit
            CHECK(s->request.frame == i && s->request.n_boxes == nb);
            Response& a = s->response;
            std::memset(&a, 0, sizeof a);
            a.frame = i;
            a.n_boxes = nb;
            a.classified = nb;
            for (uint32_t k = 0; k < nb; ++k) a.class_id[k] = static_cast<int32_t>(before[k] & 0xFFFF);
            he.complete(s);
            he_done = i;
            if (g_fail) return;
        }
    });
    uint32_t sent = 0, got = 0, stalls = 0, max_flight = 0;
    while (got < n && !g_fail) {
        // Publier tant qu'un emplacement est libre
        while (sent < n) {
            Slot* s = hp.try_acquire();
            if (!s) { ++stalls; break; }
            fill(s, sent + 1, (sent + 1) % (kMaxBoxes + 1));
            hp.publish(s, s->request.n_boxes);
            ++sent;
            if (hp.in_flight() > max_flight) max_flight = hp.in_flight();
            for (volatile uint32_t d = 0; d < hp_delay; ++d) {}
        }
        const Slot* r = hp.wait_response(2000000000u);
        if (!r) { CHECK(false); break; }
        ++got;
        CHECK(r->response.frame == got);
        const uint32_t nb = got % (kMaxBoxes + 1);
        CHECK(r->response.n_boxes == nb);
        CHECK(r->response.classified == nb);
        hp.ack();
    }
    t_he.join();
    CHECK(he_done == n && got == n);
    CHECK(max_flight <= kSlots);
    std::printf("n=%u he_delay=%u : %s (HP bloqué %u fois, %u en vol au plus)\n", n, he_delay, g_fail ? "ÉCHEC" : "ok",
                stalls, max_flight);
}

int main() {
    run(20000, 2000, 0);      // HE bien plus lent que le HP : le HP se bloque sur les deux emplacements pleins
    run(20000, 200, 500);     // HP plus lent : jamais plus d'une demande en vol en général
    run(20000, 0, 0);         // à pleine vitesse

    // Délais bornés et refus
    static DualMailboxMem mem;
    std::memset(&mem, 0, sizeof mem);
    DualMailbox hp(&mem), he(&mem);
    CHECK(he.take(1000) == nullptr);                 // rien à prendre
    CHECK(hp.wait_response(1000) == nullptr);        // rien à lire
    Slot* a = hp.try_acquire();
    CHECK(a); fill(a, 1, 1); hp.publish(a, 1);
    Slot* b = hp.try_acquire();
    CHECK(b && b != a); fill(b, 2, 1); hp.publish(b, 1);
    CHECK(hp.try_acquire() == nullptr);              // deux en vol : plein
    Slot* t = he.take(1000);
    CHECK(t == a && t->request.frame == 1);
    CHECK(hp.wait_response(1000) == nullptr);        // pas encore de réponse
    t->response.frame = 1; he.complete(t);
    CHECK(hp.try_acquire() == nullptr);              // réponse non acquittée : l'emplacement reste au HE/lecteur
    const Slot* r = hp.wait_response(1000);
    CHECK(r == a && r->response.frame == 1);
    hp.ack();
    CHECK(hp.try_acquire() == a);                    // libéré, et c'est bien l'ancien emplacement
    std::printf("%s\n", g_fail ? "ÉCHEC" : "boîte aux lettres : ok");
    return g_fail ? 1 : 0;
}
