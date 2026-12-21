// Côté HP de la chaîne bi-cœur (tâches T6, T8) : recadre les imagettes « animal », les publie dans l'un des deux
// emplacements de la boîte aux lettres et lit plus tard les espèces du HE. g_chain prend le format de ChainResult.
// Pendant que le HE classe l'image N, le HP détecte l'image N+1 : le HP ne bloque que si les deux emplacements sont
// pleins. Les résultats d'image sont rendus à g_chain dans l'ordre, y compris pour les images vides.
#include <cstring>

#include "board.hpp"
#include "dual_chain.hpp"
#include "he_watch.hpp"
#include "dual_shared.hpp"

extern "C" {
DualChain g_chain;   // la dernière image terminée, comme dans pipeline_runner
volatile uint32_t g_dual_drain = 0;
// R2 : surveillance du HE (lisibles par la J-Link avec le .axf)
volatile uint32_t g_dual_he_suspect = 0, g_dual_timeouts = 0, g_dual_orphans = 0, g_dual_abandoned = 0;
}

#ifdef DUAL_FAST_CROP
#include "crop_fast.hpp"
#define CROP_FN cropfast::crop_rgb888
#else
#define CROP_FN crop::crop_rgb888
#endif

namespace {
dual::HeWatch g_watch;   // échéance de 300 ms (REQ-035), voir he_watch.hpp
constexpr int kQueue = 8;                 // images en attente de rendu : au plus 2 avec emplacement + des vides

struct Pending {
    DualChain chain;
    bool has_slot;
    uint32_t n_patches;
    uint32_t det_index[dual::kMaxBoxes];
    uint32_t frame;
    uint64_t t_start;     // cycles, fin de la capture
    uint64_t t_posted;
#ifdef DUAL_CROP_SOUS_NPU
    bool crop_pending;    // recadrage et publication différés, la file ne rend pas cette image avant
#endif
};
#ifdef DUAL_CROP_SOUS_NPU
struct PendingCrop {
    Pending* p;
    const uint8_t* rgb;
    int side;
    int animal_class;
    uint32_t frame;
};
PendingCrop g_pc{};
#endif
#ifdef DUAL_CROP_SOUS_NPU
bool post_crop(Pending& p, const uint8_t* rgb, int side, int animal_class, uint32_t frame);
#endif
Pending g_queue[kQueue];
int g_head = 0, g_count = 0;

uint32_t us_since(uint64_t c0, uint64_t c1) { return static_cast<uint32_t>((c1 - c0) * 1000000u / board::core_clock_hz()); }

#ifdef DUAL_PATCH_HASH   // hachage d'intégrité des imagettes, seulement en essai ou en rejeu
uint32_t fnv1a(const uint8_t* bytes, size_t count) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < count; ++i) hash = (hash ^ bytes[i]) * 16777619u;
    return hash;
}
#endif

void finish_front() {
    g_chain = g_queue[g_head].chain;
    g_head = (g_head + 1) % kQueue;
    --g_count;
}

void publish_watch() {
    g_dual_he_suspect = g_watch.suspect ? 1u : 0u;
    g_dual_timeouts = g_watch.timeouts;
    g_dual_orphans = g_watch.orphans;
    g_dual_abandoned = g_watch.abandoned;
}

// Purge des réponses des demandes abandonnées (le HE les sert tard, ou après son reset) : acquittées sans usage.
void purge_orphans(dual::DualMailbox& box) {
    while (g_watch.response_is_orphan() && box.poll_response()) {
        box.ack();
        g_watch.orphan_purged();
    }
    publish_watch();
}

// Prochaine réponse utile : les réponses orphelines (FIFO : les plus anciennes) sont acquittées au passage.
const dual::Slot* next_response(dual::DualMailbox& box) {
    for (;;) {
        const dual::Slot* s = box.poll_response();
        if (!s || !g_watch.response_is_orphan()) return s;
        box.ack();
        g_watch.orphan_purged();
    }
}

// Échéance dépassée : les demandes en vol sont abandonnées, leurs images rendues sans espèce, le HE devient suspect.
void abandon_pending() {
    uint32_t in_flight = 0;
    while (g_count > 0) {
        in_flight += g_queue[g_head].has_slot ? 1u : 0u;
        finish_front();   // species restent à -1 : image sans espèce
    }
    g_watch.abandon(in_flight);
    publish_watch();
}

// Rend les images terminées, dans l'ordre : vides d'abord, puis avec réponse si elle est prête.
// `wait_for_one` : attendre au plus l'échéance (jamais en mode suspect) ; sans réponse à temps, voir abandon_pending().
void pump(bool wait_for_one) {
    dual::DualMailbox box(&g_dual.box);
    purge_orphans(box);
    while (g_count > 0) {
        Pending& p = g_queue[g_head];
#ifdef DUAL_CROP_SOUS_NPU
        if (p.crop_pending) break;   // imagettes pas encore publiées, ni vide ni en vol
#endif
        if (!p.has_slot) {
            finish_front();
            continue;
        }
        const dual::Slot* s = next_response(box);
        while (!s && wait_for_one && g_watch.may_wait() && !g_watch.expired(board::cycles(), p.t_posted))
            s = next_response(box);
        if (!s) {
            if (g_watch.expired(board::cycles(), p.t_posted)) abandon_pending();   // aussi sans attente : retard avéré
            else if (wait_for_one && !g_watch.may_wait()) abandon_pending();
            return;
        }
        wait_for_one = false;
        g_watch.answered();
        const dual::Response& r = s->response;
        DualChain& c = p.chain;
        if (r.frame == p.frame && r.status == 0) {
            for (uint32_t k = 0; k < r.n_boxes && k < p.n_patches; ++k) {
                const uint32_t i = p.det_index[k];
                c.species[i] = {r.class_id[k], r.score[k]};
                std::memcpy(c.logits[i], r.logits[k], dual::kLogits);
            }
            c.classified = static_cast<int32_t>(r.classified);
            c.classify_us = r.classify_us;
        }
        box.ack();
        const uint64_t now = board::cycles();
        g_dual.rtt_us = us_since(p.t_posted, now);
        g_dual.e2e_us = us_since(p.t_start, now);
        if (g_dual.e2e_us > g_dual.e2e_us_max) g_dual.e2e_us_max = g_dual.e2e_us;
        g_dual.hp_collected = g_dual.hp_collected + 1;
        finish_front();
    }
    publish_watch();
}
}  // namespace

void dual_poll() { pump(false); }

void dual_drain() {
    while (g_count > 0) pump(true);   // borné : pump abandonne les demandes au-delà de 300 ms
}

bool dual_publish(const uint8_t* rgb, int side, const yolov10::Detection* dets, int count, int animal_class,
                  uint32_t frame, uint32_t preprocess_us, uint32_t detect_us, uint32_t decode_us) {
    if (g_watch.deadline == 0) g_watch.init(board::core_clock_hz());
#ifdef DUAL_CROP_SOUS_NPU
    dual_crop_pending();   // filet : le crochet NPU n'a pas tourné, publier d'abord l'image précédente (tampon encore valide)
#endif
    pump(false);
    while (g_count >= kQueue) pump(true);   // retard du HE : au plus 300 ms, puis les demandes sont abandonnées
    Pending& p = g_queue[(g_head + g_count) % kQueue];
    std::memset(&p, 0, sizeof p);
    DualChain& c = p.chain;
    p.frame = frame;
    p.t_posted = p.t_start = board::cycles() - static_cast<uint64_t>(preprocess_us + detect_us + decode_us) *
                                                    board::core_clock_hz() / 1000000u;
    c.detections = count;
    c.preprocess_us = preprocess_us;
    c.detect_us = detect_us;
    c.decode_us = decode_us;
    for (int i = 0; i < DETECTION_MAX_DET; ++i) {
        c.species[i] = {-1, 0.0f};
        if (i < count) c.dets[i] = dets[i];
    }
    int animals = 0;
    for (int i = 0; i < count && i < DETECTION_MAX_DET; ++i) animals += dets[i].class_id == animal_class;
    ++g_count;
    if (animals == 0) return true;   // image vide : cas nominal fréquent, le HE n'est pas dérangé
#ifdef DUAL_CROP_SOUS_NPU
    // Recadrage différé : le recadrage et la publication partent en tête du crochet NPU suivant (dual_crop_pending), le
    // tampon RGB de cette image n'étant réécrit que par la capture de N+2, après ce recadrage. En rejeu
    // (g_dual_drain != 0, scripts/board/replay_chain.py) le recadrage reste synchrone : g_chain doit être complet
    // à l'arrêt suivant de la J-Link.
    if (!g_dual_drain) {
        p.crop_pending = true;
        g_pc = {&p, rgb, side, animal_class, frame};
        return true;
    }
    return post_crop(p, rgb, side, animal_class, frame);
}

void dual_crop_pending() {
    if (!g_pc.p) return;
    Pending& p = *g_pc.p;
    const PendingCrop pc = g_pc;
    g_pc = {};
    p.crop_pending = false;
    post_crop(p, pc.rgb, pc.side, pc.animal_class, pc.frame);
}

namespace {
bool post_crop(Pending& p, const uint8_t* rgb, int side, int animal_class, uint32_t frame) {
    DualChain& c = p.chain;
    const yolov10::Detection* dets = c.dets;
    const int count = c.detections < DETECTION_MAX_DET ? c.detections : DETECTION_MAX_DET;
#endif
    dual::port::invalidate(&g_dual, 64);   // he_ready et patch_side sont écrits par le HE : relire la SRAM, pas le cache
    const uint32_t patch = g_dual.patch_side;
    if (g_dual.he_ready == 0 || patch == 0 || patch > dual::kPatchSide) {
        g_dual.hp_dropped = g_dual.hp_dropped + 1;
        return false;
    }
    dual::DualMailbox box(&g_dual.box);
    dual::Slot* slot = box.try_acquire();
    if (!slot) {   // les deux emplacements sont pris : attendre la plus ancienne réponse
        const uint64_t w0 = board::cycles();
        g_dual.hp_stalls = g_dual.hp_stalls + 1;
        --g_count;   // `p` n'est pas encore comptée pour pump : la réponse attendue est celle d'une image plus ancienne
        // Borné : pump(true) rend la main au plus après 300 ms ; en mode suspect, plus aucune attente.
        while (!(slot = box.try_acquire())) {
            if (g_count == 0) break;   // plus rien à attendre (demandes abandonnées)
            pump(true);
        }
        ++g_count;
        if (!slot) {   // HE muet : l'image reste sans espèce, la demande n'est pas publiée
            g_dual.hp_dropped = g_dual.hp_dropped + 1;
            return false;
        }
        const uint32_t waited = us_since(w0, board::cycles());
        if (waited > g_dual.hp_stall_us_max) g_dual.hp_stall_us_max = waited;
    }
    const uint64_t c0 = board::cycles();
    dual::Request& req = slot->request;
    std::memset(&req, 0, sizeof req);
    req.frame = frame;
    req.patch_side = patch;
    for (int i = 0; i < count && i < DETECTION_MAX_DET; ++i) {
        if (dets[i].class_id != animal_class) continue;
        const uint32_t k = req.n_boxes;
        crop::Rect r{};
        if (!CROP_FN(rgb, side, side, dets[i].x1, dets[i].y1, dets[i].x2, dets[i].y2, g_dual.crop_margin,
                               slot->patches[k], static_cast<int>(patch), &r))
            continue;
        c.rects[i] = r;
#ifdef DUAL_PATCH_HASH
        c.patch_hash[i] = fnv1a(slot->patches[k], patch * patch * 3u);
#else
        c.patch_hash[i] = 0;
#endif
        req.patch_hash[k] = c.patch_hash[i];
        p.det_index[k] = static_cast<uint32_t>(i);
        ++req.n_boxes;
    }
    c.crop_us = us_since(c0, board::cycles());
    g_dual.hp_crop_us = c.crop_us;
    if (req.n_boxes == 0) return true;
    p.has_slot = true;
    p.n_patches = req.n_boxes;
    p.t_posted = board::cycles();
    box.publish(slot, req.n_boxes);
    g_dual.hp_posted = g_dual.hp_posted + 1;
    return true;
}
#ifdef DUAL_CROP_SOUS_NPU
}  // namespace
#endif

__attribute__((noinline)) void dual_run_chain(uint8_t* rgb, const void* reserved, DualChain* out) {
    asm volatile("" ::"r"(rgb), "r"(reserved), "r"(out) : "memory");
}
