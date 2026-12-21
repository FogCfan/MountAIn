#include "vote.hpp"

// L'IoU doit sortir au bit près comme dans la référence Python, qui arrondit en simple précision après chaque
// opération. Or GCC (-ffp-contract=fast par défaut) et Clang fusionnent a x b + c en une multiplication-addition
// arrondie une seule fois dès que la cible en a l'instruction (Cortex-M55, arm64) : on l'interdit ici.
// Clang ignore toutefois ce pragma si on lui passe -ffp-contract=fast ou -ffast-math : ne pas compiler ce fichier
// avec ces options.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace vote {

namespace {

constexpr int32_t kFrameWeight = 256;   // poids d'une image dans le cumul ; `keep` est exprimé sur la même base

// value x keep / 256, tronqué vers zéro (division entière du C++ ; la référence Python fait de même).
int32_t decay(int32_t value, int keep) {
    return static_cast<int32_t>(static_cast<int64_t>(value) * keep / kFrameWeight);
}

// Emplacement d'une nouvelle piste : le premier inactif ; à défaut, la piste pas encore prise dans cette image de
// plus grand age (à égalité : plus petit hits, puis plus petit indice) ; -1 si toutes sont prises.
int free_slot(const State& state, const bool* taken) {
    for (int t = 0; t < kMaxTracks; ++t) {
        if (!state.tracks[t].active) return t;
    }
    int slot = -1;
    for (int t = 0; t < kMaxTracks; ++t) {
        if (taken[t]) continue;
        const Track& track = state.tracks[t];
        if (slot < 0 || track.age > state.tracks[slot].age ||
            (track.age == state.tracks[slot].age && track.hits < state.tracks[slot].hits)) {
            slot = t;
        }
    }
    return slot;
}

// Vote d'un cumul : la classe du plus grand (à égalité, la première) et son écart moyen à la deuxième.
Vote tally(int track, const int32_t* sum, int32_t weight, int classes) {
    int species = 0;
    for (int c = 1; c < classes; ++c) {
        if (sum[c] > sum[species]) species = c;
    }
    int32_t margin = 0;
    if (classes > 1) {
        int32_t second = sum[species == 0 ? 1 : 0];
        for (int c = 0; c < classes; ++c) {
            if (c != species && sum[c] > second) second = sum[c];
        }
        margin = static_cast<int32_t>((static_cast<int64_t>(sum[species]) - second) * kFrameWeight / weight);
    }
    return Vote{track, species, margin, weight};
}

}  // namespace

void reset(State* state) {
    for (int t = 0; t < kMaxTracks; ++t) state->tracks[t] = Track{};
}

float iou(const float* a, const float* b) {
    // Une opération par ligne, dans l'ordre de mountain.vote.iou
    const float ix1 = a[0] > b[0] ? a[0] : b[0];
    const float iy1 = a[1] > b[1] ? a[1] : b[1];
    const float ix2 = a[2] < b[2] ? a[2] : b[2];
    const float iy2 = a[3] < b[3] ? a[3] : b[3];
    const float iw = ix2 - ix1;
    const float ih = iy2 - iy1;
    if (!(iw > 0.0f) || !(ih > 0.0f)) return 0.0f;   // boîtes disjointes, ou l'une vide ou à l'envers
    const float inter = iw * ih;
    const float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    const float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    const float both = area_a + area_b;
    const float uni = both - inter;
    if (!(uni > 0.0f)) return 0.0f;
    return inter / uni;
}

void update(State* state, const Config& config, const Detection* detections, int count, int classes, Vote* votes) {
    bool taken[kMaxTracks] = {};   // pistes appariées ou ouvertes dans cette image
    for (int d = 0; d < count; ++d) {
        const Detection& detection = detections[d];
        int slot = -1;
        float best = 0.0f;
        for (int t = 0; t < kMaxTracks; ++t) {
            const Track& track = state->tracks[t];
            if (!track.active || taken[t]) continue;
            const float overlap = iou(track.box, detection.box);
            if (overlap >= config.iou_min && (slot < 0 || overlap > best)) {
                slot = t;
                best = overlap;
            }
        }
        if (slot >= 0) {
            Track& track = state->tracks[slot];
            for (int c = 0; c < classes; ++c) track.sum[c] = decay(track.sum[c], config.keep) + detection.codes[c];
            track.weight = decay(track.weight, config.keep) + kFrameWeight;
            track.age = 0;
            track.hits += 1;
        } else {
            slot = free_slot(*state, taken);
            if (slot >= 0) {
                Track& track = state->tracks[slot];
                track = Track{};
                track.active = true;
                for (int c = 0; c < classes; ++c) track.sum[c] = detection.codes[c];
                track.weight = kFrameWeight;
                track.hits = 1;
            }
        }
        if (slot >= 0) {
            Track& track = state->tracks[slot];
            for (int k = 0; k < 4; ++k) track.box[k] = detection.box[k];
            taken[slot] = true;
            votes[d] = tally(slot, track.sum, track.weight, classes);
        } else {
            int32_t codes[kMaxClasses];
            for (int c = 0; c < classes; ++c) codes[c] = detection.codes[c];
            votes[d] = tally(-1, codes, kFrameWeight, classes);
        }
    }
    for (int t = 0; t < kMaxTracks; ++t) {
        Track& track = state->tracks[t];
        if (!track.active || taken[t]) continue;
        track.age += 1;
        if (track.age > config.max_age) track = Track{};
    }
}

}  // namespace vote
