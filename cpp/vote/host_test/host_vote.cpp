// Build hôte du module de vote (cf. REQ-014, REQ-015) : lit une séquence d'images (les détections de chacune),
// écrit les votes et l'état des pistes après chaque image.
// Lancé par tests/check_vote_cpp.py, qui compare le résultat à mountain.vote.
//
//   host_vote <entrée> <sortie>
//
// Entrée, en binaire petit-boutiste :
//   int32 classes, nb_images, max_age, keep ; float32 iou_min
//   puis, par image : int32 nb_détections ; float32 boîtes[nb_détections × 4] (x1, y1, x2, y2) ;
//                     int8 codes[nb_détections × classes]
// Sortie :
//   int32 kMaxTracks, kMaxClasses
//   puis, par image : par détection, int32 track, species, margin, weight ;
//                     par piste (kMaxTracks), int32 active ; float32 box[4] ; int32 sum[kMaxClasses], weight, age, hits

#include <cstdint>
#include <cstdio>
#include <vector>

#include "vote.hpp"

namespace {

template <typename T>
bool read(std::FILE* f, T* value, size_t count = 1) { return std::fread(value, sizeof(T), count, f) == count; }

template <typename T>
bool write(std::FILE* f, const T* value, size_t count = 1) { return std::fwrite(value, sizeof(T), count, f) == count; }

bool write_track(std::FILE* f, const vote::Track& track) {
    const int32_t active = track.active ? 1 : 0;
    const int32_t tail[3] = {track.weight, track.age, track.hits};
    return write(f, &active) && write(f, track.box, 4) && write(f, track.sum, vote::kMaxClasses) && write(f, tail, 3);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage : %s <entrée> <sortie>\n", argv[0]);
        return 2;
    }
    std::FILE* in = std::fopen(argv[1], "rb");
    std::FILE* out = std::fopen(argv[2], "wb");
    int32_t header[4];
    vote::Config config;
    if (!in || !out || !read(in, header, 4) || !read(in, &config.iou_min)) {
        std::fprintf(stderr, "fichiers illisibles\n");
        return 2;
    }
    const int classes = header[0], frames = header[1];
    config.max_age = header[2];
    config.keep = header[3];
    if (classes < 1 || classes > vote::kMaxClasses || frames < 0) {
        std::fprintf(stderr, "en-tête invalide\n");
        return 2;
    }
    const int32_t limits[2] = {vote::kMaxTracks, vote::kMaxClasses};
    if (!write(out, limits, 2)) {
        std::fprintf(stderr, "écriture impossible\n");
        return 2;
    }

    vote::State state;
    vote::reset(&state);
    std::vector<float> boxes;
    std::vector<int8_t> codes;
    std::vector<vote::Detection> detections;
    std::vector<vote::Vote> votes;
    for (int frame = 0; frame < frames; ++frame) {
        int32_t count;
        if (!read(in, &count) || count < 0) {
            std::fprintf(stderr, "image %d tronquée\n", frame);
            return 2;
        }
        const size_t n = static_cast<size_t>(count);
        boxes.resize(4 * n);
        codes.resize(static_cast<size_t>(classes) * n);
        if (!read(in, boxes.data(), boxes.size()) || !read(in, codes.data(), codes.size())) {
            std::fprintf(stderr, "image %d tronquée\n", frame);
            return 2;
        }
        detections.resize(n);
        votes.resize(n);
        for (size_t d = 0; d < n; ++d) {
            for (size_t k = 0; k < 4; ++k) detections[d].box[k] = boxes[4 * d + k];
            detections[d].codes = codes.data() + static_cast<size_t>(classes) * d;
        }
        vote::update(&state, config, detections.data(), count, classes, votes.data());
        bool ok = true;
        for (size_t d = 0; d < n; ++d) {
            const int32_t record[4] = {votes[d].track, votes[d].species, votes[d].margin, votes[d].weight};
            ok = ok && write(out, record, 4);
        }
        for (int t = 0; t < vote::kMaxTracks; ++t) ok = ok && write_track(out, state.tracks[t]);
        if (!ok) {
            std::fprintf(stderr, "écriture impossible\n");
            return 2;
        }
    }
    std::fclose(in);
    return std::fclose(out) == 0 ? 0 : 2;
}
