// Build hôte du module de recadrage : lit une image et une liste de boîtes, écrit les imagettes.
// Lancé par tests/check_crop_cpp.py, qui compare le résultat à mountain.crop.
//
//   host_crop <entrée> <sortie>
//
// Entrée, en binaire petit-boutiste :
//   int32 width, height, dst_size, nb_boîtes ; float32 margin ; uint8 image[height * width * 3] (RGB888)
//   puis, par boîte : float32 x1, y1, x2, y2
// Sortie, par boîte : int32 ok (0 ou 1), left, top, right, bottom ; puis, si ok, uint8 imagette[dst_size² × 3].

#include <cstdint>
#include <cstdio>
#include <vector>

#include "crop.hpp"

namespace {

template <typename T>
bool read(std::FILE* f, T* value, size_t count = 1) { return std::fread(value, sizeof(T), count, f) == count; }

template <typename T>
bool write(std::FILE* f, const T* value, size_t count = 1) { return std::fwrite(value, sizeof(T), count, f) == count; }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage : %s <entrée> <sortie>\n", argv[0]);
        return 2;
    }
    std::FILE* in = std::fopen(argv[1], "rb");
    std::FILE* out = std::fopen(argv[2], "wb");
    int32_t header[4];
    float margin;
    if (!in || !out || !read(in, header, 4) || !read(in, &margin)) {
        std::fprintf(stderr, "fichiers illisibles\n");
        return 2;
    }
    const int width = header[0], height = header[1], dst_size = header[2], boxes = header[3];
    if (width <= 0 || height <= 0 || dst_size <= 0 || boxes < 0) {
        std::fprintf(stderr, "en-tête invalide\n");
        return 2;
    }
    std::vector<uint8_t> image(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
    std::vector<uint8_t> patch(static_cast<size_t>(dst_size) * static_cast<size_t>(dst_size) * 3);
    if (!read(in, image.data(), image.size())) {
        std::fprintf(stderr, "image tronquée\n");
        return 2;
    }
    for (int b = 0; b < boxes; ++b) {
        float box[4];
        if (!read(in, box, 4)) {
            std::fprintf(stderr, "boîte %d tronquée\n", b);
            return 2;
        }
        crop::Rect rect{0, 0, 0, 0};
        const bool ok = crop::crop_rgb888(image.data(), width, height, box[0], box[1], box[2], box[3], margin,
                                          patch.data(), dst_size, &rect);
        const int32_t record[5] = {ok ? 1 : 0, rect.left, rect.top, rect.right, rect.bottom};
        if (!write(out, record, 5) || (ok && !write(out, patch.data(), patch.size()))) {
            std::fprintf(stderr, "écriture impossible\n");
            return 2;
        }
    }
    std::fclose(in);
    return std::fclose(out) == 0 ? 0 : 2;
}
