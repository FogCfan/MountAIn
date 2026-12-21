// Pilote hôte de yolov10::decode : lit un cas dans un fichier binaire écrit par
// tests/check_yolov10_decode_cpp.py et écrit les détections, une par ligne.
//
// Format du fichier (petit-boutiste) :
//   int32 num_levels, num_classes, max_det, scratch_capacity ; float conf, cls_logit_floor, nms_iou
//   par échelle : int32 height, width, stride, box_zero_point, cls_zero_point ; float box_scale, cls_scale ;
//                 int8 box[height * width * 64] ; int8 cls[height * width * num_classes]
// Code de sortie : 0, 2 si le fichier est illisible, 1 si decode() renvoie une erreur (écrite sur stderr).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "yolov10_decode.hpp"

namespace {

template <typename T>
T read(FILE* f) {
    T v;
    if (std::fread(&v, sizeof v, 1, f) != 1) {
        std::fprintf(stderr, "fichier tronqué\n");
        std::exit(2);
    }
    return v;
}

std::vector<int8_t> read_codes(FILE* f, size_t count) {
    std::vector<int8_t> codes(count);
    if (std::fread(codes.data(), 1, count, f) != count) {
        std::fprintf(stderr, "tenseur tronqué\n");
        std::exit(2);
    }
    return codes;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage : %s cas.bin\n", argv[0]);
        return 2;
    }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) {
        std::perror(argv[1]);
        return 2;
    }
    const int num_levels = read<int32_t>(f);
    yolov10::Config cfg{};
    cfg.num_classes = read<int32_t>(f);
    cfg.max_det = read<int32_t>(f);
    const int scratch_capacity = read<int32_t>(f);
    cfg.conf_threshold = read<float>(f);
    cfg.cls_logit_floor = read<float>(f);
    cfg.nms_iou = read<float>(f);
    if (num_levels < 0 || num_levels > 16 || cfg.num_classes < 0 || cfg.max_det < 0 || scratch_capacity < 0) {
        std::fprintf(stderr, "en-tête invalide\n");
        return 2;
    }

    std::vector<std::vector<int8_t>> boxes(static_cast<size_t>(num_levels)), classes(static_cast<size_t>(num_levels));
    std::vector<yolov10::Level> levels(static_cast<size_t>(num_levels));
    for (size_t i = 0; i < levels.size(); ++i) {
        yolov10::Level& l = levels[i];
        l.height = read<int32_t>(f);
        l.width = read<int32_t>(f);
        l.stride = read<int32_t>(f);
        l.box_zero_point = read<int32_t>(f);
        l.cls_zero_point = read<int32_t>(f);
        l.box_scale = read<float>(f);
        l.cls_scale = read<float>(f);
        const size_t cells = static_cast<size_t>(l.height > 0 ? l.height : 0) * static_cast<size_t>(l.width > 0 ? l.width : 0);
        boxes[i] = read_codes(f, cells * yolov10::kBoxChannels);
        classes[i] = read_codes(f, cells * static_cast<size_t>(cfg.num_classes));
        l.box = boxes[i].data();
        l.cls = classes[i].data();
    }
    std::fclose(f);

    std::vector<yolov10::Detection> scratch(static_cast<size_t>(scratch_capacity) + 1), out(static_cast<size_t>(cfg.max_det) + 1);
    const int n = yolov10::decode(levels.data(), num_levels, cfg, scratch.data(), scratch_capacity, out.data(), cfg.max_det);
    if (n < 0) {
        std::fprintf(stderr, "decode : erreur %d\n", n);
        return 1;
    }
    for (int i = 0; i < n; ++i) {
        const yolov10::Detection& d = out[static_cast<size_t>(i)];
        std::printf("%.6f %.6f %.6f %.6f %.8f %d\n", static_cast<double>(d.x1), static_cast<double>(d.y1),
                    static_cast<double>(d.x2), static_cast<double>(d.y2), static_cast<double>(d.score), d.class_id);
    }
    return 0;
}
