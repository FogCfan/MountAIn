#include "yolov10_decode.hpp"

#include <cmath>

namespace yolov10 {
namespace {

// Insertion dans une liste triée par score décroissant, de capacité bornée. Stable : à score égal, le premier
// arrivé reste devant, et c'est le dernier arrivé qui est écarté quand la liste est pleine.
void insert_sorted(Detection* list, int& count, int capacity, const Detection& det) {
    int pos;
    if (count < capacity) {
        pos = count++;
    } else if (det.score > list[capacity - 1].score) {
        pos = capacity - 1;
    } else {
        return;
    }
    while (pos > 0 && list[pos - 1].score < det.score) {
        list[pos] = list[pos - 1];
        --pos;
    }
    list[pos] = det;
}

// Plus grand code qui ne passe PAS le seuil : une ancre est retenue si et seulement si son meilleur code le
// dépasse. Le seuillage des milliers d'ancres de fond se fait ainsi en entiers, sans une seule multiplication.
// La comparaison de référence est (code - zero_point) * scale > seuil, le produit étant fait en simple précision.
int last_code_below(double threshold, float scale, int zero_point) {
    int code = -129;
    while (code < 127 &&
           static_cast<double>(static_cast<float>(code + 1 - zero_point) * scale) <= threshold) {
        ++code;
    }
    return code;
}

// Espérance de la distribution DFL d'un côté : softmax des 16 codes, puis moyenne des indices, en cellules.
float dfl_expectation(const int8_t* codes, float scale) {
    int best = codes[0];
    for (int i = 1; i < kDflBins; ++i) {
        if (codes[i] > best) best = codes[i];
    }
    float sum = 0.0f, weighted = 0.0f;
    for (int i = 0; i < kDflBins; ++i) {
        const float p = std::exp(static_cast<float>(static_cast<int>(codes[i]) - best) * scale);
        sum += p;
        weighted += p * static_cast<float>(i);
    }
    return weighted / sum;
}

}  // namespace

float box_iou(const Detection& a, const Detection& b) {
    const float ix1 = a.x1 > b.x1 ? a.x1 : b.x1;
    const float iy1 = a.y1 > b.y1 ? a.y1 : b.y1;
    const float ix2 = a.x2 < b.x2 ? a.x2 : b.x2;
    const float iy2 = a.y2 < b.y2 ? a.y2 : b.y2;
    const float iw = ix2 - ix1, ih = iy2 - iy1;
    if (iw <= 0.0f || ih <= 0.0f) return 0.0f;
    const float inter = iw * ih;
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

int decode(const Level* levels, int num_levels, const Config& cfg,
           Detection* scratch, int scratch_capacity, Detection* out, int out_capacity) {
    if (!levels || num_levels <= 0 || cfg.num_classes <= 0 || !scratch || scratch_capacity <= 0 || !out ||
        !(cfg.conf_threshold > 0.0f && cfg.conf_threshold < 1.0f)) {
        return kBadConfig;
    }
    // sigmoïde(logit) > conf  <=>  logit > ln(conf / (1 - conf)) ; les sorties sont relevées du plancher
    const double conf = static_cast<double>(cfg.conf_threshold);
    const double threshold = std::log(conf / (1.0 - conf)) + static_cast<double>(cfg.cls_logit_floor);

    int candidates = 0;
    for (int level = 0; level < num_levels; ++level) {
        const Level& l = levels[level];
        if (!l.box || !l.cls || l.height <= 0 || l.width <= 0 || l.stride <= 0 ||
            !(l.box_scale > 0.0f) || !(l.cls_scale > 0.0f)) {
            return kBadLevel - level;
        }
        const int code_limit = last_code_below(threshold, l.cls_scale, l.cls_zero_point);
        const float stride = static_cast<float>(l.stride);
        const int8_t* cls = l.cls;
        for (int y = 0; y < l.height; ++y) {
            for (int x = 0; x < l.width; ++x, cls += cfg.num_classes) {
                // Meilleure classe de l'ancre ; à code égal, la première, comme argmax
                int best_class = 0;
                int best_code = cls[0];
                for (int k = 1; k < cfg.num_classes; ++k) {
                    if (cls[k] > best_code) {
                        best_code = cls[k];
                        best_class = k;
                    }
                }
                if (best_code <= code_limit) continue;

                const float logit = static_cast<float>(best_code - l.cls_zero_point) * l.cls_scale;
                const int8_t* box = l.box + (static_cast<long>(y) * l.width + x) * kBoxChannels;
                const float left = dfl_expectation(box, l.box_scale);
                const float top = dfl_expectation(box + kDflBins, l.box_scale);
                const float right = dfl_expectation(box + 2 * kDflBins, l.box_scale);
                const float bottom = dfl_expectation(box + 3 * kDflBins, l.box_scale);
                const float cx = static_cast<float>(x) + 0.5f, cy = static_cast<float>(y) + 0.5f;
                Detection det;
                det.x1 = (cx - left) * stride;
                det.y1 = (cy - top) * stride;
                det.x2 = (cx + right) * stride;
                det.y2 = (cy + bottom) * stride;
                det.score = 1.0f / (1.0f + std::exp(cfg.cls_logit_floor - logit));
                det.class_id = best_class;
                insert_sorted(scratch, candidates, scratch_capacity, det);
            }
        }
    }

    // Fusion gloutonne, par classe, sur les candidats triés : une boîte est écartée si elle recouvre trop une
    // boîte mieux notée déjà gardée.
    const int capacity = cfg.max_det < out_capacity ? cfg.max_det : out_capacity;
    int kept = 0;
    for (int i = 0; i < candidates && kept < capacity; ++i) {
        bool merged = false;
        if (cfg.nms_iou >= 0.0f) {
            for (int j = 0; j < kept; ++j) {
                if (out[j].class_id == scratch[i].class_id && box_iou(out[j], scratch[i]) > cfg.nms_iou) {
                    merged = true;
                    break;
                }
            }
        }
        if (!merged) out[kept++] = scratch[i];
    }
    return kept;
}

}  // namespace yolov10
