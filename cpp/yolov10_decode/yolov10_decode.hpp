// Décodage des sorties brutes de YOLOv10 (branche one-to-one) sur le M55 : seuil sur les logits de classe, DFL et
// boîtes pour les seules ancres retenues, fusion des boîtes qui se recouvrent, nombre de détections borné
// (cf. REQ-008 à REQ-012).
//
// Portage de la référence Python src/mountain/yolov10_decode.py, à laquelle tests/check_yolov10_decode_cpp.py le
// compare. C++ pur, sans dépendance au firmware ni allocation : le même fichier sert au build hôte et à la carte.
//
// Le graphe exporté (mountain.yolov10.RawOutputs) donne, pour chaque échelle (pas de 8, 16, 32) :
//   * box : 4 côtés × 16 intervalles par ancre, la distribution DFL des distances gauche, haut, droite, bas ;
//   * cls : un logit par classe, relevé du plancher de l'export (valeur = max(logit, -plancher) + plancher).
// Les tenseurs sont ceux du runtime : codes int8, canaux en dernier (indice ((y * largeur) + x) * canaux + c),
// valeur = (code - zero_point) * scale.
#pragma once

#include <cstdint>

namespace yolov10 {

constexpr int kDflBins = 16;                  // intervalles de la distribution DFL par côté
constexpr int kBoxChannels = 4 * kDflBins;

// Une échelle de la tête de détection.
struct Level {
    const int8_t* box;       // [height, width, kBoxChannels]
    const int8_t* cls;       // [height, width, num_classes]
    int height;
    int width;
    int stride;              // pixels d'entrée par cellule
    float box_scale;
    int box_zero_point;
    float cls_scale;
    int cls_zero_point;
};

struct Detection {
    float x1, y1, x2, y2;    // pixels de l'entrée du réseau, non bornés à l'image
    float score;             // sigmoïde du logit de la meilleure classe
    int class_id;
};

struct Config {
    int num_classes;
    float conf_threshold;    // REQ-010 : score minimal
    float cls_logit_floor;   // plancher des logits de classe de l'export, 0 s'il n'y en a pas
    float nms_iou;           // REQ-011 : IoU au-delà duquel deux boîtes de même classe fusionnent ; < 0 : aucune fusion
    int max_det;             // REQ-012 : nombre maximal de détections
};

// Codes d'erreur de decode() : kBadConfig, ou kBadLevel - i pour l'échelle d'indice i (pointeur nul, dimension ou
// échelle de quantification non strictement positive : le SDK donne une échelle nulle à une sortie restée vide sur
// son image d'ajustement).
constexpr int kBadConfig = -1;
constexpr int kBadLevel = -2;

// Décode levels[0..num_levels) et écrit dans `out` au plus min(max_det, out_capacity) détections, par score
// décroissant. Renvoie leur nombre, ou un code d'erreur négatif.
// `scratch` reçoit les candidats avant fusion : seuls les scratch_capacity mieux notés sont gardés. À score égal,
// l'ordre est celui du parcours (échelles dans l'ordre donné, ligne par ligne), comme dans la référence.
int decode(const Level* levels, int num_levels, const Config& cfg,
           Detection* scratch, int scratch_capacity, Detection* out, int out_capacity);

float box_iou(const Detection& a, const Detection& b);

}  // namespace yolov10
