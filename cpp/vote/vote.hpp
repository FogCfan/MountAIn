// Vote de l'espèce sur plusieurs images, piste par piste (cf. REQ-014, REQ-015).
//
// C++ pur, sans allocation ni dépendance : le même fichier est compilé dans le firmware et dans le build hôte
// (host_test/), qui le compare à la référence Python mountain.vote (tests/check_vote_cpp.py).
//
// Le classifieur rend, pour chaque animal détecté, un code int8 par espèce. D'une image à la suivante, ces codes
// bougent : l'espèce affichée peut clignoter. Ici, les boîtes d'images successives sont appariées par IoU en
// pistes, et chaque piste cumule les codes de ses détections avec un facteur d'oubli ; l'espèce votée est celle
// du plus grand cumul.
//
// Le cumul est en entiers et l'IoU en simple précision, une opération arrondie à la fois (pas de contraction en
// multiplication-addition fusionnée, cf. vote.cpp) : la référence Python donne exactement le même état.
#pragma once

#include <cstdint>

namespace vote {

constexpr int kMaxTracks = 8;     // pistes suivies en même temps
constexpr int kMaxClasses = 16;   // espèces au plus en sortie du classifieur

struct Config {
    float iou_min = 0.3f;   // IoU minimal entre la boîte d'une piste et celle d'une détection pour les apparier
    int max_age = 3;        // une piste restée plus de max_age images sans détection est abandonnée
    int keep = 192;         // facteur d'oubli du cumul, en 1/256, à chaque image appariée (192/256 = 0,75) ;
                            // entre 0 (aucune mémoire) et 256 (aucun oubli)
};

struct Track {
    bool active;
    float box[4];               // x1, y1, x2, y2 de la dernière détection appariée, en pixels
    int32_t sum[kMaxClasses];   // cumul pondéré des codes int8, par classe
    int32_t weight;             // cumul des poids, 256 par image
    int32_t age;                // images écoulées depuis le dernier appariement
    int32_t hits;               // nombre d'appariements
};

// Une piste inactive est entièrement à zéro, à la remise à zéro comme après son abandon.
struct State {
    Track tracks[kMaxTracks];
};

struct Detection {
    float box[4];          // x1, y1, x2, y2, en pixels
    const int8_t* codes;   // sortie int8 du classifieur pour cette détection, `classes` codes
};

struct Vote {
    int track;        // indice de la piste de la détection, ou -1 si elle n'en a pas (toutes les pistes prises)
    int species;      // indice du plus grand cumul ; à égalité, le premier
    int32_t margin;   // écart moyen entre les deux premières classes, en codes int8 : (premier - deuxième) x 256
                      // / weight, tronqué ; 0 s'il n'y a qu'une classe
    int32_t weight;   // poids de la piste (256 pour une détection sans piste)
};

// Aucune piste active.
void reset(State* state);

// IoU de deux boîtes (x1, y1, x2, y2), en simple précision ; 0 si l'intersection ou l'union est vide (boîte
// vide ou à l'envers).
float iou(const float* a, const float* b);

// Une image : `count` détections (0 pour une image sans animal : les pistes vieillissent), de `classes` codes
// chacune, `classes` entre 1 et kMaxClasses et le même d'une image à l'autre ; `votes` reçoit `count` votes.
//
//   1. Les détections sont traitées dans l'ordre reçu (celui du détecteur : score décroissant). Chacune prend,
//      parmi les pistes actives pas encore prises dans cette image, celle de plus grand IoU avec sa boîte, si cet
//      IoU atteint iou_min (à égalité : la piste de plus petit indice). Le cumul de la piste est alors
//      sum = sum x keep / 256 + codes et weight = weight x keep / 256 + 256, divisions tronquées vers zéro ; sa
//      boîte devient celle de la détection.
//   2. Sinon, la détection ouvre une piste dans le premier emplacement inactif ; à défaut, à la place de la
//      piste pas encore prise dans cette image de plus grand age (à égalité : plus petit hits, puis plus petit
//      indice). Une piste ouverte dans cette image est prise : une autre détection de la même image ne peut ni
//      s'y apparier ni la remplacer. Si toutes les pistes sont prises, la détection n'a pas de piste et son vote
//      est celui de ses seuls codes.
//   3. Les pistes actives restées sans détection vieillissent d'une image, et sont abandonnées au-delà de max_age.
//
// Avec keep < 256, les cumuls sont bornés (|sum| <= 2^15, weight <= 2^16). Avec keep = 256, ils croissent sans
// oubli et tiennent sur 32 bits pendant 8 millions d'appariements d'une même piste.
void update(State* state, const Config& config, const Detection* detections, int count, int classes, Vote* votes);

}  // namespace vote
