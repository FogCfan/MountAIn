// Recadrage rapide de l'imagette (REQ-013) : même résultat, octet pour octet, que crop::resize_rgb888.
// Les positions source (x0, x1, poids) sont calculées une fois par colonne et par ligne de sortie, au lieu d'une
// division par pixel et par canal ; la boucle intérieure fonctionne sur 3 octets contigus. C++ pur : compilé aussi
// sur l'hôte (host_test_crop/).
#pragma once
#include <cstdint>
#include "crop.hpp"

namespace cropfast {
constexpr int kMaxDst = 160;   // côté maximal de l'imagette de sortie
// Mêmes paramètres et même sortie que crop::resize_rgb888 (dst_size <= kMaxDst)
void resize_rgb888(const uint8_t* src, int src_width, const crop::Rect& rect, uint8_t* dst, int dst_size);
bool crop_rgb888(const uint8_t* src, int width, int height, float x1, float y1, float x2, float y2, float margin,
                 uint8_t* dst, int dst_size, crop::Rect* rect = nullptr);
}  // namespace cropfast
