#include "crop.hpp"

#include <cmath>

namespace crop {

namespace {

constexpr int kFractionBits = 8;                 // poids d'interpolation sur 8 bits
constexpr int kOne = 1 << kFractionBits;

// Position, en 1/256 de pixel du rectangle, du centre du pixel de sortie `index` : (index + 0,5) × n / size − 0,5,
// bornée à [0, n − 1]. Près des bords, le pixel du bord est répété.
int source_position(int index, int n, int size) {
    const int numerator = (2 * index + 1) * n - size;          // position × 2 × size
    if (numerator <= 0) return 0;
    const int position = (numerator << kFractionBits) / (2 * size);
    const int last = (n - 1) << kFractionBits;
    return position < last ? position : last;
}

}  // namespace

bool square_rect(float x1, float y1, float x2, float y2, int width, int height, float margin, Rect* rect) {
    if (width <= 0 || height <= 0) return false;
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) return false;
    // Mêmes opérations, dans le même ordre et en double précision, que mountain.preprocess.square_crop_box
    const double bx1 = x1, by1 = y1, bx2 = x2, by2 = y2;
    const double grow = 1.0 + 2.0 * static_cast<double>(margin);
    const double box_w = bx2 - bx1, box_h = by2 - by1;
    double side = (box_w > box_h ? box_w : box_h) * grow;
    if (side > width) side = width;
    if (side > height) side = height;
    if (!(side > 0.0)) return false;             // boîte vide ou à l'envers
    double left = (bx1 + bx2) / 2.0 - side / 2.0;
    if (!(left > 0.0)) left = 0.0;
    if (left > width - side) left = width - side;
    double top = (by1 + by2) / 2.0 - side / 2.0;
    if (!(top > 0.0)) top = 0.0;
    if (top > height - side) top = height - side;
    // Arrondi au plus proche, les demis vers le pair : celui de round() en Python
    const Rect r{static_cast<int>(std::nearbyint(left)), static_cast<int>(std::nearbyint(top)),
                 static_cast<int>(std::nearbyint(left + side)), static_cast<int>(std::nearbyint(top + side))};
    if (r.right <= r.left || r.bottom <= r.top) return false;   // moins d'un demi-pixel de côté
    *rect = r;
    return true;
}

void resize_rgb888(const uint8_t* src, int src_width, const Rect& rect, uint8_t* dst, int dst_size) {
    const int w = rect.right - rect.left, h = rect.bottom - rect.top;
    for (int j = 0; j < dst_size; ++j) {
        const int py = source_position(j, h, dst_size);
        const int y0 = py >> kFractionBits, fy = py & (kOne - 1);
        const int y1 = y0 + 1 < h ? y0 + 1 : y0;
        const uint8_t* row0 = src + 3 * (static_cast<long>(rect.top + y0) * src_width + rect.left);
        const uint8_t* row1 = src + 3 * (static_cast<long>(rect.top + y1) * src_width + rect.left);
        for (int i = 0; i < dst_size; ++i) {
            const int px = source_position(i, w, dst_size);
            const int x0 = px >> kFractionBits, fx = px & (kOne - 1);
            const int x1 = x0 + 1 < w ? x0 + 1 : x0;
            for (int c = 0; c < 3; ++c) {
                const int top = row0[3 * x0 + c] * (kOne - fx) + row0[3 * x1 + c] * fx;
                const int bottom = row1[3 * x0 + c] * (kOne - fx) + row1[3 * x1 + c] * fx;
                // somme sur 16 bits de fraction, arrondie au plus proche
                *dst++ = static_cast<uint8_t>((top * (kOne - fy) + bottom * fy + (1 << (2 * kFractionBits - 1))) >>
                                              (2 * kFractionBits));
            }
        }
    }
}

bool crop_rgb888(const uint8_t* src, int width, int height, float x1, float y1, float x2, float y2, float margin,
                 uint8_t* dst, int dst_size, Rect* rect) {
    Rect r;
    if (!square_rect(x1, y1, x2, y2, width, height, margin, &r)) return false;
    resize_rgb888(src, width, r, dst, dst_size);
    if (rect) *rect = r;
    return true;
}

}  // namespace crop
