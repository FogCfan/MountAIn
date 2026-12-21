#include "crop_fast.hpp"

namespace cropfast {
namespace {
constexpr int kBits = 8;
constexpr int kOne = 1 << kBits;

// Identique à crop.cpp (source_position)
inline int source_position(int index, int n, int size) {
    const int numerator = (2 * index + 1) * n - size;
    if (numerator <= 0) return 0;
    const int position = (numerator << kBits) / (2 * size);
    const int last = (n - 1) << kBits;
    return position < last ? position : last;
}

struct Col {
    uint16_t o0, o1;   // décalages en octets (3 × colonne) des deux pixels sources
    uint16_t w0, w1;   // poids (256 − fx, fx)
};
}  // namespace

void resize_rgb888(const uint8_t* src, int src_width, const crop::Rect& rect, uint8_t* dst, int dst_size) {
    const int w = rect.right - rect.left, h = rect.bottom - rect.top;
    Col cols[kMaxDst];
    for (int i = 0; i < dst_size; ++i) {
        const int px = source_position(i, w, dst_size);
        const int x0 = px >> kBits, fx = px & (kOne - 1);
        const int x1 = x0 + 1 < w ? x0 + 1 : x0;
        cols[i] = {static_cast<uint16_t>(3 * x0), static_cast<uint16_t>(3 * x1), static_cast<uint16_t>(kOne - fx),
                   static_cast<uint16_t>(fx)};
    }
    for (int j = 0; j < dst_size; ++j) {
        const int py = source_position(j, h, dst_size);
        const int y0 = py >> kBits, fy = py & (kOne - 1);
        const int y1 = y0 + 1 < h ? y0 + 1 : y0;
        const uint8_t* row0 = src + 3 * (static_cast<long>(rect.top + y0) * src_width + rect.left);
        const uint8_t* row1 = src + 3 * (static_cast<long>(rect.top + y1) * src_width + rect.left);
        const int wy0 = kOne - fy, wy1 = fy;
        for (int i = 0; i < dst_size; ++i) {
            const Col& c = cols[i];
            const uint8_t* a0 = row0 + c.o0;
            const uint8_t* a1 = row0 + c.o1;
            const uint8_t* b0 = row1 + c.o0;
            const uint8_t* b1 = row1 + c.o1;
            for (int k = 0; k < 3; ++k) {
                const int top = a0[k] * c.w0 + a1[k] * c.w1;
                const int bottom = b0[k] * c.w0 + b1[k] * c.w1;
                *dst++ = static_cast<uint8_t>((top * wy0 + bottom * wy1 + (1 << (2 * kBits - 1))) >> (2 * kBits));
            }
        }
    }
}

bool crop_rgb888(const uint8_t* src, int width, int height, float x1, float y1, float x2, float y2, float margin,
                 uint8_t* dst, int dst_size, crop::Rect* rect) {
    crop::Rect r;
    if (!crop::square_rect(x1, y1, x2, y2, width, height, margin, &r)) return false;
    cropfast::resize_rgb888(src, width, r, dst, dst_size);
    if (rect) *rect = r;
    return true;
}
}  // namespace cropfast
