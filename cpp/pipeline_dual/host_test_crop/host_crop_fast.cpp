// Test hôte de crop_fast.cpp : compare cropfast::crop_rgb888 à crop::crop_rgb888 (voie C), octet pour octet, sur
// des images 512 × 512 (aléatoire, dégradé, rayures saturées) et de nombreuses boîtes : bords, hors image, minuscules,
// plein cadre, 5 animaux, plusieurs côtés d'imagette.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../crop_fast.hpp"

int main() {
    const int side = 512;
    std::vector<uint8_t> img(side * side * 3);
    struct Box { float x1, y1, x2, y2; };
    std::vector<Box> boxes = {{0, 0, 512, 512}, {0, 0, 1, 1}, {10, 10, 34, 34}, {500, 500, 511, 511}, {-20, -20, 40, 40},
        {480, 300, 600, 420}, {100, 100, 101.2f, 130}, {200, 50, 450, 70}, {255.5f, 255.5f, 256.5f, 256.5f}, {0, 200, 30, 230},
        {300, 480, 330, 530}, {5, 5, 500, 60}, {128, 128, 384, 384}, {50, 60, 120, 200}, {400, 10, 470, 90}};
    srand(1234);
    for (int n = 0; n < 200; ++n) {   // boîtes aléatoires
        float a = rand() % 600 - 44, b = rand() % 600 - 44, c = 1 + rand() % 300, d = 1 + rand() % 300;
        boxes.push_back({a, b, a + c, b + d});
    }
    long total = 0, diff = 0, bad = 0;
    for (int mode = 0; mode < 3; ++mode) {
        for (int i = 0; i < side * side * 3; ++i)
            img[i] = mode == 0 ? rand() & 255 : mode == 1 ? (i / 3 + i % 3 * 80) & 255 : ((i / 3 / 7) & 1 ? 255 : 0);
        for (int dst_size : {96, 128, 64}) {
            for (float margin : {0.0f, 0.1f, 0.25f}) {
                for (const Box& bx : boxes) {
                    std::vector<uint8_t> a(dst_size * dst_size * 3, 7), b(dst_size * dst_size * 3, 9);
                    crop::Rect ra{}, rb{};
                    bool oa = crop::crop_rgb888(img.data(), side, side, bx.x1, bx.y1, bx.x2, bx.y2, margin, a.data(), dst_size, &ra);
                    bool ob = cropfast::crop_rgb888(img.data(), side, side, bx.x1, bx.y1, bx.x2, bx.y2, margin, b.data(), dst_size, &rb);
                    ++total;
                    if (oa != ob || (oa && memcmp(&ra, &rb, sizeof ra))) { ++bad; continue; }
                    if (oa) for (size_t k = 0; k < a.size(); ++k) diff += a[k] != b[k];
                    else if (a != std::vector<uint8_t>(a.size(), 7) || b != std::vector<uint8_t>(b.size(), 9)) ++bad;
                }
            }
        }
    }
    printf("%ld recadrages, %ld octets différents, %ld désaccords de rectangle\n", total, diff, bad);
    return diff || bad ? 1 : 0;
}
