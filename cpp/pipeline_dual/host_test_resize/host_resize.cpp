// Test hôte de camera_resize.cpp : compare le redimensionnement séparable à celui du SDK (frame_crop en place, puis
// resize_image_RGB565, branche C du SDK recopiée telle quelle), octet pour octet, sur des trames 1280 × 720.
//   host_resize                       -> trames synthétiques (aléatoire, dégradés, rayures saturées), 512, 416 et 320
//   host_resize trame.bin rgb.bin W H -> la trame brute lue sur la carte (RGB565, 1280 × 720) contre le tampon RGB888
//                                         lu sur la carte (W × H) : vérifie la version Helium sur une vraie trame
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../camera_resize.h"

static const int FRAC_BITS = 14;

// --- ancien code du SDK (image_processing.c), sans modification de l'arithmétique ---
static void frame_crop_sdk(uint8_t* fb, uint32_t ip_row, uint32_t row_start, uint32_t col_start, uint32_t op_row, uint32_t op_col) {
    uint8_t* ip = fb + col_start * ip_row * 2;
    uint8_t* op = fb;
    for (uint32_t c = 0; c < op_col; ++c) {
        memmove(op, ip + row_start * 2, op_row * 2);
        ip += ip_row * 2;
        op += op_row * 2;
    }
}
static void resize_sdk(const uint8_t* srcImage, int srcWidth, int srcHeight, uint8_t* dstImage, int dstWidth, int dstHeight) {
    const int FRAC_VAL = 1 << FRAC_BITS, FRAC_MASK = FRAC_VAL - 1;
    uint32_t src_y_accum = FRAC_VAL / 2;
    const uint32_t src_x_frac = (srcWidth * FRAC_VAL) / dstWidth;
    const uint32_t src_y_frac = (srcHeight * FRAC_VAL) / dstHeight;
    srcWidth *= 2;
    for (int y = 0; y < dstHeight; y++) {
        int ty = src_y_accum >> FRAC_BITS;
        uint32_t y_frac = src_y_accum & FRAC_MASK;
        src_y_accum += src_y_frac;
        uint32_t ny_frac = FRAC_VAL - y_frac;
        const uint8_t* s = &srcImage[ty * srcWidth];
        uint8_t* d = &dstImage[y * dstWidth * 3];
        uint32_t src_x_accum = FRAC_VAL / 2;
        for (int x = 0; x < dstWidth; x++) {
            const uint32_t tx = (src_x_accum >> FRAC_BITS) * 2;
            uint32_t x_frac = src_x_accum & FRAC_MASK;
            uint32_t nx_frac = FRAC_VAL - x_frac;
            src_x_accum += src_x_frac;
            uint16_t q[4];
            memcpy(&q[0], &s[tx], 2); memcpy(&q[1], &s[tx + 2], 2);
            memcpy(&q[2], &s[tx + srcWidth], 2); memcpy(&q[3], &s[tx + srcWidth + 2], 2);
            uint8_t c[4][3];
            for (int k = 0; k < 4; k++) {
                uint16_t v = q[k];
                c[k][2] = ((v & 0x1F) << 3) | ((v & 0x1C) >> 2);
                v >>= 3;
                c[k][1] = (v & 0xFC) | ((v & 0xC0) >> 6);
                v >>= 5;
                c[k][0] = (v & 0xF8) | ((v & 0xE0) >> 5);
            }
            for (int col = 0; col < 3; col++) {
                uint32_t p00 = c[0][col], p10 = c[1][col], p01 = c[2][col], p11 = c[3][col];
                p00 = ((p00 * nx_frac) + (p10 * x_frac) + FRAC_VAL / 2) >> FRAC_BITS;
                p01 = ((p01 * nx_frac) + (p11 * x_frac) + FRAC_VAL / 2) >> FRAC_BITS;
                p00 = ((p00 * ny_frac) + (p01 * y_frac) + FRAC_VAL / 2) >> FRAC_BITS;
                *d++ = (uint8_t)p00;
            }
        }
    }
}
// crop_and_interpolate() du SDK, 1280 × 720 RGB565 : la trame est modifiée en place
static void sdk(uint8_t* raw, uint8_t* dst, int dw, int dh) {
    const uint32_t cw = (uint32_t)(dw * 720) / dh;
    frame_crop_sdk(raw, 1280, (1280 - cw) / 2, 0, cw, 720);
    resize_sdk(raw, cw, 720, dst, dw, dh);
}

static int compare(const char* nom, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    long diff = 0; int mx = 0;
    for (size_t i = 0; i < a.size(); ++i) { int e = abs((int)a[i] - (int)b[i]); if (e) { ++diff; if (e > mx) mx = e; } }
    printf("%-28s %7ld octets différents sur %zu, écart max %d\n", nom, diff, a.size(), mx);
    return diff != 0;
}

int main(int argc, char** argv) {
    const size_t N = 1280 * 720 * 2;
    if (argc == 5) {   // trame de la carte
        std::vector<uint8_t> raw(N + 4096), hw;
        FILE* f = fopen(argv[1], "rb"); if (!f) return 2;
        size_t got = fread(raw.data(), 1, raw.size(), f); fclose(f);
        if (got < N) { fprintf(stderr, "trame trop courte\n"); return 2; }
        int W = atoi(argv[3]), H = atoi(argv[4]);
        hw.resize((size_t)W * H * 3);
        f = fopen(argv[2], "rb"); if (!f) return 2;
        size_t g2 = fread(hw.data(), 1, hw.size(), f); fclose(f);
        if (g2 < hw.size()) { fprintf(stderr, "tampon RGB trop court\n"); return 2; }
        std::vector<uint8_t> ref(hw.size()), copie = raw;
        sdk(copie.data(), ref.data(), W, H);
        return compare("carte contre ancien SDK", ref, hw);
    }
    int echec = 0;
    const int tailles[3][2] = {{512, 512}, {416, 416}, {320, 320}};
    for (int cas = 0; cas < 5; ++cas) {
        std::vector<uint8_t> raw(N + 4096);
        uint32_t s = 12345u + cas;
        for (size_t i = 0; i < raw.size(); i += 2) {
            uint16_t v;
            if (cas < 2) { s = s * 1664525u + 1013904223u; v = s >> 16; }                       // aléatoire
            else if (cas == 2) v = ((i / 2) % 1280) * 31 / 1279 | (((i / 2) / 1280) * 63 / 719) << 5 | (((i / 2) % 1280) * 31 / 1279) << 11;  // dégradé
            else if (cas == 3) v = (((i / 2) % 7) < 3) ? 0xFFFF : 0x0000;                       // rayures saturées
            else v = (((i / 2) / 1280 / 5) & 1) ? 0xF81F : 0x07E0;                                // lignes alternées
            memcpy(&raw[i], &v, 2);
        }
        for (auto& t : tailles) {
            std::vector<uint8_t> a((size_t)t[0] * t[1] * 3), b(a.size()), copie = raw, intact = raw;
            sdk(copie.data(), a.data(), t[0], t[1]);
            if (camres_resize_rgb565(raw.data(), 1280, 720, b.data(), t[0], t[1])) { puts("refus"); return 1; }
            char nom[64]; snprintf(nom, sizeof nom, "cas %d, %dx%d", cas, t[0], t[1]);
            echec |= compare(nom, a, b);
            if (memcmp(raw.data(), intact.data(), raw.size())) { puts("la trame source a été modifiée"); echec = 1; }
        }
    }
    puts(echec ? "ÉCHEC" : "OK : identique octet pour octet");
    return echec;
}
