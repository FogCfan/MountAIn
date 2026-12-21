// Redimensionnement de la trame caméra 1280 × 720 RGB565 vers l'entrée du détecteur (RGB888), à la place de
// crop_and_interpolate() du SDK (frame_crop en place + resize_image_RGB565 à un pixel par itération, ~47 ms en 512).
//
// Même résultat, octet pour octet, que le SDK (arithmétique entière à 14 bits, demi-pixel de départ, mêmes
// arrondis), y compris deux défauts du SDK que l'on reproduit exprès (REQ-007) :
//   * la dernière colonne lit son voisin de droite à l'indice « largeur du recadrage », qui est dans la trame
//     tassée le premier pixel de la ligne suivante ;
//   * la dernière ligne lit sa voisine du bas à la ligne « hauteur du recadrage », qui est dans la trame tassée
//     la mémoire qui suit le bloc tassé, soit l'ancienne trame non encore écrasée (ligne 405 de la trame pour 720 lignes).
// Sans recadrage en place, la trame source reste intacte : on lit directement dans la trame 1280 × 720 avec son pas.
//
// Algorithme séparable : une ligne source est d'abord réduite en largeur (RGB888 entrelacé, mémoire locale), puis
// deux lignes réduites sont mélangées en hauteur. Une ligne réduite sert à deux lignes de sortie : 2 mémoires.
// Sous Helium (MVE) : 4 pixels par itération en largeur (lectures groupées des coins, mélange en 32 bits),
// 4 octets par itération en hauteur. Sans Helium (build hôte, tests) : le même calcul en C.
#include "camera_resize.h"

#include <cstdint>

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1) && !defined(CAMRES_NO_MVE)
#include <arm_mve.h>
#define CAMRES_MVE 1
#endif

namespace {

constexpr int FB = 14;
constexpr uint32_t FV = 1u << FB;
constexpr uint32_t FM = FV - 1;
constexpr int kMaxDst = 640;

struct Etat {
    uint32_t txo[kMaxDst];   // décalage en octets du pixel gauche, dans la ligne source (hors recadrage)
    uint32_t xf[kMaxDst];    // fraction x
    uint32_t nxf[kMaxDst];   // 1 - fraction x
    uint8_t hrow[2][kMaxDst * 3 + 16];
    int tag[2];
};
Etat g;

struct Geo {
    const uint16_t* raw;
    int srcW, x0, cropW, cropH, dstW;
    int nvec;   // nombre de colonnes (multiple de 4) traitables en Helium sur une ligne ordinaire
};

// Pixel de la trame tassée 720 × 720 de l'ancien code, à l'indice linéaire r * cropW + c.
inline uint16_t dense_px(const Geo& G, int r, int c) {
    const long idx = static_cast<long>(r) * G.cropW + c;
    if (idx < static_cast<long>(G.cropW) * G.cropH) {
        const long rr = idx / G.cropW;
        const long cc = idx - rr * G.cropW;
        return G.raw[rr * G.srcW + G.x0 + cc];
    }
    return G.raw[idx];   // au-delà du bloc tassé : l'ancienne trame, restée en place
}

inline void unpack(uint16_t v, uint32_t& r, uint32_t& gr, uint32_t& b) {
    b = ((v & 0x1Fu) << 3) | ((v & 0x1Cu) >> 2);
    const uint32_t w = v >> 3;
    gr = (w & 0xFCu) | ((w & 0xC0u) >> 6);
    r = ((v >> 8) & 0xF8u) | (((v >> 8) & 0xE0u) >> 5);
}

inline void hpix_scalar(const Geo& G, int r, int x, uint8_t* out) {
    const int tx = static_cast<int>(g.txo[x] >> 1);
    uint32_t a[3], b[3];
    unpack(dense_px(G, r, tx), a[0], a[1], a[2]);
    unpack(dense_px(G, r, tx + 1), b[0], b[1], b[2]);
    for (int k = 0; k < 3; ++k) out[k] = static_cast<uint8_t>((a[k] * g.nxf[x] + b[k] * g.xf[x] + FV / 2) >> FB);
}

// Réduit la ligne source r en largeur dans g.hrow[slot].
void hrow_compute(const Geo& G, int r, int slot) {
    uint8_t* out = g.hrow[slot];
    int x = 0;
#if CAMRES_MVE
    const uint16_t* rp = (r < G.cropH) ? G.raw + static_cast<long>(r) * G.srcW + G.x0 : G.raw + static_cast<long>(G.cropW) * G.cropH;
    const int nvec = (r < G.cropH) ? G.nvec : (G.dstW & ~3);
    static const uint32_t off3v[4] = {0, 3, 6, 9};
    const uint32x4_t off3 = vldrwq_u32(off3v);
    const uint32x4_t m8 = vdupq_n_u32(0xF8), mc = vdupq_n_u32(0xFC);
    for (; x < nvec; x += 4) {
        const uint32x4_t o = vldrwq_u32(&g.txo[x]);
        const uint32x4_t a = vldrhq_gather_offset_u32(rp, o);
        const uint32x4_t b = vldrhq_gather_offset_u32(rp + 1, o);
        const uint32x4_t nx = vldrwq_u32(&g.nxf[x]);
        const uint32x4_t xf = vldrwq_u32(&g.xf[x]);
        uint32x4_t ca, cb, h;
        // rouge
        ca = vandq(vshrq_n_u32(a, 8), m8); ca = vorrq(ca, vshrq_n_u32(ca, 5));
        cb = vandq(vshrq_n_u32(b, 8), m8); cb = vorrq(cb, vshrq_n_u32(cb, 5));
        h = vrshrq_n_u32(vaddq(vmulq(ca, nx), vmulq(cb, xf)), FB);
        vstrbq_scatter_offset_u32(out + 3 * x + 0, off3, h);
        // vert
        ca = vandq(vshrq_n_u32(a, 3), mc); ca = vorrq(ca, vshrq_n_u32(ca, 6));
        cb = vandq(vshrq_n_u32(b, 3), mc); cb = vorrq(cb, vshrq_n_u32(cb, 6));
        h = vrshrq_n_u32(vaddq(vmulq(ca, nx), vmulq(cb, xf)), FB);
        vstrbq_scatter_offset_u32(out + 3 * x + 1, off3, h);
        // bleu
        ca = vandq(vshlq_n_u32(a, 3), m8); ca = vorrq(ca, vshrq_n_u32(ca, 5));
        cb = vandq(vshlq_n_u32(b, 3), m8); cb = vorrq(cb, vshrq_n_u32(cb, 5));
        h = vrshrq_n_u32(vaddq(vmulq(ca, nx), vmulq(cb, xf)), FB);
        vstrbq_scatter_offset_u32(out + 3 * x + 2, off3, h);
    }
#endif
    for (; x < G.dstW; ++x) hpix_scalar(G, r, x, out + 3 * x);
}

int hrow_get(const Geo& G, int r, int autre) {
    for (int s = 0; s < 2; ++s)
        if (g.tag[s] == r) return s;
    const int s = (g.tag[0] == autre) ? 1 : 0;
    hrow_compute(G, r, s);
    g.tag[s] = r;
    return s;
}

}  // namespace

extern "C" int camres_resize_rgb565(const uint8_t* src, int srcW, int srcH, uint8_t* dst, int dstW, int dstH) {
    if (dstW <= 0 || dstH <= 0 || dstW > kMaxDst || srcH < 2) return -1;
    Geo G;
    G.raw = reinterpret_cast<const uint16_t*>(src);
    G.srcW = srcW;
    G.dstW = dstW;
    // même géométrie que calculate_crop_dims() du SDK (srcW > srcH)
    G.cropH = srcH;
    G.cropW = static_cast<int>((static_cast<uint32_t>(dstW) * static_cast<uint32_t>(srcH)) / static_cast<uint32_t>(dstH));
    if (G.cropW > srcW) return -1;
    G.x0 = (srcW - G.cropW) / 2;

    const uint32_t src_x_frac = (static_cast<uint32_t>(G.cropW) * FV) / static_cast<uint32_t>(dstW);
    const uint32_t src_y_frac = (static_cast<uint32_t>(G.cropH) * FV) / static_cast<uint32_t>(dstH);
    uint32_t acc = FV / 2;
    int nvec = 0;
    bool ordinaire = true;
    for (int x = 0; x < dstW; ++x, acc += src_x_frac) {
        const uint32_t tx = acc >> FB;
        g.txo[x] = tx * 2;
        g.xf[x] = acc & FM;
        g.nxf[x] = FV - (acc & FM);
        if (ordinaire && static_cast<int>(tx) + 1 >= G.cropW) ordinaire = false;
        if (ordinaire) nvec = x + 1;
    }
    G.nvec = nvec & ~3;
    g.tag[0] = g.tag[1] = -1;

    uint32_t yacc = FV / 2;
    const int n = dstW * 3;
    for (int y = 0; y < dstH; ++y, yacc += src_y_frac) {
        const int ty = static_cast<int>(yacc >> FB);
        const uint32_t yf = yacc & FM;
        const uint32_t ny = FV - yf;
        const int sa = hrow_get(G, ty, ty + 1);
        const int sb = hrow_get(G, ty + 1, ty);
        const uint8_t* A = g.hrow[sa];
        const uint8_t* B = g.hrow[sb];
        uint8_t* d = dst + static_cast<long>(y) * n;
#if CAMRES_MVE
        for (int i = 0; i < n; i += 4) {
            const mve_pred16_t p = vctp32q(n - i);
            const uint32x4_t a = vldrbq_z_u32(A + i, p);
            const uint32x4_t b = vldrbq_z_u32(B + i, p);
            const uint32x4_t h = vrshrq_n_u32(vaddq(vmulq_n_u32(a, ny), vmulq_n_u32(b, yf)), FB);
            vstrbq_p_u32(d + i, h, p);
        }
#else
        for (int i = 0; i < n; ++i) d[i] = static_cast<uint8_t>((A[i] * ny + B[i] * yf + FV / 2) >> FB);
#endif
    }
    return 0;
}
