// Voir demo_jpeg.h. TJpgDec est dans cpp/third_party/tjpgd (R0.03 ; JD_FORMAT 0 = RGB888, JD_FASTDECODE 1).
#include "demo_jpeg.h"

#include <string.h>

#include "tjpgd.h"

namespace {
constexpr uint32_t kPool = 4096;   // espace de travail de TJpgDec : tables, tampon d'entrée JD_SZBUF, MCU (mesuré par le test hôte)

struct Flux {
    const uint8_t* src;
    uint32_t n, pos;
    uint8_t* rgb;
    uint32_t largeur, hauteur;
};

alignas(8) uint8_t g_pool[kPool];
uint32_t g_pool_utilise = 0;

size_t entree(JDEC* jd, uint8_t* buf, size_t nb) {
    Flux* f = static_cast<Flux*>(jd->device);
    const uint32_t reste = f->n - f->pos;
    if (nb > reste) nb = reste;
    if (buf) memcpy(buf, f->src + f->pos, nb);   // buf nul : saut de nb octets
    f->pos += static_cast<uint32_t>(nb);
    return nb;
}

int sortie(JDEC* jd, void* bitmap, JRECT* r) {   // un bloc de MCU en RGB888 -> image complète
    Flux* f = static_cast<Flux*>(jd->device);
    const uint8_t* s = static_cast<const uint8_t*>(bitmap);
    const uint32_t w = static_cast<uint32_t>(r->right) - r->left + 1u;
    for (uint32_t y = r->top; y <= r->bottom && y < f->hauteur; ++y, s += w * 3u) {
        if (r->left >= f->largeur) continue;
        const uint32_t wc = (r->left + w > f->largeur) ? f->largeur - r->left : w;
        memcpy(f->rgb + (static_cast<size_t>(y) * f->largeur + r->left) * 3u, s, wc * 3u);
    }
    return 1;   // 0 interromprait le décodage
}
}  // namespace

extern "C" {
int demo_jpeg_decode(const uint8_t* jpeg, uint32_t n, uint8_t* rgb, uint32_t largeur, uint32_t hauteur) {
    if (n == 0) return DEMO_JPEG_ERR_OCTETS;
    Flux f{jpeg, n, 0, rgb, largeur, hauteur};
    JDEC jd;
    JRESULT rc = jd_prepare(&jd, entree, g_pool, kPool, &f);
    g_pool_utilise = kPool - static_cast<uint32_t>(jd.sz_pool);
    if (rc != JDR_OK) return static_cast<int>(rc);
    if (jd.width != largeur || jd.height != hauteur) return DEMO_JPEG_ERR_TAILLE;
    rc = jd_decomp(&jd, sortie, 0);
    return static_cast<int>(rc);
}
uint32_t demo_jpeg_pool_utilise(void) { return g_pool_utilise; }
}
