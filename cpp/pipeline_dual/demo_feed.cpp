// Mode démo du HP (-DDUAL_DEMO=ON) : voir demo_feed.h. Appelé par __wrap_get_image_data (camera_wrap.c), c'est-à-dire
// sous le NPU de l'image précédente avec le double tampon : la copie (≈ 768 Kio lus en SRAM8, lente) s'y cache.
#include "demo_feed.h"
#include "demo_jpeg.h"
#include "board.hpp"

#include <cstring>

#include "RTE_Components.h"
#include CMSIS_device_header
#include "extended_sram.hpp"

namespace {
constexpr uint32_t kMaxLargeur = 512, kMaxHauteur = 512;   // le plus grand détecteur servi (512 × 512 × 3)
constexpr uint32_t kSlot = kMaxLargeur * kMaxHauteur * 3;  // 786 432 o, multiple de 32
// Deux emplacements en SRAM8 (script extended_sram.ld) : sections NOLOAD, que le HP ne touche pas au démarrage.
EXTENDED_SRAM_SECTION("sram8") uint8_t g_slot0[kSlot];
EXTENDED_SRAM_SECTION("sram8") uint8_t g_slot1[kSlot];

// Même dilatation 5/6 bits -> 8 bits que camera_resize.cpp (unpack) : le PC la reproduit pour les trames RGB565.
inline void rgb565_en_888(const uint16_t* s, uint8_t* d, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t v = s[i];
        d[3 * i + 0] = static_cast<uint8_t>(((v >> 8) & 0xF8u) | (((v >> 8) & 0xE0u) >> 5));
        const uint32_t w = v >> 3;
        d[3 * i + 1] = static_cast<uint8_t>((w & 0xFCu) | ((w & 0xC0u) >> 6));
        d[3 * i + 2] = static_cast<uint8_t>(((v & 0x1Fu) << 3) | ((v & 0x1Cu) >> 2));
    }
}

// Image contenue dans chacun des tampons RGB de destination (au plus deux : double tampon). seq 0 = inconnu.
struct Contenu {
    const uint8_t* tampon;
    uint32_t seq;
};
Contenu g_contenu[2];

Contenu& contenu_de(const uint8_t* tampon) {
    for (auto& c : g_contenu)
        if (c.tampon == tampon) return c;
    for (auto& c : g_contenu)
        if (c.tampon == nullptr) {
            c.tampon = tampon;
            return c;
        }
    g_contenu[0] = Contenu{tampon, 0};   // plus de deux tampons : ne devrait pas arriver, on oublie le premier
    return g_contenu[0];
}
}  // namespace

extern "C" {
volatile DemoCtl g_demo __attribute__((used));   // .bss du SDK (DTCM) : mis à zéro au démarrage

int demo_feed_get(uint8_t* image_data, int largeur, int hauteur) {
    if (g_demo.magic != DEMO_MAGIC) {   // premier appel : initialisation, `magic` en dernier
        g_demo.version = DEMO_VERSION;
        g_demo.largeur = static_cast<uint32_t>(largeur);
        g_demo.hauteur = static_cast<uint32_t>(hauteur);
        g_demo.slot_octets = kSlot;
        g_demo.slot_adr[0] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_slot0));
        g_demo.slot_adr[1] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(g_slot1));
        g_demo.seq[0] = g_demo.seq[1] = 0;
        g_demo.format[0] = g_demo.format[1] = DEMO_RGB888;
        g_demo.taille[0] = g_demo.taille[1] = 0;
        g_demo.force_camera = 0;
        g_demo.seq_lu = 0;
        g_demo.courant = DEMO_AUCUN;
        g_demo.traitees = g_demo.nouvelles = g_demo.camera = g_demo.erreurs = 0;
        g_demo.derniere_erreur = g_demo.decode_us = g_demo.decode_us_max = g_demo.decodees = g_demo.sautees = 0;
        __DMB();
        g_demo.magic = DEMO_MAGIC;
    }
    const uint32_t s0 = g_demo.seq[0], s1 = g_demo.seq[1];
    if (g_demo.force_camera || (s0 == 0 && s1 == 0) || static_cast<uint32_t>(largeur) > kMaxLargeur ||
        static_cast<uint32_t>(hauteur) > kMaxHauteur) {
        contenu_de(image_data).seq = 0;   // la caméra va réécrire ce tampon
        g_demo.camera = g_demo.camera + 1;
        return 0;
    }
    const uint32_t plus_recent = (s0 > s1) ? 0u : 1u;
    const uint32_t seq = plus_recent ? s1 : s0;
    uint32_t cur = g_demo.courant;
    const bool nouvelle = seq != g_demo.seq_lu;
    if (nouvelle) cur = plus_recent;   // sinon : on relit le dernier emplacement pris
    if (cur == DEMO_AUCUN) {           // seule image publiée déjà refusée : la caméra sert jusqu'à la suivante
        contenu_de(image_data).seq = 0;   // la caméra va réécrire ce tampon
        g_demo.camera = g_demo.camera + 1;
        return 0;
    }
    const uint32_t pixels = static_cast<uint32_t>(largeur) * static_cast<uint32_t>(hauteur);

    // Refus (format, octets, taille) décidé AVANT de toucher au tampon de la chaîne.
    auto refuser = [&](uint32_t code, bool nouvelle_refusee) -> int {
        g_demo.erreurs = g_demo.erreurs + 1;
        g_demo.derniere_erreur = code;
        if (nouvelle_refusee) g_demo.seq_lu = seq;   // l'emplacement refusé est rendu au PC ; `courant` ne bouge pas
        return 0;
    };
    // Décode l'emplacement `e` (L'emplacement est écrit par la J-Link, hors du cache : invalider avant de lire, le cache D
    // peut garder les lignes de l'image précédente du même emplacement). Rend le code d'erreur de demo_jpeg.h.
    auto jpeg = [&](uint32_t e) -> uint32_t {
        const uint32_t octets = g_demo.taille[e];
        if (octets == 0 || octets > kSlot) return DEMO_JPEG_ERR_OCTETS;
        Contenu& deja = contenu_de(image_data);
        const uint32_t seq_e = g_demo.seq[e];
        if (seq_e != 0 && deja.seq == seq_e) {   // ce tampon contient déjà cette image : rien à refaire
            g_demo.sautees = g_demo.sautees + 1;
            g_demo.decodees = g_demo.decodees + 1;
            return DEMO_JPEG_OK;
        }
        deja.seq = 0;   // le décodage réécrit le tampon (à moitié écrit en cas d'échec)
        const uint8_t* s = e ? g_slot1 : g_slot0;
        SCB_InvalidateDCache_by_Addr(const_cast<uint8_t*>(s), static_cast<int32_t>((octets + 31u) & ~31u));
        __DSB();
        const uint64_t t0 = board::cycles();
        const int rc = demo_jpeg_decode(s, octets, image_data, static_cast<uint32_t>(largeur), static_cast<uint32_t>(hauteur));
        if (rc == DEMO_JPEG_OK) {
            const uint32_t us = static_cast<uint32_t>((board::cycles() - t0) * 1000000u / board::core_clock_hz());
            g_demo.decode_us = us;
            if (us > g_demo.decode_us_max) g_demo.decode_us_max = us;
            g_demo.decodees = g_demo.decodees + 1;
            deja.seq = seq_e;
        }
        return static_cast<uint32_t>(rc);
    };

    const uint32_t fmt = g_demo.format[cur];
    if (fmt == DEMO_JPEG) {
        uint32_t rc = jpeg(cur);
        if (rc != DEMO_JPEG_OK) {
            const bool avait_precedente = !nouvelle ? false : (g_demo.courant != DEMO_AUCUN);
            refuser(rc, nouvelle);
            if (!avait_precedente) {   // pas d'image précédente (ou la relue est elle-même illisible) : la caméra sert
                contenu_de(image_data).seq = 0;   // la caméra va réécrire ce tampon
                g_demo.camera = g_demo.camera + 1;
                return 0;
            }
            // image précédente : `courant` n'a pas changé, on la décode à nouveau (le tampon peut être à moitié écrit)
            const uint32_t prec = g_demo.courant;
            if (g_demo.format[prec] != DEMO_JPEG || jpeg(prec) != DEMO_JPEG_OK) {
                contenu_de(image_data).seq = 0;   // la caméra va réécrire ce tampon
                g_demo.camera = g_demo.camera + 1;
                return 0;
            }
        } else if (nouvelle) {
            g_demo.courant = cur;
            g_demo.seq_lu = seq;
            g_demo.nouvelles = g_demo.nouvelles + 1;
        }
        g_demo.traitees = g_demo.traitees + 1;
        return 1;
    }
    if ((fmt != DEMO_RGB888 && fmt != DEMO_RGB565) || pixels * (fmt == DEMO_RGB888 ? 3u : 2u) > kSlot) {
        refuser(200, false);
        contenu_de(image_data).seq = 0;   // la caméra va réécrire ce tampon
        g_demo.camera = g_demo.camera + 1;
        return 0;
    }
    if (nouvelle) {   // avant la copie : l'autre emplacement est libre pour le PC, celui-ci n'est plus écrit
        g_demo.courant = cur;
        g_demo.seq_lu = seq;
        g_demo.nouvelles = g_demo.nouvelles + 1;
    }
    // L'emplacement est écrit par la J-Link, hors du cache : invalider avant de lire.
    const uint8_t* src = cur ? g_slot1 : g_slot0;
    SCB_InvalidateDCache_by_Addr(const_cast<uint8_t*>(src), static_cast<int32_t>(kSlot));
    __DSB();
    contenu_de(image_data).seq = 0;
    if (fmt == DEMO_RGB888) {
        std::memcpy(image_data, src, pixels * 3u);
    } else {
        rgb565_en_888(reinterpret_cast<const uint16_t*>(src), image_data, pixels);
    }
    g_demo.traitees = g_demo.traitees + 1;
    return 1;
}
}
