// Prétraitement RGB888 -> codes int8 en Helium (MVE) : 16 octets par itération, lecture de la table par
// *gather* d'octets (vldrbq_gather_offset), écriture de 128 bits. Remplace la boucle octet par octet du SDK
// (image::rgb888_to_codes, ~4,6 cycles/octet, écritures d'octets en SRAM1 write-through). Cf. audit point 1.
// Sans Helium (build hôte, CAMRES_NO_MVE) : la boucle d'origine, pour le test d'identité.
#include "preprocess_helium.h"

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1) && !defined(CAMRES_NO_MVE)
#include <arm_mve.h>
#define PREMVE 1
#endif

namespace dualpre {

void rgb888_to_codes_mve(const uint8_t* rgb, int n_bytes, const int8_t* table, int8_t* codes) {
#ifdef PREMVE
    const uint8_t* tab = reinterpret_cast<const uint8_t*>(table);
    uint8_t* out = reinterpret_cast<uint8_t*>(codes);
    int n = n_bytes;
    while (n > 0) {
        mve_pred16_t p = vctp8q(static_cast<uint32_t>(n));
        uint8x16_t idx = vldrbq_z_u8(rgb, p);
        uint8x16_t val = vldrbq_gather_offset_z_u8(tab, idx, p);
        vstrbq_p_u8(out, val, p);
        rgb += 16;
        out += 16;
        n -= 16;
    }
#else
    for (int i = 0; i < n_bytes; ++i) codes[i] = table[rgb[i]];
#endif
}

// Imagette retournée gauche-droite : sortie[3x+c] = table[entrée[3(P-1-x)+c]]. Par ligne de 3P octets, l'octet j de
// sortie lit l'octet 3(P-1) - j + 2(j mod 3) de la ligne. Par paquet de 16 octets débutant en j0 : décalages
// 15 - i + 2((j0+i) mod 3) (0 à 19, tous positifs) sur la base ligne + 3(P-1) - j0 - 15, soit un gather à
// décalages décroissants, puis le gather dans la table. Trois vecteurs de décalages suivant j0 mod 3.
// Sans Helium, les mêmes décalages sont calculés voie par voie (le test hôte vérifie ainsi l'arithmétique).
void rgb888_mirror_to_codes_mve(const uint8_t* rgb, int side, const int8_t* table, int8_t* codes) {
    const uint8_t* tab = reinterpret_cast<const uint8_t*>(table);
    const int row_bytes = side * 3;
#ifdef PREMVE
    alignas(16) uint8_t offs[3][16];
    for (int ph = 0; ph < 3; ++ph)
        for (int i = 0; i < 16; ++i) offs[ph][i] = static_cast<uint8_t>(15 - i + 2 * ((ph + i) % 3));
    uint8x16_t ov[3] = {vld1q_u8(offs[0]), vld1q_u8(offs[1]), vld1q_u8(offs[2])};
#endif
    for (int y = 0; y < side; ++y) {
        const uint8_t* row = rgb + y * row_bytes;
        uint8_t* out = reinterpret_cast<uint8_t*>(codes) + y * row_bytes;
        for (int j0 = 0; j0 < row_bytes; j0 += 16) {
            const int n = row_bytes - j0 < 16 ? row_bytes - j0 : 16;
            const uint8_t* base = row + 3 * (side - 1) - j0 - 15;
#ifdef PREMVE
            mve_pred16_t p = vctp8q(static_cast<uint32_t>(n));
            uint8x16_t idx = vldrbq_gather_offset_z_u8(base, ov[j0 % 3], p);
            uint8x16_t val = vldrbq_gather_offset_z_u8(tab, idx, p);
            vstrbq_p_u8(out + j0, val, p);
#else
            for (int i = 0; i < n; ++i) out[j0 + i] = static_cast<uint8_t>(tab[base[15 - i + 2 * ((j0 + i) % 3)]]);
#endif
        }
    }
}

}  // namespace dualpre
