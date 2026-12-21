// Prétraitement du détecteur sur le HP : RGB888 -> codes int8 par la table de 256 entrées (image::QuantLut), en Helium.
// Résultat identique octet pour octet à image::rgb888_to_codes du SDK (la table est lue, pas recalculée).
#pragma once
#include <cstdint>

namespace dualpre {
// table : 256 int8 (QuantLut::table) ; n_bytes = 3 × pixels
void rgb888_to_codes_mve(const uint8_t* rgb, int n_bytes, const int8_t* table, int8_t* codes);
// Imagette carrée side × side × 3 retournée gauche-droite, puis passée dans la table (voie miroir du HE)
void rgb888_mirror_to_codes_mve(const uint8_t* rgb, int side, const int8_t* table, int8_t* codes);
}  // namespace dualpre
