// Test hôte du prétraitement : identité exacte avec image::QuantLut::init + boucle du SDK, sur les 256 valeurs
// (pour plusieurs échelles/zéros) et sur une trame complète 512 × 512 × 3. Sur hôte, la voie testée est la voie C de
// preprocess_helium.cpp (CAMRES_NO_MVE) ; la voie Helium (gather) est vérifiée sur la carte par le rejeu et la sonde.
//   g++ -O2 -DCAMRES_NO_MVE host_pre.cpp ../preprocess_helium.cpp -I.. -o host_pre && ./host_pre
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "preprocess_helium.h"

static void init(int8_t* t, float scale, int zp) {   // recopie de image::QuantLut::init (SDK)
    for (int p = 0; p < 256; ++p) {
        int code = static_cast<int>(static_cast<float>(p) * scale + 0.5f) + zp;
        if (code > 127) code = 127;
        if (code < -128) code = -128;
        t[p] = static_cast<int8_t>(code);
    }
}

int main() {
    int bad = 0;
    const float scales[] = {0.4980392156862745f, 1.0f, 0.25f};
    const int zps[] = {0, -128, 5};
    for (float sc : scales) for (int zp : zps) {
        int8_t t[256];
        init(t, sc, zp);
        uint8_t in[256 + 16];
        for (int i = 0; i < 256; ++i) in[i] = static_cast<uint8_t>(i);
        int8_t out[256 + 16] = {};
        dualpre::rgb888_to_codes_mve(in, 256, t, out);
        for (int i = 0; i < 256; ++i) if (out[i] != t[i]) ++bad;
    }
    int8_t t[256];
    init(t, 0.4980392156862745f, 0);
    const int n = 512 * 512 * 3 - 0;
    std::vector<uint8_t> in(n);
    std::srand(1);
    for (auto& v : in) v = static_cast<uint8_t>(std::rand());
    for (int len : {n, n - 1, n - 7, 15, 16, 17, 1}) {
        std::vector<int8_t> out(len + 32, 99);
        dualpre::rgb888_to_codes_mve(in.data(), len, t, out.data());
        for (int i = 0; i < len; ++i) if (out[i] != t[in[i]]) ++bad;
        for (int i = len; i < len + 32; ++i) if (out[i] != 99) ++bad;   // pas d'écriture au-delà
    }
    std::printf("%d octets différents\n", bad);
    return bad != 0;
}
