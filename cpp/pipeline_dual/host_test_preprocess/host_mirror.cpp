// Test hôte de la voie miroir du HE : identique à l'octet à la boucle de main_he.cpp (mirrored_patch_codes), pour
// des côtés multiples ou non de 16 (3·side non multiple de 16) et des imagettes couvrant les 256 valeurs.
//   g++ -O2 -DCAMRES_NO_MVE host_mirror.cpp ../preprocess_helium.cpp -I.. -o host_mirror && ./host_mirror
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "preprocess_helium.h"

int main() {
    int bad = 0;
    int8_t t[256];
    for (int p = 0; p < 256; ++p) t[p] = static_cast<int8_t>((p * 7 + 3) % 251 - 125);
    for (int side : {1, 2, 5, 16, 17, 31, 48, 96, 128}) {
        const int n = side * side * 3;
        std::vector<uint8_t> in(n);
        for (int i = 0; i < n; ++i) in[i] = static_cast<uint8_t>(i * 5 + side);   // parcourt les 256 valeurs
        if (n >= 256) for (int i = 0; i < 256; ++i) in[i * (n / 256)] = static_cast<uint8_t>(i);
        std::vector<int8_t> ref(n), out(n + 32, 99);
        for (int y = 0; y < side; ++y)
            for (int x = 0; x < side; ++x)
                for (int c = 0; c < 3; ++c)
                    ref[(y * side + x) * 3 + c] = t[in[(y * side + (side - 1 - x)) * 3 + c]];
        dualpre::rgb888_mirror_to_codes_mve(in.data(), side, t, out.data());
        for (int i = 0; i < n; ++i) if (out[i] != ref[i]) ++bad;
        for (int i = n; i < n + 32; ++i) if (out[i] != 99) ++bad;
        std::srand(side);
        for (auto& v : in) v = static_cast<uint8_t>(std::rand());
        for (int y = 0; y < side; ++y) for (int x = 0; x < side; ++x) for (int c = 0; c < 3; ++c)
            ref[(y * side + x) * 3 + c] = t[in[(y * side + (side - 1 - x)) * 3 + c]];
        dualpre::rgb888_mirror_to_codes_mve(in.data(), side, t, out.data());
        for (int i = 0; i < n; ++i) if (out[i] != ref[i]) ++bad;
    }
    std::printf("%d octets différents\n", bad);
    return bad != 0;
}
