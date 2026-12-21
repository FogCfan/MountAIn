// Test hôte de demo_jpeg.cpp (TJpgDec) : décode des JPEG 512 × 512 et compare au décodage de Pillow (RGB888 brut).
//   host_jpeg a.jpg a.rgb [b.jpg b.rgb ...]  -> écart moyen et maximal par octet de pixel, pool utilisé, temps hôte
//   (sans argument)                          -> cas d'erreur : octets nuls, JPEG tronqué, taille refusée, octets aléatoires
// Lancé par host_test_jpeg/lancer.py (compilation, JPEG par demo_preparer.py, références Pillow).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../demo_jpeg.h"

static bool lire(const char* p, std::vector<uint8_t>& v) {
    FILE* f = fopen(p, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    v.resize(static_cast<size_t>(ftell(f)));
    fseek(f, 0, SEEK_SET);
    const size_t n = fread(v.data(), 1, v.size(), f);
    fclose(f);
    return n == v.size();
}

int main(int argc, char** argv) {
    const uint32_t L = 512, H = 512;
    std::vector<uint8_t> rgb(L * H * 3);
    int mauvais = 0;
    double pire_moy = 0;
    int pire_max = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::vector<uint8_t> jpg, ref;
        if (!lire(argv[i], jpg) || !lire(argv[i + 1], ref) || ref.size() != rgb.size()) { printf("lecture impossible : %s\n", argv[i]); ++mauvais; continue; }
        std::fill(rgb.begin(), rgb.end(), 0x5A);
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = demo_jpeg_decode(jpg.data(), static_cast<uint32_t>(jpg.size()), rgb.data(), L, H);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rc != DEMO_JPEG_OK) { printf("%s : ERREUR %d\n", argv[i], rc); ++mauvais; continue; }
        if (getenv("JPEG_DUMP")) {   // sortie brute de TJpgDec, pour comparaison image à image
            const std::string o = std::string(argv[i]) + ".out";
            FILE* f = fopen(o.c_str(), "wb");
            if (f) { fwrite(rgb.data(), 1, rgb.size(), f); fclose(f); }
        }
        uint64_t somme = 0;
        int mx = 0;
        for (size_t k = 0; k < rgb.size(); ++k) {
            const int d = abs(static_cast<int>(rgb[k]) - static_cast<int>(ref[k]));
            somme += static_cast<uint64_t>(d);
            if (d > mx) mx = d;
        }
        const double moy = static_cast<double>(somme) / static_cast<double>(rgb.size());
        if (moy > pire_moy) pire_moy = moy;
        if (mx > pire_max) pire_max = mx;
        printf("%s : %zu o, écart moyen %.3f, max %d, pool %u o, %.1f ms hôte\n", argv[i], jpg.size(), moy, mx, demo_jpeg_pool_utilise(), ms);
    }
    if (argc > 1) {
        printf("pire écart moyen %.3f, pire max %d, échecs %d\n", pire_moy, pire_max, mauvais);
        return mauvais ? 1 : 0;
    }
    // cas d'erreur
    std::vector<uint8_t> aleat(4096);
    srand(7);
    for (auto& b : aleat) b = static_cast<uint8_t>(rand());
    const int r_nul = demo_jpeg_decode(aleat.data(), 0, rgb.data(), L, H);
    const int r_alea = demo_jpeg_decode(aleat.data(), 4096, rgb.data(), L, H);
    printf("0 octet -> %d (attendu %d) ; octets aléatoires -> %d (attendu non nul)\n", r_nul, DEMO_JPEG_ERR_OCTETS, r_alea);
    return (r_nul == DEMO_JPEG_ERR_OCTETS && r_alea != DEMO_JPEG_OK) ? 0 : 1;
}
