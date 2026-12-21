// Sonde de la SRAM étendue (SRAM6 à SRAM9, 5,25 Mio) sur le cœur HP.
//
// Chaque étape est affichée avant d'être faite : si la carte se bloque, la
// dernière ligne jaune de l'écran dit où.
//   1. mise sous tension par le Secure Enclave (extended_sram::power_on() : bits de
//      memory_blocks et domaines PD_SRAM_CTRL_AON et PD_SRAMS), en gardant le
//      sous-système de débogage si SRAM_PROBE_KEEP_DEBUG ;
//   2. région MPU pour 0x60000000-0x633FFFFF ;
//   3. lecture de contrôle du premier, puis du dernier mot de chaque bloc. Une
//      erreur de bus est signalée sans bloquer le cœur ; un bloc qui ne répond pas
//      du tout le bloque, et l'écran montre lequel ;
//   4. motif écrit dans tous les blocs lisibles, puis relu (repliements d'adresses compris) ;
//   5. débit CPU en écriture et en lecture, comparé à la DTCM, à SRAM1 et à la MRAM.
// Résultats : écran, console (UART2, 115 200 bauds) et structure Results recopiée
// au début de SRAM1 (0x08000000), lisible par la J-Link. Cf. README.md.
#include <cinttypes>
#include <cstdint>
#include <cstdio>

#include "board.hpp"
#include "display_draw.hpp"
#include "extended_sram.hpp"
#include "platform_drivers.h"  // PD_DBSS_MASK (aipm.h)

#include "RTE_Components.h"
#include CMSIS_device_header

#ifndef SRAM_PROBE_KEEP_DEBUG
#define SRAM_PROBE_KEEP_DEBUG 1
#endif

// Profil d'exécution du SDK (platform_drivers.c), tenu à jour par extended_sram::power_on().
extern "C" run_profile_t default_runprof;

namespace {

constexpr int kBanks = extended_sram::kBankCount;

// Recopiée au début de SRAM1 (board::arena(), 0x08000000) à chaque arrêt de la sonde.
struct Results {
    uint32_t magic;              // kMagic : « SPRB » en mémoire
    uint32_t version;            // kVersion
    uint32_t done;               // 1 si toutes les étapes ont eu lieu
    uint32_t core_clock_hz;
    uint32_t power_error;        // 0 : profil accepté par le Secure Enclave
    int32_t mpu_region;          // >= 0 : région MPU utilisée ; < 0 : erreur de map_in_mpu()
    uint32_t power_domains;      // profil appliqué
    uint32_t memory_blocks;
    uint32_t debug_kept;         // 1 si PD_DBSS est resté dans le profil
    struct BankResult {
        uint32_t readable;       // lecture de contrôle sans erreur de bus
        uint32_t errors;         // mots faux après écriture du motif
        uint32_t write_mbps;
        uint32_t read_mbps;
    } bank[kBanks];
    struct Speed {
        uint32_t write_mbps;     // 0 pour la MRAM (lecture seule)
        uint32_t read_mbps;
    } dtcm, sram1, mram;
};
constexpr uint32_t kMagic = 0x42525053u;
constexpr uint32_t kVersion = 2;

Results g_results;                                  // en DTCM pendant le test
volatile uint32_t g_sink;                            // garde les lectures de mesure
alignas(32) uint32_t g_dtcm_buffer[128 * 1024 / 4];  // référence DTCM (.bss du SDK)

constexpr uintptr_t kMramBase = 0x80008000u;         // début de l'image applicative
constexpr size_t kMramBytes = 512 * 1024;

constexpr display::Pixel kBackground = display::rgb565(16, 16, 16);
constexpr display::Pixel kWhite = display::rgb565(255, 255, 255);
constexpr display::Pixel kGreen = display::rgb565(64, 224, 64);
constexpr display::Pixel kRed = display::rgb565(240, 64, 64);
constexpr display::Pixel kYellow = display::rgb565(240, 208, 64);
constexpr int kScale = 2;  // glyphes de 16 x 24 px : 29 caractères sur une dalle de 480 px

// Lignes numérotées, réécrites sur place : console et écran.
class Screen {
public:
    explicit Screen(const display::Framebuffer& fb)
        : fb_(fb), columns_((fb.width - kMargin) / display::text_width(1, kScale)) {
        if (columns_ > kMaxColumns) columns_ = kMaxColumns;
        if (columns_ < 0) columns_ = 0;
    }
    void row(int index, const char* text, display::Pixel colour = kWhite) {
        printf("%s\n", text);
        // Complétée par des espaces pour effacer l'ancien texte, coupée à la largeur de la dalle.
        char padded[kMaxColumns + 1];
        snprintf(padded, sizeof padded, "%-*.*s", columns_, columns_, text);
        display::draw_text(fb_, kMargin, kMargin + index * (display::text_height(kScale) + 6), padded, kScale,
                           colour, kBackground);
    }

private:
    static constexpr int kMargin = 8;
    static constexpr int kMaxColumns = 40;
    display::Framebuffer fb_;
    int columns_;
};

enum Row {
    kRowTitle = 0,
    kRowPower,
    kRowDomains,
    kRowDebug,
    kRowMpu,
    kRowUnits,
    kRowHeader,
    kRowFirstBank,
    kRowReferences = kRowFirstBank + kBanks + 1,
    kRowDtcm,
    kRowSram1,
    kRowMram,
    kRowSummary = kRowMram + 2,
    kRowJlink,
};

// Motif dépendant de l'adresse : deux adresses qui tomberaient sur la même
// cellule (repliement) donnent des mots faux à la relecture.
uint32_t pattern(uintptr_t address, uint32_t seed) {
    uint32_t x = static_cast<uint32_t>(address) ^ seed;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

void write_pattern(const extended_sram::Bank& bank, uint32_t seed) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(bank.base);
    for (size_t i = 0; i < bank.size / 4; ++i) p[i] = pattern(bank.base + 4 * i, seed);
    __DSB();
}

uint32_t count_errors(const extended_sram::Bank& bank, uint32_t seed) {
    // Relire la mémoire et non le cache (attribut write-through : rien à perdre).
    SCB_CleanInvalidateDCache_by_Addr(reinterpret_cast<void*>(bank.base), static_cast<int32_t>(bank.size));
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(bank.base);
    uint32_t errors = 0;
    for (size_t i = 0; i < bank.size / 4; ++i) {
        if (p[i] != pattern(bank.base + 4 * i, seed)) ++errors;
    }
    return errors;
}

uint32_t mbps(uint64_t bytes, uint64_t cycles) {
    if (cycles == 0) return 0;
    return static_cast<uint32_t>(bytes * board::core_clock_hz() / cycles / 1000000u);
}

// Débit CPU en Mo/s : écriture puis lecture séquentielles, mots de 32 bits,
// boucle déroulée par 8. Même code pour toutes les mémoires : seul l'écart compte.
Results::Speed speed(uintptr_t base, size_t size, bool writable) {
    Results::Speed s{0, 0};
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(base);
    const size_t words = (size / 4) & ~static_cast<size_t>(7);
    if (writable) {
        const uint64_t t0 = board::cycles();
        for (size_t i = 0; i < words; i += 8) {
            const uint32_t v = static_cast<uint32_t>(i);
            p[i] = v;
            p[i + 1] = v;
            p[i + 2] = v;
            p[i + 3] = v;
            p[i + 4] = v;
            p[i + 5] = v;
            p[i + 6] = v;
            p[i + 7] = v;
        }
        __DSB();
        s.write_mbps = mbps(words * 4, board::cycles() - t0);
    }
    SCB_CleanInvalidateDCache_by_Addr(reinterpret_cast<void*>(base), static_cast<int32_t>(size));
    uint32_t sum = 0;
    const uint64_t t0 = board::cycles();
    for (size_t i = 0; i < words; i += 8) {
        sum += p[i] + p[i + 1] + p[i + 2] + p[i + 3] + p[i + 4] + p[i + 5] + p[i + 6] + p[i + 7];
    }
    s.read_mbps = mbps(words * 4, board::cycles() - t0);
    g_sink = sum;
    return s;
}

// Lecture de contrôle bloc par bloc, résultat affiché aussitôt ; puis motif écrit
// dans tous les blocs lisibles avant d'être relu. Renvoie le nombre de blocs en échec.
int test_banks(Screen& screen, uint32_t seed) {
    char text[40];
    for (int b = 0; b < kBanks; ++b) {
        const extended_sram::Bank& bank = extended_sram::bank(b);
        const unsigned kib = static_cast<unsigned>(bank.size / 1024);
        g_results.bank[b] = {};
        snprintf(text, sizeof text, "%-6s %4uK LIT DEBUT...", bank.name, kib);
        screen.row(kRowFirstBank + b, text, kYellow);
        bool ok = extended_sram::readable(bank.base);
        if (ok) {
            snprintf(text, sizeof text, "%-6s %4uK LIT FIN...", bank.name, kib);
            screen.row(kRowFirstBank + b, text, kYellow);
            ok = extended_sram::readable(bank.base + bank.size - 4);
        }
        g_results.bank[b].readable = ok ? 1u : 0u;
        snprintf(text, sizeof text, "%-6s %4uK %s", bank.name, kib, ok ? "LISIBLE" : "ERREUR BUS");
        screen.row(kRowFirstBank + b, text, ok ? kWhite : kRed);
    }
    for (int b = 0; b < kBanks; ++b) {
        const extended_sram::Bank& bank = extended_sram::bank(b);
        if (!g_results.bank[b].readable) continue;
        snprintf(text, sizeof text, "%-6s %4uK ECRITURE...", bank.name, static_cast<unsigned>(bank.size / 1024));
        screen.row(kRowFirstBank + b, text, kYellow);
        write_pattern(bank, seed);
    }
    int failed = 0;
    for (int b = 0; b < kBanks; ++b) {
        const extended_sram::Bank& bank = extended_sram::bank(b);
        const unsigned kib = static_cast<unsigned>(bank.size / 1024);
        if (!g_results.bank[b].readable) {
            ++failed;
            continue;
        }
        g_results.bank[b].errors = count_errors(bank, seed);
        if (g_results.bank[b].errors != 0) {
            snprintf(text, sizeof text, "%-6s %4uK %" PRIu32 " FAUX", bank.name, kib, g_results.bank[b].errors);
            screen.row(kRowFirstBank + b, text, kRed);
            ++failed;
        } else {
            snprintf(text, sizeof text, "%-6s %4uK MOTIF OK", bank.name, kib);
            screen.row(kRowFirstBank + b, text, kGreen);
        }
    }
    return failed;
}

// Recopie les résultats au début de SRAM1, où la J-Link peut les lire.
void publish() {
    *reinterpret_cast<Results*>(board::arena()) = g_results;
    SCB_CleanDCache_by_Addr(board::arena(), static_cast<int32_t>(sizeof(Results)));
}

// Boucle active plutôt que __WFI() : le cœur reste éveillé pour la J-Link.
[[noreturn]] void stop() {
    for (;;) __NOP();
}

}  // namespace

int main() {
    if (!board::init()) {
        printf("board init failed\n");
        return 1;
    }
    const display::Framebuffer fb = board::framebuffer();
    display::fill(fb, kBackground);
    if (!board::lcd_init()) printf("LCD init failed, continuing without display\n");
    Screen screen(fb);
    char text[64];

    g_results = {};
    g_results.magic = kMagic;
    g_results.version = kVersion;
    g_results.core_clock_hz = board::core_clock_hz();
    snprintf(text, sizeof text, "SONDE SRAM6-9 V%" PRIu32 " (%s)", kVersion, ALIF_SUBSYSTEM_NAME);
    screen.row(kRowTitle, text);

    // 1. Mise sous tension. Si le Secure Enclave refuse le domaine de débogage,
    //    on réessaie sans lui : la sonde porte sur la SRAM.
    screen.row(kRowPower, "ALIM: ...", kYellow);
    uint32_t extra = SRAM_PROBE_KEEP_DEBUG ? PD_DBSS_MASK : 0u;
    uint32_t err = extended_sram::power_on(extra);
    if (err != 0 && extra != 0) {
        extra = 0;
        err = extended_sram::power_on(extra);
    }
    g_results.power_error = err;
    g_results.debug_kept = (extra & PD_DBSS_MASK) ? 1u : 0u;
    g_results.power_domains = default_runprof.power_domains;
    g_results.memory_blocks = default_runprof.memory_blocks;
    if (err != 0) {
        snprintf(text, sizeof text, "ALIM: REFUS 0x%08" PRIX32, err);
        screen.row(kRowPower, text, kRed);
        publish();
        stop();
    }
    snprintf(text, sizeof text, "ALIM: OK BLOCS 0x%06" PRIX32, g_results.memory_blocks);
    screen.row(kRowPower, text, kGreen);
    snprintf(text, sizeof text, "DOMAINES: 0x%03" PRIX32, g_results.power_domains);
    screen.row(kRowDomains, text, kGreen);
    screen.row(kRowDebug, g_results.debug_kept ? "DEBUG (PD_DBSS): GARDE" : "DEBUG (PD_DBSS): COUPE",
               g_results.debug_kept ? kGreen : kYellow);

    // 2. MPU.
    g_results.mpu_region = extended_sram::map_in_mpu();
    if (g_results.mpu_region < 0) {
        snprintf(text, sizeof text, "MPU: ECHEC %d", static_cast<int>(g_results.mpu_region));
        screen.row(kRowMpu, text, kRed);
        publish();
        stop();
    }
    snprintf(text, sizeof text, "MPU: REGION %d", static_cast<int>(g_results.mpu_region));
    screen.row(kRowMpu, text, kGreen);

    // 3 et 4. Lecture de contrôle et motif.
    screen.row(kRowUnits, "DEBITS CPU EN MO/S");
    screen.row(kRowHeader, "BLOC   TAILLE   ECR  LECT");
    const int failed = test_banks(screen, 0xA5A5F00Du);

    // 5. Débits : blocs valides, puis références.
    size_t usable = 0;
    for (int b = 0; b < kBanks; ++b) {
        const extended_sram::Bank& bank = extended_sram::bank(b);
        Results::BankResult& r = g_results.bank[b];
        if (!r.readable || r.errors != 0) continue;
        const Results::Speed s = speed(bank.base, bank.size, true);
        r.write_mbps = s.write_mbps;
        r.read_mbps = s.read_mbps;
        usable += bank.size;
        snprintf(text, sizeof text, "%-6s %4uK OK %4" PRIu32 " %4" PRIu32, bank.name,
                 static_cast<unsigned>(bank.size / 1024), r.write_mbps, r.read_mbps);
        screen.row(kRowFirstBank + b, text, kGreen);
    }
    screen.row(kRowReferences, "REFERENCES      ECR  LECT");
    g_results.dtcm = speed(reinterpret_cast<uintptr_t>(g_dtcm_buffer), sizeof g_dtcm_buffer, true);
    snprintf(text, sizeof text, "DTCM    128K    %4" PRIu32 " %4" PRIu32, g_results.dtcm.write_mbps,
             g_results.dtcm.read_mbps);
    screen.row(kRowDtcm, text);
    g_results.sram1 = speed(reinterpret_cast<uintptr_t>(board::arena()), board::arena_size(), true);
    snprintf(text, sizeof text, "SRAM1  %4uK    %4" PRIu32 " %4" PRIu32,
             static_cast<unsigned>(board::arena_size() / 1024), g_results.sram1.write_mbps,
             g_results.sram1.read_mbps);
    screen.row(kRowSram1, text);
    g_results.mram = speed(kMramBase, kMramBytes, false);
    snprintf(text, sizeof text, "MRAM    512K       - %4" PRIu32, g_results.mram.read_mbps);
    screen.row(kRowMram, text);

    // Bilan.
    if (failed == 0) {
        snprintf(text, sizeof text, "UTILISABLE: %u KIO", static_cast<unsigned>(usable / 1024));
        screen.row(kRowSummary, text, kGreen);
    } else {
        snprintf(text, sizeof text, "ECHEC: %d BLOC(S), %u KIO OK", failed, static_cast<unsigned>(usable / 1024));
        screen.row(kRowSummary, text, kRed);
    }
    g_results.done = 1;
    publish();
    screen.row(kRowJlink, "RESULTATS: 0x08000000");
    printf("sram_probe: done, results at %p (%u bytes)\n", static_cast<void*>(board::arena()),
           static_cast<unsigned>(sizeof(Results)));
    stop();
}
