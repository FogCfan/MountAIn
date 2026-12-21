// Détecteur d'animaux sur l'Alif Ensemble E7 : caméra -> RGB888 -> codes int8 -> Ethos-U (MDv6-YOLOv10-c réduit à
// ses sorties brutes) -> décodage sur le M55 -> boîtes et classes sur le LCD, temps sur la console
// (cf. REQ-007 à REQ-012, REQ-021, REQ-023, REQ-024).
//
// La plateforme, la caméra, le LCD et TFLM viennent du SDK du porteur (board::, image::, display::, ModelRunner).
// model_io.hpp, généré depuis l'export, porte dans model::params les constantes du décodeur : classes, pas des
// trois échelles, seuils, plancher des logits de classe. Le décodage est celui de cpp/yolov10_decode/.

#include <cinttypes>
#include <cstdint>
#include <cstdio>

#include "board.hpp"
#include "display_draw.hpp"
#include "image_convert.hpp"
#include "model_io.hpp"
#include "model_runner.hpp"
#include "yolov10_decode.hpp"
#if defined(DETECTOR_ARENA_SRAM8) || defined(DETECTOR_RAW_SRAM8)
#include "extended_sram.hpp"       // banc E0 : arène dans SRAM8
#include "platform_drivers.h"     // PD_DBSS_MASK
#endif
#ifdef DUAL_PUBLISH
#include <cstring>

#include "dual_chain.hpp"   // bi-cœur : cpp/pipeline_dual/
#include "dual_shared.hpp"
#include "dual_species_names.hpp"   // généré par CMake (DUAL_SPECIES_DIR)
#ifdef DUAL_FAST_PREPROCESS
#include "preprocess_helium.h"
#endif
#ifdef DUAL_DOUBLE_TAMPON
#include "double_tampon.hpp"
extern "C" int dual_npu_fini(void);   // cpp/pipeline_dual/npu_hook.c
#endif
#else
struct Species;   // espèce rendue par le HE : seulement en bi-cœur, draw_frame reçoit alors nullptr
#endif

#ifndef DETECTION_MAX_DET
#define DETECTION_MAX_DET 5
#endif
#ifndef LCD_IMAGE_SCALE
#define LCD_IMAGE_SCALE 1
#endif
#ifndef LCD_MIRROR
#define LCD_MIRROR 0
#endif
#ifndef CAMERA_FLIP_VERTICAL
#define CAMERA_FLIP_VERTICAL 0
#endif

namespace {

namespace P = model::params;

constexpr int kImg = model::kInputWidth;
constexpr int kScale = LCD_IMAGE_SCALE;
constexpr int kLevels = P::kStridesCount;
constexpr int kClasses = P::kClassesCount;
constexpr int kMaxCandidates = 64;   // candidats gardés avant la fusion des boîtes
static_assert(model::kInputHeight == kImg && model::kInputChannels == 3, "ce modèle prend une image RGB carrée");
static_assert(model::kNumOutputs == 2 * kLevels, "une sortie de boîtes et une sortie de classes par échelle");
static_assert(P::kDflBins == yolov10::kDflBins, "le décodeur est écrit pour 16 intervalles DFL");
static_assert(kClasses != yolov10::kBoxChannels, "sorties de boîtes et de classes indiscernables par leur forme");

ModelRunner g_runner;
image::QuantLut g_lut;
yolov10::Detection g_candidates[kMaxCandidates];

}  // namespace

// Mesures par image, lisibles avec un débogueur (J-Link : mem32 &g_stats ; docs/GUIDE_CARTE.md §6).
struct Stats {
    volatile uint32_t frame;
    volatile uint32_t capture_ms;     // board::camera_wait : attente de l'image et conversion du HAL
    volatile uint32_t preprocess_ms;  // RGB -> codes int8
    volatile uint32_t npu_ms;         // Invoke()
    volatile uint32_t decode_us;      // décodage sur le M55, en microsecondes
    volatile uint32_t draw_ms;        // mise à jour de l'image affichée
    volatile uint32_t loop_ms;        // tour complet
    volatile uint32_t fps_x10;
    volatile int32_t detections;      // nombre de détections, ou code d'erreur négatif de yolov10::decode
    volatile uint32_t arena_used;     // octets de l'arène TFLM occupés
};
extern "C" Stats g_stats;
#ifdef DUAL_SELFTEST_FEED
extern "C" const uint8_t g_dual_feed_image[];
extern "C" const uint32_t g_dual_feed_image_len;
#endif
extern "C" yolov10::Detection g_detections[DETECTION_MAX_DET];
Stats g_stats;
yolov10::Detection g_detections[DETECTION_MAX_DET];

namespace {

// Tenseur du runtime dont la forme est (1, grille, grille, canaux), et sa quantification d'après l'export.
bool find_tensor(int grid, int channels, bool* used, const int8_t** data, float* scale, int* zero_point) {
    const model::TensorInfo wanted{1, channels, grid, grid, 0.0f, 0};
    const int index = g_runner.find_output(wanted, used);
    if (index < 0) {
        printf("aucune sortie de forme %d x %d x %d\n", grid, grid, channels);
        return false;
    }
    used[index] = true;
    *data = g_runner.output(index)->data.int8;
    for (int o = 0; o < model::kNumOutputs; ++o) {
        const model::TensorInfo& t = model::kOutputs[o];
        if (t.c == channels && t.h == grid && t.w == grid) {
            *scale = t.scale;
            *zero_point = t.zero_point;
            return true;
        }
    }
    printf("model_io.hpp ne décrit aucune sortie de forme %d x %d x %d\n", grid, grid, channels);
    return false;
}

// levels[i] pour le pas P::kStrides[i] : les sorties sont appariées par leur forme, pas par leur ordre.
bool map_outputs(yolov10::Level* levels) {
    bool used[16] = {};
    for (int i = 0; i < kLevels; ++i) {
        yolov10::Level& l = levels[i];
        l.stride = P::kStrides[i];
        l.height = l.width = kImg / l.stride;
        if (!find_tensor(l.height, yolov10::kBoxChannels, used, &l.box, &l.box_scale, &l.box_zero_point) ||
            !find_tensor(l.height, kClasses, used, &l.cls, &l.cls_scale, &l.cls_zero_point)) {
            return false;
        }
    }
    return true;
}

int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Images par seconde et temps de chaque étape, sur les deux premières lignes du LCD.
void draw_stats(float fps) {
    const display::Framebuffer fb = board::framebuffer();
    // Texte opaque, sans effacer la bande d'abord : le tampon est celui que l'écran balaie, une bande effacée
    // puis redessinée à chaque image scintille.
    const display::Pixel bg = display::rgb565(16, 16, 16);
    char text[48];
    snprintf(text, sizeof text, "%5.1f FPS  NPU %3lu ms  %-4s", static_cast<double>(fps),
             static_cast<unsigned long>(g_stats.npu_ms), ALIF_SUBSYSTEM_NAME);
    display::draw_text(fb, 8, 4, text, 2, display::rgb565(255, 255, 255), bg);
    snprintf(text, sizeof text, "CAM %3lu PRE %2lu DEC %lu.%lu ms  ", static_cast<unsigned long>(g_stats.capture_ms),
             static_cast<unsigned long>(g_stats.preprocess_ms), static_cast<unsigned long>(g_stats.decode_us / 1000),
             static_cast<unsigned long>(g_stats.decode_us / 100 % 10));
    display::draw_text(fb, 8, 4 + display::text_height(2), text, 2, display::rgb565(180, 180, 180), bg);
}

// L'image vue par le modèle, puis une boîte et un libellé par détection (REQ-021, REQ-022) : « classe score », ou
// « espèce score » quand `species` (une entrée par détection, class_id < 0 = pas classée) en donne une.
void draw_frame(const uint8_t* rgb, const yolov10::Detection* dets, int count, const Species* species = nullptr) {
    static const display::Pixel kColours[] = {display::rgb565(0, 220, 0), display::rgb565(255, 160, 0),
                                              display::rgb565(0, 160, 255)};
    const display::Framebuffer fb = board::framebuffer();
    const int x0 = (fb.width - kImg * kScale) / 2;
    const int y0 = 4 + 2 * display::text_height(2) + 4;  // sous les deux lignes de mesures
    display::blit_rgb888_scaled(fb, x0, y0, rgb, kImg, kImg, kScale, LCD_MIRROR);
    for (int i = 0; i < count; ++i) {
        const yolov10::Detection& d = dets[i];
#ifdef DUAL_PUBLISH
        // Imagette rejetée par le HE (classe nommée « fond », DUAL_REJET_MARGE) : ni boîte ni libellé
        if (species && species[i].class_id >= 0 && species[i].class_id < kDualSpeciesCount &&
            std::strcmp(kDualSpeciesNames[species[i].class_id], "fond") == 0) continue;
#endif
        // Le décodeur ne borne pas les boîtes à l'image : on le fait ici, pour l'affichage
        const int bx1 = clampi(static_cast<int>(d.x1), 0, kImg), bx2 = clampi(static_cast<int>(d.x2), 0, kImg);
        const int by1 = clampi(static_cast<int>(d.y1), 0, kImg), by2 = clampi(static_cast<int>(d.y2), 0, kImg);
        // Avec l'image en miroir, les bords gauche et droit s'échangent
        const int left = LCD_MIRROR ? display::mirror(bx2, kImg) : bx1;
        const int right = LCD_MIRROR ? display::mirror(bx1, kImg) : bx2;
        const int x1 = x0 + left * kScale, y1 = y0 + by1 * kScale;
        const int x2 = x0 + right * kScale, y2 = y0 + by2 * kScale;
        const display::Pixel colour = kColours[d.class_id % 3];
        display::draw_rect(fb, x1, y1, x2, y2, 3, colour);
        char label[40];
        snprintf(label, sizeof label, "%s %d%%", P::kClasses[d.class_id], static_cast<int>(d.score * 100.0f + 0.5f));
#ifdef DUAL_PUBLISH
        if (species && species[i].class_id >= 0) {
            const int sp = species[i].class_id;
            const char* name = sp < kDualSpeciesCount && kDualSpeciesNames[sp][0] ? kDualSpeciesNames[sp] : nullptr;
            if (name) snprintf(label, sizeof label, "%s %d%%", name, static_cast<int>(species[i].score * 100.0f + 0.5f));
            else snprintf(label, sizeof label, "#%d %d%%", sp, static_cast<int>(species[i].score * 100.0f + 0.5f));
        }
#endif
        // Libellé au-dessus de la boîte, ou juste dedans si elle touche le haut de l'image
        const int ty = y1 - display::text_height(1) >= y0 ? y1 - display::text_height(1) : y1 + 3;
        display::draw_text(fb, x1, ty, label, 1, display::rgb565(0, 0, 0), colour);
    }
}

#ifdef DUAL_DRAW_UNDER_NPU
// Affichage de l'image N-1 dans l'attente du NPU (cpp/pipeline_dual/npu_hook.c) : image courante `rgb` (inchangée
// pendant l'inférence) et g_chain, sans dépendance au résultat du NPU en cours.
const uint8_t* g_hook_rgb = nullptr;
float g_hook_fps = 0.0f;
uint32_t g_hook_draw_ms = 0;
void draw_under_npu() {
    const uint64_t a = board::cycles();
    draw_frame(g_hook_rgb, g_chain.dets, g_chain.detections > 0 ? g_chain.detections : 0, g_chain.species);
    draw_stats(g_hook_fps);
    g_hook_draw_ms = board::cycles_to_ms(board::cycles() - a);
}
#endif

#ifdef DUAL_DOUBLE_TAMPON
// Travail du tour N pendant que le NPU calcule l'image N. Ordre imposé (plan §4, I3) : d'abord la capture de l'image
// N+1 dans l'autre tampon, puis l'affichage de l'image N (tampon courant, jamais réécrit pendant ce tour).
void travail_sous_npu() {
    const uint64_t a = board::cycles();
#ifdef DUAL_CROP_SOUS_NPU
    // Recadrage différé : imagettes de l'image N-1 (tampon réécrit par la capture ci-dessous : N+1 dans le tampon de N-1)
    dual_crop_pending();
#endif
    dt_capturer_suivante();
    draw_under_npu();
    dt_fin_travail(a, dual_npu_fini() != 0);
}
#endif

}  // namespace

#ifdef DUAL_HP_DEFAUT
// Transition « Défaut → Démarrage après 2 s » : au lieu de `return 1`, le HP note la faute
// (g_dual.hp_faults, hp_fault_code), attend 2 s puis se réinitialise (SYSRESETREQ du cœur, cpp/pipeline_dual/dual_hp_boot.cpp).
extern "C" volatile uint32_t g_dual_inject_fault;   // essai : la J-Link y écrit un code d'erreur (0 = rien)
extern "C" void dual_hp_defaut_noter(uint32_t code);
extern "C" [[noreturn]] void dual_hp_defaut_reset();
namespace {
[[noreturn]] void hp_defaut(uint32_t code) {
    dual_hp_defaut_noter(code);
    const uint64_t t = board::cycles();
    const uint64_t attente = static_cast<uint64_t>(board::core_clock_hz()) * 2u;   // 2 s
    while (board::cycles() - t < attente) {}
    dual_hp_defaut_reset();
}
}  // namespace
#define HP_FAIL(code) hp_defaut(code)
#else
#define HP_FAIL(code) return 1
#endif

#ifdef DUAL_DRAW_UNDER_NPU
extern "C" void (*volatile g_dual_npu_work)(void);
extern "C" volatile uint32_t g_dual_npu_skip;
#endif

int main() {
    if (!board::init()) {
        printf("board init failed\n");
        HP_FAIL(1);
    }
#if defined(DETECTOR_ARENA_SRAM8) || defined(DETECTOR_RAW_SRAM8)
    // (DETECTOR_RAW_SRAM8 : trame caméra brute en SRAM8, qualite640.ld) SRAM8 est hors tension et hors MPU avec le SDK : à faire avant la première écriture dans l'arène.
    const uint32_t err_sram = extended_sram::power_on(PD_DBSS_MASK);
    const int mpu_sram = extended_sram::map_in_mpu();
    printf("SRAM8 : power_on 0x%x, MPU %d\n", static_cast<unsigned>(err_sram), mpu_sram);
    if (err_sram != 0 || mpu_sram < 0) HP_FAIL(2);
#endif
    printf("\nDétecteur YOLOv10 sur %s (coeur %s, %s), entrée %dx%dx3, modèle de %" PRIu32 " octets\n",
           board::name(), ALIF_SUBSYSTEM_NAME, model::kAccelerator, kImg, kImg, g_model_data_len);

    g_lut.init(model::kInputPixelScale, model::kInputZeroPoint);

    if (!g_runner.init(g_model_data, board::arena(), board::arena_size())) {
        printf("model init failed\n");
        HP_FAIL(3);
    }
    g_stats.arena_used = static_cast<uint32_t>(g_runner.arena_used_bytes());
    printf("Arène TFLM : %u / %u octets occupés\n", static_cast<unsigned>(g_stats.arena_used),
           static_cast<unsigned>(board::arena_size()));

    TfLiteTensor* input = g_runner.input();
    if (input->type != kTfLiteInt8 || input->bytes != static_cast<size_t>(kImg * kImg * 3)) {
        printf("entrée inattendue : type %d, %u octets\n", input->type, static_cast<unsigned>(input->bytes));
        HP_FAIL(4);
    }
    yolov10::Level levels[kLevels];
    if (!map_outputs(levels)) HP_FAIL(5);

    display::fill(board::framebuffer(), display::rgb565(16, 16, 16));
    if (!board::lcd_init()) printf("LCD init failed, continuing without display\n");
    if (!board::camera_init(kImg, kImg)) HP_FAIL(6);

    const yolov10::Config cfg{kClasses, P::kConfThreshold, P::kClsLogitFloor, P::kNmsIou, DETECTION_MAX_DET};
    printf("Décodeur : seuil %.2f, fusion IoU %.2f, plancher %.1f, %d détections au plus\n",
           static_cast<double>(cfg.conf_threshold), static_cast<double>(cfg.nms_iou),
           static_cast<double>(cfg.cls_logit_floor), cfg.max_det);

    uint64_t last_frame_cycles = board::cycles();
    float fps = 0.0f;
    if (!board::camera_start()) HP_FAIL(7);
    for (uint32_t frame = 0;; ++frame) {
        // Attendre l'image lancée au tour précédent, puis lancer aussitôt la suivante : le capteur expose pendant
        // que celle-ci est traitée.
        const uint64_t tc = board::cycles();
#ifdef DUAL_HP_DEFAUT
        if (g_dual_inject_fault != 0) HP_FAIL(static_cast<uint32_t>(g_dual_inject_fault));   // essai : la J-Link écrit un code
#endif
#ifdef DUAL_DOUBLE_TAMPON
        // Image N, redimensionnée pendant le NPU du tour précédent (capture synchrone au premier tour)
        bool fatal = false;
        uint8_t* rgb = dt_image_courante(&fatal);
        if (fatal) HP_FAIL(8);
        if (!rgb) {
            printf("capture en échec\n");
            continue;
        }
#else
        uint32_t frame_bytes = 0;
        uint8_t* rgb = board::camera_wait(&frame_bytes);
        const bool frame_ok = rgb && frame_bytes == static_cast<uint32_t>(kImg * kImg * 3);
        if (!board::camera_start()) HP_FAIL(7);
        if (!frame_ok) {
            printf("capture en échec (%" PRIu32 " octets)\n", frame_bytes);
            continue;
        }
#endif

#ifdef DUAL_SELFTEST_FEED
        // Variante de mesure (cpp/pipeline_dual/, DUAL_SELFTEST_FEED) : la capture est remplacée par l'image embarquée
        if (g_dual_feed_image_len == static_cast<uint32_t>(kImg * kImg * 3)) {
            std::memcpy(rgb, g_dual_feed_image, g_dual_feed_image_len);
        }
#endif
#ifdef DUAL_PUBLISH
        // Réponses du HE déjà prêtes ; en rejeu (g_dual_drain), toutes celles de l'image précédente : g_chain est alors
        // complet quand la J-Link s'arrête dans dual_run_chain
        dual_poll();
        if (g_dual_drain) dual_drain();
        // Point d'arrêt du rejeu (scripts/board/replay_chain.py) : R0 = image, R2 = résultat, comme run_chain
        dual_run_chain(rgb, nullptr, &g_chain);
#endif
        const uint64_t t0 = board::cycles();
        if (CAMERA_FLIP_VERTICAL) image::flip_vertical(rgb, kImg, kImg, 3);
#ifdef DUAL_FAST_PREPROCESS
        dualpre::rgb888_to_codes_mve(rgb, kImg * kImg * 3, g_lut.table, input->data.int8);
#else
        image::rgb888_to_codes(rgb, kImg * kImg, g_lut, input->data.int8);
#endif
        const uint64_t t1 = board::cycles();
#ifdef DUAL_DRAW_UNDER_NPU
        g_hook_rgb = rgb;
        g_hook_fps = fps;
        g_dual_npu_skip = 1;  // la réservation du pilote prend d'abord le sémaphore, avant le lancement
#ifdef DUAL_DOUBLE_TAMPON
        g_dual_npu_work = travail_sous_npu;
#else
        g_dual_npu_work = draw_under_npu;
#endif
#endif
        if (!g_runner.invoke()) {
            printf("inférence en échec\n");
            HP_FAIL(9);
        }
        const uint64_t t2 = board::cycles();
        map_outputs(levels);  // les pointeurs de données peuvent changer d'une inférence à l'autre
        const int count = yolov10::decode(levels, kLevels, cfg, g_candidates, kMaxCandidates, g_detections,
                                          DETECTION_MAX_DET);
        const uint64_t t3 = board::cycles();
#ifdef DUAL_PUBLISH
        // Bi-cœur (cpp/pipeline_dual/) : les animaux partent au HE, qui rend les espèces dans g_chain
        {
            static int animal = -1;
            for (int i = 0; animal < 0 && i < kClasses; ++i) {
                if (strcmp(P::kClasses[i], "animal") == 0) animal = i;
            }
            const uint32_t clk = board::core_clock_hz();
            dual_publish(rgb, kImg, g_detections, count > 0 ? count : 0, animal, frame,
                         static_cast<uint32_t>((t1 - t0) * 1000000u / clk), static_cast<uint32_t>((t2 - t1) * 1000000u / clk),
                         static_cast<uint32_t>((t3 - t2) * 1000000u / clk));
        }
#endif

#ifdef DUAL_DRAW_UNDER_NPU
        // Déjà dessiné dans l'attente du NPU
#elif defined(DUAL_PUBLISH)
        // Décalage assumé d'un tour (pipelining T8) : on affiche sur l'image courante les boîtes ET les espèces de la
        // dernière image terminée par le HE, g_chain (image N-1 en régime établi), cohérentes entre elles. Les boîtes
        // de l'image courante n'ont pas encore d'espèce. Tant qu'aucune espèce n'est revenue, g_chain ne porte que des
        // boîtes (species[i].class_id = -1) : seule la boîte est dessinée. Aucune mémoire de plus : g_chain existe déjà.
        draw_frame(rgb, g_chain.dets, g_chain.detections > 0 ? g_chain.detections : 0, g_chain.species);
#else
        draw_frame(rgb, g_detections, count > 0 ? count : 0);
#endif
        const uint64_t t4 = board::cycles();

        // Cadence du tour complet, capture comprise, lissée sur quelques images
        const float instant_fps = static_cast<float>(board::core_clock_hz()) / static_cast<float>(t4 - last_frame_cycles);
        g_stats.loop_ms = board::cycles_to_ms(t4 - last_frame_cycles);
        last_frame_cycles = t4;
        fps = fps > 0.0f ? 0.8f * fps + 0.2f * instant_fps : instant_fps;
        g_stats.frame = frame;
        g_stats.capture_ms = board::cycles_to_ms(t0 - tc);
        g_stats.preprocess_ms = board::cycles_to_ms(t1 - t0);
        g_stats.npu_ms = board::cycles_to_ms(t2 - t1);
        g_stats.decode_us = static_cast<uint32_t>((t3 - t2) * 1000000u / board::core_clock_hz());
#ifdef DUAL_DRAW_UNDER_NPU
        g_stats.draw_ms = g_hook_draw_ms;
#else
        g_stats.draw_ms = board::cycles_to_ms(t4 - t3);
#endif
        g_stats.fps_x10 = static_cast<uint32_t>(fps * 10.0f);
        g_stats.detections = count;
#ifndef DUAL_DRAW_UNDER_NPU
        draw_stats(fps);
#endif

        // À 115 200 bauds, la console coûte environ 1 ms pour 12 caractères : une image sur 16 seulement
        if (frame % 16 != 0) continue;
        printf("image %" PRIu32 " : %.1f img/s, caméra %" PRIu32 " ms, prétraitement %" PRIu32 " ms, NPU %" PRIu32
               " ms, décodage %" PRIu32 " us, affichage %" PRIu32 " ms, %d détection(s)",
               frame, static_cast<double>(fps), g_stats.capture_ms, g_stats.preprocess_ms, g_stats.npu_ms,
               g_stats.decode_us, g_stats.draw_ms, count);
#ifdef DUAL_PUBLISH
        // Bi-cœur (REQ-023), sur la même ligne : classification HE (dernière image terminée), aller-retour HP-HE,
        // latence de bout en bout, attentes du HP
        printf(", HE %" PRIu32 " us, rtt %" PRIu32 " us, e2e %" PRIu32 " us, stalls %" PRIu32, g_chain.classify_us,
               g_dual.rtt_us, g_dual.e2e_us, g_dual.hp_stalls);
#endif
        printf("\n");
        for (int i = 0; i < count; ++i) {
            const yolov10::Detection& d = g_detections[i];
            printf("  %-8s %3d%%  [%4d, %4d, %4d, %4d]\n", P::kClasses[d.class_id],
                   static_cast<int>(d.score * 100.0f + 0.5f), static_cast<int>(d.x1), static_cast<int>(d.y1),
                   static_cast<int>(d.x2), static_cast<int>(d.y2));
        }
    }
}
