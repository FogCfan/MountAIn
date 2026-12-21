// Chaîne complète sur un cœur de l'Alif Ensemble E7 : caméra -> détecteur (MDv6-YOLOv10-c sur l'Ethos-U) ->
// décodage sur le M55 -> pour chaque animal retenu : recadrage de l'imagette -> classifieur (MobileNetV2 sur
// l'Ethos-U) -> espèce ; boîtes et noms d'espèces sur le LCD, temps sur la console
// (cf. REQ-007 à REQ-015, REQ-021 à REQ-023).
//
// Les deux modèles tournent ici sur le même cœur, l'un après l'autre : le SDK du porteur ne flashe qu'une image à
// la fois, et la répartition HP + HE (REQ-024 à REQ-026) demande un découpage de la mémoire et
// une synchronisation qui restent à faire. Les imagettes sont traitées une par
// une, dans un seul tampon : la SRAM ne dépend pas du nombre d'animaux.
//
// La plateforme, la caméra et le LCD viennent du SDK du porteur (board::, image::, display::). model_io.hpp décrit
// le détecteur (espace de noms model), classifier_model_io.hpp le classifieur (classifier_model) : voir
// CMakeLists.txt. Le décodage est celui de cpp/yolov10_decode/, le recadrage celui de cpp/crop/, tous deux comparés
// sur hôte à leur référence Python.
//
// Avec PIPELINE_SELFTEST, la chaîne traite d'abord une image embarquée dans le firmware, et garde le résultat dans
// g_selftest : scripts/board/selftest_chain.py le relit par la J-Link et le compare à la référence de l'hôte.
//
// Avec PIPELINE_VOTE, l'espèce affichée est votée sur plusieurs images (cpp/vote/) : les boîtes d'images successives
// sont appariées en pistes, chaque piste cumule les codes du classifieur. Le vote est gardé dans g_vote, à part :
// g_chain reste le résultat de l'image seule, celui que relisent l'essai au démarrage et le rejeu d'images.
//
// Avec PIPELINE_FLIP, chaque imagette est classée deux fois, telle quelle puis retournée gauche-droite, et ses codes
// sont la demi-somme des deux sorties (mountain.chain.codes_avec_miroir) : le classifieur se trompe moins, pour
// deux inférences par animal.
//
// Avec PIPELINE_PROBE en plus, le firmware s'arrête après cet essai et laisse dans l'arène toutes les sorties du
// détecteur, décrites par g_probe : pour un détecteur exporté avec des sondes (sdk_eval_detector.py --taps),
// scripts/board/probe_npu.py les compare une à une au modèle de référence TOSA.

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "board.hpp"
#include "classifier_model_io.hpp"
#include "crop.hpp"
#include "display_draw.hpp"
#include "image_convert.hpp"
#include "model_io.hpp"
#include "tflm_model.hpp"
#ifdef PIPELINE_VOTE
#include "vote.hpp"
#endif
#include "yolov10_decode.hpp"

#ifndef DETECTION_MAX_DET
#define DETECTION_MAX_DET 5
#endif
#ifndef CLASSIFIER_ARENA
#define CLASSIFIER_ARENA 0x00080000
#endif
#ifndef LCD_MIRROR
#define LCD_MIRROR 0
#endif
#ifndef CAMERA_FLIP_VERTICAL
#define CAMERA_FLIP_VERTICAL 0
#endif

namespace {

namespace D = model::params;              // détecteur
namespace C = classifier_model::params;   // classifieur

constexpr int kImg = model::kInputWidth;
constexpr int kPatch = classifier_model::kInputWidth;
constexpr int kLevels = D::kStridesCount;
constexpr int kClasses = D::kClassesCount;
constexpr int kSpecies = C::kClassesCount;
constexpr int kMaxCandidates = 64;   // candidats gardés avant la fusion des boîtes
// Codes de sortie du classifieur gardés par imagette, pour le contrôle : un par espèce, dix aujourd'hui.
// scripts/board/selftest_chain.py reconnaît 8 et 16 (LOGITS_POSSIBLES) : y ajouter toute autre valeur.
constexpr int kLogitsKept = 16;
constexpr size_t kClassifierArena = CLASSIFIER_ARENA;
static_assert(model::kInputHeight == kImg && model::kInputChannels == 3, "le détecteur prend une image RGB carrée");
static_assert(classifier_model::kInputHeight == kPatch && classifier_model::kInputChannels == 3,
              "le classifieur prend une imagette RGB carrée");
#ifdef PIPELINE_PROBE
static_assert(model::kNumOutputs >= 2 * kLevels, "une sortie de boîtes et une sortie de classes par échelle");
#else
static_assert(model::kNumOutputs == 2 * kLevels, "une sortie de boîtes et une sortie de classes par échelle");
#endif
static_assert(D::kDflBins == yolov10::kDflBins, "le décodeur est écrit pour 16 intervalles DFL");
static_assert(kClasses != yolov10::kBoxChannels, "sorties de boîtes et de classes indiscernables par leur forme");
static_assert(classifier_model::kNumOutputs == 1 && classifier_model::kOutputs[0].c == kSpecies,
              "le classifieur a une sortie d'un logit par espèce");
static_assert(kClassifierArena % 16 == 0, "l'arène du classifieur doit rester alignée sur 16 octets");
static_assert(kSpecies <= kLogitsKept, "plus d'espèces que de codes gardés par détection : agrandir kLogitsKept");

TflmModel g_detector, g_classifier;
image::QuantLut g_detector_lut, g_classifier_lut;
yolov10::Detection g_candidates[kMaxCandidates];
uint8_t g_patch[kPatch * kPatch * 3];   // l'imagette en cours, RGB888 : une seule à la fois
int g_animal_class = -1;                // indice de la classe « animal » du détecteur

}  // namespace

// Espèce attribuée à une détection ; class_id vaut -1 si elle n'a pas été classée (ce n'est pas un animal, ou
// sa boîte est vide).
struct Species {
    int32_t class_id;
    float score;
};

#ifdef PIPELINE_FLIP
// Repère du mode miroir : scripts/board/selftest_chain.py cherche ce symbole pour comparer le firmware à une
// référence calculée de la même façon (sdk_eval_chain.py --miroir). Volatile : lu au démarrage, il reste dans
// le binaire.
extern "C" volatile int32_t g_classifier_flip;
volatile int32_t g_classifier_flip = 1;
#endif

// Résultat de la chaîne sur une image. Tous les champs font 4 octets, ou un multiple : la structure se relit
// telle quelle par la J-Link (scripts/board/selftest_chain.py en suit l'ordre).
struct ChainResult {
    int32_t detections;       // détections retenues, ou code d'erreur négatif de yolov10::decode
    int32_t classified;       // animaux passés au classifieur
    uint32_t preprocess_us;   // RGB -> codes int8 du détecteur
    uint32_t detect_us;       // Invoke() du détecteur
    uint32_t decode_us;       // décodage sur le M55
    uint32_t crop_us;         // recadrages et codes int8 du classifieur, somme sur les animaux
    uint32_t classify_us;     // Invoke() du classifieur et choix de l'espèce, somme sur les animaux
    yolov10::Detection dets[DETECTION_MAX_DET];
    Species species[DETECTION_MAX_DET];
    crop::Rect rects[DETECTION_MAX_DET];             // carré recadré dans l'image, par détection classée
    uint32_t patch_hash[DETECTION_MAX_DET];          // FNV-1a des octets de l'imagette
    int8_t logits[DETECTION_MAX_DET][kLogitsKept];   // premiers codes int8 de la sortie du classifieur
};

// Mesures de la boucle caméra, lisibles avec un débogueur (docs/GUIDE_CARTE.md §6).
struct Stats {
    volatile uint32_t frame;
    volatile uint32_t capture_ms;        // board::camera_wait : attente de l'image et conversion du HAL
    volatile uint32_t draw_ms;           // mise à jour de l'image affichée
    volatile uint32_t loop_ms;           // tour complet
    volatile uint32_t fps_x10;
    volatile uint32_t detector_arena;    // octets de l'arène TFLM occupés par le détecteur
    volatile uint32_t classifier_arena;  // et par le classifieur
};
extern "C" Stats g_stats;
extern "C" ChainResult g_chain;   // la dernière image de la caméra
Stats g_stats;
ChainResult g_chain;

#ifdef PIPELINE_VOTE
#ifndef VOTE_KEEP
#define VOTE_KEEP 192   // facteur d'oubli du cumul, en 1/256
#endif
#ifndef VOTE_MIN_MARGIN
#define VOTE_MIN_MARGIN 0   // écart moyen (codes int8) sous lequel l'espèce n'est pas affichée ; 0 : toujours
#endif
static_assert(kSpecies <= vote::kMaxClasses, "plus d'espèces que le vote n'en cumule");
// Vote de la dernière image, par détection de g_chain. Tous les champs font 4 octets (lecture par la J-Link).
struct VoteResult {
    int32_t frames;                        // images passées par le vote
    int32_t species[DETECTION_MAX_DET];    // espèce votée, -1 si la détection n'a pas été classée
    int32_t margin[DETECTION_MAX_DET];     // écart moyen entre les deux premières espèces, en codes int8
    int32_t weight[DETECTION_MAX_DET];     // poids de la piste, 256 par image avant oubli
    int32_t track[DETECTION_MAX_DET];      // piste de la détection, -1 sans piste
};
extern "C" VoteResult g_vote;
VoteResult g_vote;
vote::State g_tracks;
#endif

#ifdef PIPELINE_SELFTEST
namespace {
constexpr int outputs_bytes(int level = 0) {
    return level == kLevels ? 0
                            : (kImg / D::kStrides[level]) * (kImg / D::kStrides[level]) *
                                      (yolov10::kBoxChannels + kClasses) + outputs_bytes(level + 1);
}
constexpr uint32_t kSelfTestDone = 0x5E1F7E57u;
}  // namespace

struct SelfTest {
    uint32_t magic;          // kSelfTestDone une fois le résultat écrit
    uint32_t outputs_bytes;  // taille de g_selftest_outputs
    ChainResult result;
};
extern "C" const uint8_t g_selftest_image[];   // kImg x kImg pixels RGB888, cf. CMakeLists.txt
extern "C" const uint32_t g_selftest_image_len;
extern "C" SelfTest g_selftest;
// Sorties int8 brutes du détecteur sur l'image d'essai, par échelle : boîtes puis classes, en NHWC.
extern "C" int8_t g_selftest_outputs[outputs_bytes()];
SelfTest g_selftest;
int8_t g_selftest_outputs[outputs_bytes()];
#endif

#ifdef PIPELINE_PROBE
#ifndef PIPELINE_SELFTEST
#error "PIPELINE_PROBE demande une image d'essai (PIPELINE_SELFTEST_IMAGE)"
#endif
// Toutes les sorties du détecteur après l'essai, là où TFLM les a laissées. Lue telle quelle par la J-Link
// (scripts/board/probe_npu.py en suit l'ordre).
constexpr int kProbeMax = 32;
constexpr uint32_t kProbeDone = 0x50B0BE5Du;
struct ProbeTensor {
    const int8_t* data;
    int32_t height, width, channels;
};
struct Probe {
    uint32_t magic;   // kProbeDone une fois la table remplie
    int32_t count;
    ProbeTensor tensors[kProbeMax];
};
extern "C" Probe g_probe;
Probe g_probe;
#endif

namespace {

uint32_t to_us(uint64_t cycles) { return static_cast<uint32_t>(cycles * 1000000u / board::core_clock_hz()); }

uint32_t fnv1a(const uint8_t* bytes, size_t count) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < count; ++i) hash = (hash ^ bytes[i]) * 16777619u;
    return hash;
}

// Sortie du détecteur de forme (1, grille, grille, canaux), et sa quantification d'après l'export.
bool find_tensor(int grid, int channels, bool* used, const int8_t** data, float* scale, int* zero_point) {
    const TfLiteTensor* tensor = g_detector.find_output(grid, grid, channels, used);
    if (!tensor) {
        printf("aucune sortie de forme %d x %d x %d\n", grid, grid, channels);
        return false;
    }
    *data = tensor->data.int8;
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

constexpr int kMaxOutputs = 32;   // sorties du détecteur, sondes comprises

// levels[i] pour le pas D::kStrides[i] : les sorties sont appariées par leur forme, pas par leur ordre.
bool map_outputs(yolov10::Level* levels) {
    bool used[kMaxOutputs] = {};
    if (g_detector.output_count() > kMaxOutputs) {
        printf("%d sorties, %d au plus\n", g_detector.output_count(), kMaxOutputs);
        return false;
    }
    for (int i = 0; i < kLevels; ++i) {
        yolov10::Level& l = levels[i];
        l.stride = D::kStrides[i];
        l.height = l.width = kImg / l.stride;
        if (!find_tensor(l.height, yolov10::kBoxChannels, used, &l.box, &l.box_scale, &l.box_zero_point) ||
            !find_tensor(l.height, kClasses, used, &l.cls, &l.cls_scale, &l.cls_zero_point)) {
            return false;
        }
    }
    return true;
}

// Espèce la plus probable et sa probabilité : softmax des logits déquantifiés. Le zéro de la quantification
// décale tous les logits de la même valeur, il ne change ni l'ordre ni le softmax.
Species best_species(const int8_t* codes, float scale) {
    int best = 0;
    for (int i = 1; i < kSpecies; ++i) {
        if (codes[i] > codes[best]) best = i;   // à égalité, la première
    }
    float sum = 0.0f;
    for (int i = 0; i < kSpecies; ++i) sum += expf(static_cast<float>(codes[i] - codes[best]) * scale);
    return {best, 1.0f / sum};
}

#ifdef PIPELINE_FLIP
// Codes int8 de l'imagette RGB888 `rgb` (kPatch x kPatch) retournée gauche-droite : la même table que
// image::rgb888_to_codes, lue en sens inverse sur chaque ligne. On repart de l'imagette et non de l'entrée du
// classifieur : après Invoke(), TFLM a pu réutiliser la mémoire de l'entrée pour ses tenseurs intermédiaires.
void mirrored_patch_codes(const uint8_t* rgb, const image::QuantLut& lut, int8_t* codes) {
    for (int y = 0; y < kPatch; ++y) {
        const uint8_t* row = rgb + y * kPatch * 3;
        int8_t* out = codes + y * kPatch * 3;
        for (int x = 0; x < kPatch; ++x) {
            const uint8_t* pixel = row + 3 * (kPatch - 1 - x);
            for (int c = 0; c < 3; ++c) out[3 * x + c] = lut.table[pixel[c]];
        }
    }
}
#endif

// Toute la chaîne sur une image RGB888 de kImg x kImg pixels. Renvoie false si une inférence échoue.
bool run_chain(const uint8_t* rgb, const yolov10::Config& cfg, ChainResult* r) {
    const uint64_t t0 = board::cycles();
    image::rgb888_to_codes(rgb, kImg * kImg, g_detector_lut, g_detector.input()->data.int8);
    const uint64_t t1 = board::cycles();
    if (!g_detector.invoke()) {
        printf("détecteur : inférence en échec\n");
        return false;
    }
    const uint64_t t2 = board::cycles();
    yolov10::Level levels[kLevels];
    if (!map_outputs(levels)) return false;   // les pointeurs de données peuvent changer d'une inférence à l'autre
    r->detections = yolov10::decode(levels, kLevels, cfg, g_candidates, kMaxCandidates, r->dets, DETECTION_MAX_DET);
    const uint64_t t3 = board::cycles();
    r->preprocess_us = to_us(t1 - t0);
    r->detect_us = to_us(t2 - t1);
    r->decode_us = to_us(t3 - t2);

    // Classification, une imagette après l'autre (REQ-013 à REQ-015). Sans animal retenu, la chaîne s'arrête
    // ici : c'est le cas le plus fréquent sur le terrain.
    uint64_t crop_cycles = 0, classify_cycles = 0;
    r->classified = 0;
    TfLiteTensor* input = g_classifier.input();
    for (int i = 0; i < DETECTION_MAX_DET; ++i) {
        r->species[i] = {-1, 0.0f};
        r->rects[i] = {0, 0, 0, 0};
        r->patch_hash[i] = 0;
        memset(r->logits[i], 0, sizeof r->logits[i]);
        if (i >= r->detections) continue;
        const yolov10::Detection& d = r->dets[i];
        if (d.class_id != g_animal_class) continue;
        const uint64_t c0 = board::cycles();
        if (!crop::crop_rgb888(rgb, kImg, kImg, d.x1, d.y1, d.x2, d.y2, C::kCropMargin, g_patch, kPatch, &r->rects[i])) {
            continue;
        }
        image::rgb888_to_codes(g_patch, kPatch * kPatch, g_classifier_lut, input->data.int8);
        const uint64_t c1 = board::cycles();
        if (!g_classifier.invoke()) {
            printf("classifieur : inférence en échec\n");
            return false;
        }
        const int8_t* codes = g_classifier.output(0)->data.int8;
#ifdef PIPELINE_FLIP
        // Puis l'imagette en miroir ; (a + b) >> 1 est un décalage arithmétique, comme dans la référence Python
        int8_t first[kSpecies], averaged[kSpecies];
        memcpy(first, codes, sizeof first);
        mirrored_patch_codes(g_patch, g_classifier_lut, input->data.int8);
        if (!g_classifier.invoke()) {
            printf("classifieur : inférence en échec (miroir)\n");
            return false;
        }
        codes = g_classifier.output(0)->data.int8;
        for (int k = 0; k < kSpecies; ++k) averaged[k] = static_cast<int8_t>((first[k] + codes[k]) >> 1);
        codes = averaged;
#endif
        r->species[i] = best_species(codes, classifier_model::kOutputs[0].scale);
        const uint64_t c2 = board::cycles();
        crop_cycles += c1 - c0;
        classify_cycles += c2 - c1;
        // Hors mesure : de quoi comparer cette imagette et cette sortie à la référence de l'hôte
        r->patch_hash[i] = fnv1a(g_patch, sizeof g_patch);
        memcpy(r->logits[i], codes, kSpecies < kLogitsKept ? kSpecies : kLogitsKept);
        ++r->classified;
    }
    r->crop_us = to_us(crop_cycles);
    r->classify_us = to_us(classify_cycles);
    return true;
}

#ifdef PIPELINE_VOTE
// Fait voter les détections classées de l'image `r` avec celles des images précédentes. Une image sans animal
// passe aussi par ici : les pistes vieillissent.
void cast_votes(const ChainResult& r, VoteResult* v) {
    vote::Detection detections[DETECTION_MAX_DET];
    vote::Vote votes[DETECTION_MAX_DET];
    int index[DETECTION_MAX_DET];
    int count = 0;
    for (int i = 0; i < DETECTION_MAX_DET; ++i) {
        v->species[i] = v->track[i] = -1;
        v->margin[i] = v->weight[i] = 0;
        if (i >= r.detections || r.species[i].class_id < 0) continue;
        const yolov10::Detection& d = r.dets[i];
        detections[count] = {{d.x1, d.y1, d.x2, d.y2}, r.logits[i]};
        index[count++] = i;
    }
    vote::Config config;
    config.keep = VOTE_KEEP;
    vote::update(&g_tracks, config, detections, count, kSpecies, votes);
    for (int k = 0; k < count; ++k) {
        v->species[index[k]] = votes[k].species;
        v->margin[index[k]] = votes[k].margin;
        v->weight[index[k]] = votes[k].weight;
        v->track[index[k]] = votes[k].track;
    }
    ++v->frames;
}
#endif

void print_result(const ChainResult& r) {
    for (int i = 0; i < r.detections; ++i) {
        const yolov10::Detection& d = r.dets[i];
        printf("  %-8s %3d%%  [%4d, %4d, %4d, %4d]", D::kClasses[d.class_id], static_cast<int>(d.score * 100.0f + 0.5f),
               static_cast<int>(d.x1), static_cast<int>(d.y1), static_cast<int>(d.x2), static_cast<int>(d.y2));
        if (r.species[i].class_id >= 0) {
            printf("  -> %s %d%%", C::kClasses[r.species[i].class_id],
                   static_cast<int>(r.species[i].score * 100.0f + 0.5f));
        }
        printf("\n");
    }
}

int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

constexpr int kStatsLines = 3;
constexpr int kTextScale = 2;
const display::Pixel kBackground = display::rgb565(16, 16, 16);

// Cadence et temps de chaque étape, sur les premières lignes du LCD.
void draw_stats(float fps, const ChainResult& r) {
    const display::Framebuffer fb = board::framebuffer();
    // Texte opaque, sans effacer la bande d'abord : le tampon est celui que l'écran balaie, une bande effacée
    // puis redessinée à chaque image scintille.
    const int line = display::text_height(kTextScale);
    char text[48];
    snprintf(text, sizeof text, "%5.1f FPS  DET %3lu ms  %-4s", static_cast<double>(fps),
             static_cast<unsigned long>(r.detect_us / 1000), ALIF_SUBSYSTEM_NAME);
    display::draw_text(fb, 8, 4, text, kTextScale, display::rgb565(255, 255, 255), kBackground);
    snprintf(text, sizeof text, "CAM %3lu PRE %2lu DEC %lu.%lu ms  ", static_cast<unsigned long>(g_stats.capture_ms),
             static_cast<unsigned long>(r.preprocess_us / 1000), static_cast<unsigned long>(r.decode_us / 1000),
             static_cast<unsigned long>(r.decode_us / 100 % 10));
    display::draw_text(fb, 8, 4 + line, text, kTextScale, display::rgb565(180, 180, 180), kBackground);
    snprintf(text, sizeof text, "CLS %ld x  CROP %lu.%lu NPU %lu.%lu ms  ", static_cast<long>(r.classified),
             static_cast<unsigned long>(r.crop_us / 1000), static_cast<unsigned long>(r.crop_us / 100 % 10),
             static_cast<unsigned long>(r.classify_us / 1000), static_cast<unsigned long>(r.classify_us / 100 % 10));
    display::draw_text(fb, 8, 4 + 2 * line, text, kTextScale, display::rgb565(180, 180, 180), kBackground);
}

// L'image vue par le détecteur ; une boîte par détection, avec au-dessus le nom de l'espèce pour un animal, la
// classe du détecteur sinon (REQ-021, REQ-022) ; sous l'image, la liste des détections et la dernière imagette.
void draw_frame(const uint8_t* rgb, const ChainResult& r) {
    static const display::Pixel kColours[] = {display::rgb565(0, 220, 0), display::rgb565(255, 160, 0),
                                              display::rgb565(0, 160, 255)};
    const display::Framebuffer fb = board::framebuffer();
    const int x0 = (fb.width - kImg) / 2;
    const int y0 = 4 + kStatsLines * display::text_height(kTextScale) + 4;   // sous les lignes de mesures
    display::blit_rgb888_scaled(fb, x0, y0, rgb, kImg, kImg, 1, LCD_MIRROR);
    const int count = r.detections > 0 ? r.detections : 0;
    const int line = display::text_height(kTextScale) + 2;
    int y = y0 + kImg + 8;
    for (int i = 0; i < DETECTION_MAX_DET; ++i, y += line) {
        char text[40];
        if (i >= count) {
            // Ligne vide, pour effacer ce qu'une image précédente y a laissé
            snprintf(text, sizeof text, "%-28s", "");
            display::draw_text(fb, 8, y, text, kTextScale, kBackground, kBackground);
            continue;
        }
        const yolov10::Detection& d = r.dets[i];
        const bool known = r.species[i].class_id >= 0;
        const char* name = known ? C::kClasses[r.species[i].class_id] : D::kClasses[d.class_id];
        float score = known ? r.species[i].score : d.score;
#ifdef PIPELINE_VOTE
        // L'espèce votée sur les dernières images remplace celle de l'image seule (REQ-022) ; si le vote est trop
        // serré, l'animal reste sans nom
        if (known && g_vote.species[i] >= 0) {
            if (g_vote.margin[i] >= VOTE_MIN_MARGIN) {
                name = C::kClasses[g_vote.species[i]];
            } else {
                name = "animal ?";
                score = d.score;
            }
        }
#endif
        // Le décodeur ne borne pas les boîtes à l'image : on le fait ici, pour l'affichage
        const int bx1 = clampi(static_cast<int>(d.x1), 0, kImg), bx2 = clampi(static_cast<int>(d.x2), 0, kImg);
        const int by1 = clampi(static_cast<int>(d.y1), 0, kImg), by2 = clampi(static_cast<int>(d.y2), 0, kImg);
        // Avec l'image en miroir, les bords gauche et droit s'échangent
        const int left = LCD_MIRROR ? display::mirror(bx2, kImg) : bx1;
        const int right = LCD_MIRROR ? display::mirror(bx1, kImg) : bx2;
        const display::Pixel colour = kColours[d.class_id % 3];
        display::draw_rect(fb, x0 + left, y0 + by1, x0 + right, y0 + by2, 3, colour);
        snprintf(text, sizeof text, "%s %d%%", name, static_cast<int>(score * 100.0f + 0.5f));
        // Libellé au-dessus de la boîte, ou juste dedans si elle touche le haut de l'image
        const int ty = by1 - display::text_height(1) >= 0 ? by1 - display::text_height(1) : by1 + 3;
        display::draw_text(fb, x0 + left, y0 + ty, text, 1, display::rgb565(0, 0, 0), colour);
        snprintf(text, sizeof text, "%d %-12.12s %3d%% (%s %d%%)  ", i + 1, name, static_cast<int>(score * 100.0f + 0.5f),
                 D::kClasses[d.class_id], static_cast<int>(d.score * 100.0f + 0.5f));
        display::draw_text(fb, 8, y, text, kTextScale, colour, kBackground);
    }
    // La dernière imagette passée au classifieur, telle qu'il l'a reçue
    if (r.classified > 0) display::blit_rgb888_scaled(fb, x0, y + 8, g_patch, kPatch, kPatch, 1, LCD_MIRROR);
}

}  // namespace

int main() {
    if (!board::init()) {
        printf("board init failed\n");
        return 1;
    }
    printf("\nChaîne détecteur + classifieur sur %s (coeur %s, %s)\n", board::name(), ALIF_SUBSYSTEM_NAME,
           model::kAccelerator);
    printf("Détecteur : entrée %dx%dx3, %" PRIu32 " octets ; classifieur : entrée %dx%dx3, %d espèces, %" PRIu32
           " octets\n", kImg, kImg, g_model_data_len, kPatch, kPatch, kSpecies, g_classifier_model_data_len);
#ifdef PIPELINE_FLIP
    printf("Classifieur : chaque imagette aussi en miroir (PIPELINE_FLIP, repère %ld)\n",
           static_cast<long>(g_classifier_flip));
#endif

    for (int i = 0; i < kClasses; ++i) {
        if (strcmp(D::kClasses[i], "animal") == 0) g_animal_class = i;
    }
    if (g_animal_class < 0) {
        printf("le détecteur n'a pas de classe « animal »\n");
        return 1;
    }
    g_detector_lut.init(model::kInputPixelScale, model::kInputZeroPoint);
    g_classifier_lut.init(classifier_model::kInputPixelScale, classifier_model::kInputZeroPoint);

    // L'arène du SDK est partagée en deux : le classifieur en occupe la fin, le détecteur le reste
    if (board::arena_size() <= kClassifierArena) {
        printf("arène de %u octets, trop petite pour y réserver %u octets au classifieur\n",
               static_cast<unsigned>(board::arena_size()), static_cast<unsigned>(kClassifierArena));
        return 1;
    }
    const size_t detector_arena = board::arena_size() - kClassifierArena;
    if (!g_detector.init(g_model_data, board::arena(), detector_arena) ||
        !g_classifier.init(g_classifier_model_data, board::arena() + detector_arena, kClassifierArena)) {
        printf("model init failed\n");
        return 1;
    }
    g_stats.detector_arena = static_cast<uint32_t>(g_detector.arena_used_bytes());
    g_stats.classifier_arena = static_cast<uint32_t>(g_classifier.arena_used_bytes());
    printf("Arènes TFLM : détecteur %u / %u octets, classifieur %u / %u octets\n",
           static_cast<unsigned>(g_stats.detector_arena), static_cast<unsigned>(detector_arena),
           static_cast<unsigned>(g_stats.classifier_arena), static_cast<unsigned>(kClassifierArena));

    const TfLiteTensor* in_d = g_detector.input();
    const TfLiteTensor* in_c = g_classifier.input();
    const TfLiteTensor* out_c = g_classifier.output(0);
    if (in_d->type != kTfLiteInt8 || in_d->bytes != static_cast<size_t>(kImg * kImg * 3) ||
        in_c->type != kTfLiteInt8 || in_c->bytes != sizeof g_patch || g_classifier.output_count() != 1 ||
        out_c->type != kTfLiteInt8 || out_c->bytes != static_cast<size_t>(kSpecies)) {
        printf("tenseurs inattendus : détecteur %u octets en entrée, classifieur %u en entrée et %u en sortie\n",
               static_cast<unsigned>(in_d->bytes), static_cast<unsigned>(in_c->bytes),
               static_cast<unsigned>(out_c->bytes));
        return 1;
    }
    yolov10::Level levels[kLevels];
    if (!map_outputs(levels)) return 1;

    const yolov10::Config cfg{kClasses, D::kConfThreshold, D::kClsLogitFloor, D::kNmsIou, DETECTION_MAX_DET};
    printf("Décodeur : seuil %.2f, fusion IoU %.2f, plancher %.1f, %d détections au plus ; marge de recadrage %.2f\n",
           static_cast<double>(cfg.conf_threshold), static_cast<double>(cfg.nms_iou),
           static_cast<double>(cfg.cls_logit_floor), cfg.max_det, static_cast<double>(C::kCropMargin));

#ifdef PIPELINE_SELFTEST
    // Image d'essai embarquée : deux passes, on garde la seconde (caches chauds, comme en régime établi)
    if (g_selftest_image_len != static_cast<uint32_t>(kImg * kImg * 3)) {
        printf("image d'essai de %" PRIu32 " octets, attendu %d\n", g_selftest_image_len, kImg * kImg * 3);
        return 1;
    }
    for (int pass = 0; pass < 2; ++pass) {
        if (!run_chain(g_selftest_image, cfg, &g_selftest.result)) return 1;
    }
    if (!map_outputs(levels)) return 1;
    int8_t* copy = g_selftest_outputs;
    for (int i = 0; i < kLevels; ++i) {
        const size_t cells = static_cast<size_t>(levels[i].height) * static_cast<size_t>(levels[i].width);
        memcpy(copy, levels[i].box, cells * yolov10::kBoxChannels);
        copy += cells * yolov10::kBoxChannels;
        memcpy(copy, levels[i].cls, cells * kClasses);
        copy += cells * kClasses;
    }
    g_selftest.outputs_bytes = sizeof g_selftest_outputs;
    g_selftest.magic = kSelfTestDone;
    const ChainResult& s = g_selftest.result;
    printf("Image d'essai : %ld détection(s), %ld classée(s) ; détecteur %" PRIu32 " us, décodage %" PRIu32
           " us, recadrage %" PRIu32 " us, classifieur %" PRIu32 " us\n", static_cast<long>(s.detections),
           static_cast<long>(s.classified), s.detect_us, s.decode_us, s.crop_us, s.classify_us);
    print_result(s);
#endif
#ifdef PIPELINE_PROBE
    g_probe.count = 0;
    for (int i = 0; i < g_detector.output_count() && g_probe.count < kProbeMax; ++i) {
        const TfLiteTensor* t = g_detector.output(i);
        if (t->type != kTfLiteInt8 || t->dims->size != 4) continue;
        g_probe.tensors[g_probe.count++] = {t->data.int8, t->dims->data[1], t->dims->data[2], t->dims->data[3]};
    }
    g_probe.magic = kProbeDone;
    printf("Sondes : %ld sorties du détecteur laissées dans l'arène, arrêt (scripts/board/probe_npu.py)\n",
           static_cast<long>(g_probe.count));
    for (;;) {
    }
#endif

    display::fill(board::framebuffer(), kBackground);
    if (!board::lcd_init()) printf("LCD init failed, continuing without display\n");
    if (!board::camera_init(kImg, kImg)) return 1;

    uint64_t last_frame_cycles = board::cycles();
    float fps = 0.0f;
    if (!board::camera_start()) return 1;
    for (uint32_t frame = 0;; ++frame) {
        // Attendre l'image lancée au tour précédent, puis lancer aussitôt la suivante : le capteur expose pendant
        // que celle-ci est traitée.
        const uint64_t tc = board::cycles();
        uint32_t frame_bytes = 0;
        uint8_t* rgb = board::camera_wait(&frame_bytes);
        const bool frame_ok = rgb && frame_bytes == static_cast<uint32_t>(kImg * kImg * 3);
        if (!board::camera_start()) return 1;
        if (!frame_ok) {
            printf("capture en échec (%" PRIu32 " octets)\n", frame_bytes);
            continue;
        }
        const uint64_t t0 = board::cycles();
        if (CAMERA_FLIP_VERTICAL) image::flip_vertical(rgb, kImg, kImg, 3);
        if (!run_chain(rgb, cfg, &g_chain)) return 1;
#ifdef PIPELINE_VOTE
        cast_votes(g_chain, &g_vote);
#endif
        const uint64_t t1 = board::cycles();
        draw_frame(rgb, g_chain);
        const uint64_t t2 = board::cycles();

        // Cadence du tour complet, capture comprise, lissée sur quelques images
        const float instant_fps = static_cast<float>(board::core_clock_hz()) / static_cast<float>(t2 - last_frame_cycles);
        g_stats.loop_ms = board::cycles_to_ms(t2 - last_frame_cycles);
        last_frame_cycles = t2;
        fps = fps > 0.0f ? 0.8f * fps + 0.2f * instant_fps : instant_fps;
        g_stats.frame = frame;
        g_stats.capture_ms = board::cycles_to_ms(t0 - tc);
        g_stats.draw_ms = board::cycles_to_ms(t2 - t1);
        g_stats.fps_x10 = static_cast<uint32_t>(fps * 10.0f);
        draw_stats(fps, g_chain);

        // À 115 200 bauds, la console coûte environ 1 ms pour 12 caractères : une image sur 16 seulement
        if (frame % 16 != 0) continue;
        printf("image %" PRIu32 " : %.1f img/s, caméra %" PRIu32 " ms, détecteur %" PRIu32 " us, décodage %" PRIu32
               " us, %ld classée(s) : recadrage %" PRIu32 " us, classifieur %" PRIu32 " us, affichage %" PRIu32 " ms\n",
               frame, static_cast<double>(fps), g_stats.capture_ms, g_chain.detect_us, g_chain.decode_us,
               static_cast<long>(g_chain.classified), g_chain.crop_us, g_chain.classify_us, g_stats.draw_ms);
        print_result(g_chain);
    }
}
