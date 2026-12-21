// Firmware du M55-HE (tâches T1 et T6) : démarre la plateforme, charge le classifieur (U55-128) dans une arène de
// SRAM1, puis sert la boîte aux lettres : pour chaque boîte reçue du HP, recadrage de l'imagette dans l'image du HP
// (lue en SRAM, cache invalidé), classifieur sur l'imagette et sur son miroir (codes moyennés, comme
// PIPELINE_FLIP de cpp/pipeline_runner), espèce la plus probable. Ni caméra ni LCD : on n'appelle pas board.cpp du
// SDK, dont l'objet réserve le tampon LCD de 768 Kio en SRAM0, plus que les 512 Kio laissés au HE.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" {
#include "platform_drivers.h"
}
#include "RTE_Components.h"
#include CMSIS_device_header
#include "crop.hpp"
#include "dual_shared.hpp"
#include "he_resume.hpp"
#include "image_convert.hpp"
#include "model_io.hpp"
#ifdef DUAL_HE_FAST_PREPROCESS
#include "preprocess_helium.h"
#endif
#include "tflm_model.hpp"

#ifndef ACTIVATION_BUF_SZ
#error "ACTIVATION_BUF_SZ doit être défini"
#endif

namespace {
namespace C = model::params;
constexpr int kPatch = model::kInputWidth;
constexpr int kSpecies = C::kClassesCount;
#ifdef DUAL_REJET_MARGE
constexpr int kSpeciesReal = kSpecies - 1;   // la dernière classe est « fond » : jamais choisie comme espèce
#else
constexpr int kSpeciesReal = kSpecies;
#endif
static_assert(model::kInputHeight == kPatch && model::kInputChannels == 3, "le classifieur prend une imagette RGB carrée");
static_assert(model::kNumOutputs == 1 && model::kOutputs[0].c == kSpecies, "une sortie d'un logit par espèce");
static_assert(kSpecies <= static_cast<int>(dual::kLogits), "plus d'espèces que de codes gardés par boîte");

__attribute__((aligned(16), section(".bss.NoInit.activation_buf_sram"))) uint8_t g_arena[ACTIVATION_BUF_SZ];
TflmModel g_classifier;
image::QuantLut g_lut;
constexpr size_t kPatchBytes = kPatch * kPatch * 3;

uint32_t to_us(uint32_t cycles) { return static_cast<uint32_t>(static_cast<uint64_t>(cycles) * 1000000u / SystemCoreClock); }
uint32_t to_ms(uint32_t cycles) { return static_cast<uint32_t>(static_cast<uint64_t>(cycles) * 1000u / SystemCoreClock); }

#ifdef DUAL_PATCH_HASH   // contrôle d'intégrité seulement si le HP a calculé le hachage
uint32_t fnv1a(const uint8_t* bytes, size_t count) {
    uint32_t hash = 2166136261u;
    for (size_t i = 0; i < count; ++i) hash = (hash ^ bytes[i]) * 16777619u;
    return hash;
}
#endif

// Espèce la plus probable et sa probabilité (softmax des logits déquantifiés), comme pipeline_runner
void best_species(const int8_t* codes, int32_t* id, float* score) {
    int best = 0;
    for (int i = 1; i < kSpeciesReal; ++i) {
        if (codes[i] > codes[best]) best = i;
    }
#ifdef DUAL_REJET_MARGE
    // Rejet du fond : la dernière classe est « fond ». Rejet si c[fond] - max(c[espèces]) >= marge ;
    // l'imagette porte alors la classe « fond » (kSpecies - 1) et le HP ne la dessine pas.
    if (static_cast<int>(codes[kSpecies - 1]) - static_cast<int>(codes[best]) >= DUAL_REJET_MARGE) {
        *id = kSpecies - 1;
        *score = 1.0f;
        g_dual.he_rejected = g_dual.he_rejected + 1;
        return;
    }
#endif
    float sum = 0.0f;
    for (int i = 0; i < kSpeciesReal; ++i) sum += expf(static_cast<float>(codes[i] - codes[best]) * model::kOutputs[0].scale);
    *id = best;
    *score = 1.0f / sum;
}

// Codes int8 de l'imagette retournée gauche-droite (même table, lue en sens inverse sur chaque ligne)
void mirrored_patch_codes(const uint8_t* rgb, int8_t* codes) {
#ifdef DUAL_HE_MIRROR_MVE   // OFF par défaut : le miroir Helium fige le HE dans ethosu_wait
    dualpre::rgb888_mirror_to_codes_mve(rgb, kPatch, g_lut.table, codes);   // Helium, identique à la boucle ci-dessous
    return;
#endif
    for (int y = 0; y < kPatch; ++y) {
        const uint8_t* row = rgb + y * kPatch * 3;
        int8_t* out = codes + y * kPatch * 3;
        for (int x = 0; x < kPatch; ++x) {
            const uint8_t* pixel = row + 3 * (kPatch - 1 - x);
            for (int c = 0; c < 3; ++c) out[3 * x + c] = g_lut.table[pixel[c]];
        }
    }
}

// Classe les imagettes d'un emplacement (déjà recadrées par le HP) et écrit la réponse dans l'emplacement
void serve(dual::Slot* slot, bool classifier_ok) {
    const dual::Request& req = slot->request;
    dual::Response* rsp = &slot->response;
    std::memset(rsp, 0, sizeof *rsp);
    rsp->frame = req.frame;
    rsp->n_boxes = req.n_boxes;
    for (uint32_t k = 0; k < dual::kMaxBoxes; ++k) rsp->class_id[k] = -1;
    if (!classifier_ok) {
        rsp->status = 1;
        return;
    }
    if (req.patch_side != static_cast<uint32_t>(kPatch) || req.n_boxes > dual::kMaxBoxes) {
        rsp->status = 2;
        return;
    }
    uint32_t classify_cycles = 0;
    TfLiteTensor* input = g_classifier.input();
    for (uint32_t k = 0; k < req.n_boxes; ++k) {
        const uint8_t* patch = slot->patches[k];
#ifdef DUAL_PATCH_HASH
        if (fnv1a(patch, kPatchBytes) != req.patch_hash[k]) {   // imagette altérée entre les deux cœurs
            rsp->status = 3;
            return;
        }
#endif
        const uint32_t c1 = DWT->CYCCNT;
#ifdef DUAL_HE_FAST_PREPROCESS
        dualpre::rgb888_to_codes_mve(patch, kPatch * kPatch * 3, g_lut.table, input->data.int8);
#else
        image::rgb888_to_codes(patch, kPatch * kPatch, g_lut, input->data.int8);
#endif
        if (!g_classifier.invoke()) {
            rsp->status = 1;
            return;
        }
        int8_t first[kSpecies], averaged[kSpecies];
        std::memcpy(first, g_classifier.output(0)->data.int8, sizeof first);
        mirrored_patch_codes(patch, input->data.int8);
        if (!g_classifier.invoke()) {
            rsp->status = 1;
            return;
        }
        const int8_t* second = g_classifier.output(0)->data.int8;
        for (int i = 0; i < kSpecies; ++i) averaged[i] = static_cast<int8_t>((first[i] + second[i]) >> 1);
        best_species(averaged, &rsp->class_id[k], &rsp->score[k]);
        classify_cycles += DWT->CYCCNT - c1;
        std::memcpy(rsp->logits[k], averaged, kSpecies);
        ++rsp->classified;
        g_dual.he_classified = g_dual.he_classified + 1;
    }
    rsp->classify_us = to_us(classify_cycles);
}
// Identifiant du démarrage du HP (0 : le HP démarre). Ligne de cache dédiée, jamais écrite par le HE : invalider
// ne perd donc aucune écriture.
constexpr uint32_t kPollSpins = 20000;   // ~ quelques ms d'attente entre deux contrôles du démarrage du HP

uint32_t hp_boot_id() {
    dual::port::invalidate(&g_dual.boot_id, sizeof g_dual.boot_id);
    return *const_cast<volatile uint32_t*>(&g_dual.boot_id);
}
// Vrai tant que le HP n'a pas redémarré depuis la lecture de `boot`.
bool hp_same_boot(uint32_t boot) { return hp_boot_id() == boot; }
}  // namespace

int main() {
    if (platform_init() != 0) return 1;
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;   // le compteur tourne depuis dual_he_boot.cpp (constructeur, avant la plateforme)
    // Repère de démarrage (R2) : durée constructeur -> ici (plateforme), estimée avec l'horloge actuelle (le profil
    // d'alimentation peut la changer pendant platform_init : ordre de grandeur, pas une mesure précise).
    const uint32_t plat_ms = to_ms(DWT->CYCCNT);
    const uint32_t t_main = DWT->CYCCNT;
    // he_ready = 0 tout de suite : la zone est NOLOAD, il valait 1 depuis le démarrage précédent, et le HP publiait dans le
    // vide pendant tout le chargement du modèle. he_boot + 1 dit « le HE a redémarré » (he_ready ne le dit pas).
    dual::port::invalidate(&g_dual, 64);
    dual::he_enter_main(g_dual, plat_ms);
    dual::port::clean(&g_dual, 64);
    dual::port::barrier();
    printf("HE : classifieur %u octets, arène %u octets\n", static_cast<unsigned>(g_model_data_len),
           static_cast<unsigned>(sizeof g_arena));
    // Poignée de main robuste (REQ-035) : la zone est NOLOAD, un magic périmé survit à un reset. Le HP écrit donc
    // boot_id = 0 dès le début de son démarrage et ne publie un nouvel identifiant (ligne de cache dédiée) qu en dernier. Le HE lit
    // l'identifiant de démarrage avec le magic ; s'il change (ou si le magic tombe), il abandonne ce qu'il fait et
    // refait la poignée de main, quel que soit l'ordre de redémarrage des cœurs.
    bool inited = false, ok = false;
    uint32_t init_ms = 0;
    for (;;) {
        uint32_t boot;
        while ((boot = hp_boot_id()) == 0) {
        }
        if (!inited) {
            g_lut.init(model::kInputPixelScale, model::kInputZeroPoint);
            ok = g_classifier.init(g_model_data, g_arena, sizeof g_arena);
            init_ms = to_ms(DWT->CYCCNT - t_main);
            inited = true;
        }
        if (!hp_same_boot(boot)) continue;   // le HP a redémarré pendant l'init : recommencer
        // Le HP vient de remettre ces lignes à zéro en SRAM : repartir d'une copie fraîche (jeter la nôtre), écrire, puis
        // nettoyer tout de suite, sinon he_ready resterait dans le cache du HE et le HP ne le verrait jamais.
        dual::port::invalidate(&g_dual, 64);
        g_dual.he_arena = static_cast<uint32_t>(g_classifier.arena_used_bytes());
        g_dual.patch_side = kPatch;   // le HP recadre à cette mesure (écrits avant he_ready)
        g_dual.crop_margin = C::kCropMargin;
        dual::port::barrier();
        if (!hp_same_boot(boot)) continue;
        // Le HP a remis les compteurs à zéro : relire done_seq en SRAM (take() le lit sans invalidation, il resterait
        // sur la valeur du démarrage précédent et servirait des demandes fantômes).
        dual::port::invalidate(&g_dual.box.done_seq, sizeof g_dual.box.done_seq);
        dual::DualMailbox box(&g_dual.box);
        // Demandes publiées avant ce démarrage (le HP les voyait « prêtes ») : refermées sans les classer, PUIS he_ready = 1
        // (he_resume.hpp). Le HP ne publie plus depuis he_enter_main() : aucune demande ne peut arriver pendant ce nettoyage.
        dual::he_become_ready(g_dual, box, init_ms, ok);
        dual::port::clean(&g_dual, 64);
        dual::port::barrier();
        while (hp_same_boot(boot)) {
            dual::Slot* slot = box.take(kPollSpins);   // rend la main de temps en temps : voir si le HP a redémarré
            if (!slot) continue;
            if (!hp_same_boot(boot)) break;   // pas de service ni de compteur sur une boîte du démarrage précédent
            serve(slot, ok);
            box.complete(slot);
            g_dual.he_served = g_dual.he_served + 1;
            // Compteurs du HE (ligne 1 de g_dual) vers la SRAM tout de suite : en write-back ils ne partaient qu'à
            // l'invalidation suivante (nettoyage global au prochain invoke), d'où une reprise vue trop tard.
            // (sauf si le HP vient de redémarrer : il a remis ces compteurs à zéro, la poignée de main jette notre copie)
            if (hp_same_boot(boot)) dual::port::clean(&g_dual.patch_side, 32);
            dual::port::barrier();
        }
    }
}
