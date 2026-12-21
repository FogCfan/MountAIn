// Résultat de la chaîne bi-cœur, compatible octet pour octet avec ChainResult de cpp/pipeline_runner/main.cpp
// (mêmes champs, même ordre) : scripts/board/selftest_chain.py et replay_chain.py peuvent le relire tel quel
// (symbole g_chain de l'image HP). Les temps de recadrage et de classification sont ceux du HE, mesurés par lui.
#pragma once

#include <cstdint>

#include "crop.hpp"
#include "dual_mailbox.hpp"
#include "yolov10_decode.hpp"

#ifndef DETECTION_MAX_DET
#define DETECTION_MAX_DET 5
#endif
static_assert(DETECTION_MAX_DET == static_cast<int>(dual::kMaxBoxes), "la boîte aux lettres porte kMaxBoxes boîtes");

struct Species {
    int32_t class_id;
    float score;
};

struct DualChain {
    int32_t detections;
    int32_t classified;
    uint32_t preprocess_us;
    uint32_t detect_us;
    uint32_t decode_us;
    uint32_t crop_us;
    uint32_t classify_us;
    yolov10::Detection dets[DETECTION_MAX_DET];
    Species species[DETECTION_MAX_DET];
    crop::Rect rects[DETECTION_MAX_DET];
    uint32_t patch_hash[DETECTION_MAX_DET];
    int8_t logits[DETECTION_MAX_DET][dual::kLogits];
};

// HP, pipeline à deux emplacements : recadre les imagettes des animaux dans un emplacement de la zone partagée et
// les publie ; le HE les classe pendant que le HP détecte l'image suivante. Les résultats sont rendus à g_chain dans
// l'ordre des images, quand la réponse du HE est lue (dual_poll). Une image sans animal passe dans le même ordre.
// Bloque seulement si les deux emplacements sont pleins. Faux si le HE est absent (l'image garde ses détections, sans
// espèce).
bool dual_publish(const uint8_t* rgb, int side, const yolov10::Detection* dets, int count, int animal_class,
                  uint32_t frame, uint32_t preprocess_us, uint32_t detect_us, uint32_t decode_us);
// Recadrage différé (DUAL_CROP_SOUS_NPU) : recadre et publie les imagettes de l'image dont dual_publish a différé le travail.
// À appeler en tête du crochet NPU, avant la capture qui réécrit le tampon RGB ; sans effet s'il n'y a rien à faire.
void dual_crop_pending();
// Lit sans attendre les réponses déjà prêtes et met g_chain à jour.
void dual_poll();
// Attend toutes les réponses en vol (rejeu par la J-Link : g_dual_drain != 0 avant dual_run_chain).
void dual_drain();
extern "C" volatile uint32_t g_dual_drain;

extern "C" DualChain g_chain;   // défini dans dual_hp_publish.cpp

// Point d'arrêt du rejeu par la J-Link (même contrat que run_chain de pipeline_runner : R0 = image RGB888, R2 =
// résultat). Ne fait rien ; appelé juste après la capture, avant le prétraitement du détecteur.
void dual_run_chain(uint8_t* rgb, const void* reserved, DualChain* out);
