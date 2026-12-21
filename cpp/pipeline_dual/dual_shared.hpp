// Zone mémoire partagée entre le M55-HP et le M55-HE (REQ-026), version « squelette » de la tâche T1.
// La boîte aux lettres (créneaux, compteurs à écrivain unique, invalidations) est cpp/dual_mailbox/ (tâche T3).
//
// La zone est une section NOLOAD à adresse fixe (dual_shared.ld) : aucune des deux images ne la met à zéro
// au démarrage ; le HP l'initialise (magic en dernier), le HE attend le magic.
#pragma once

#include <cstdint>

#include "dual_mailbox.hpp"

constexpr uint32_t kFaultMark = 0xFA017ED5;   // reprise par l'état Défaut
constexpr uint32_t kDualMagic = 0x44554C31;   // « DUL1 »

struct alignas(32) DualShared {
    uint32_t magic;       // écrit en dernier par le HP
    uint32_t version;
    uint32_t hp_boot;     // incrémenté par le HP à chaque démarrage
    uint32_t he_ready;    // incrémenté par le HE quand son modèle est prêt
    uint32_t sync_mode;   // 0 pipeline (double tampon), 1 séquentiel
    uint32_t he_arena;    // octets d'arène utilisés par le classifieur sur le HE
    uint32_t he_served;   // réponses publiées par le HE (écrit par le HE seul)
    uint32_t rtt_us;      // dernier délai publication -> réponse lue, en µs (écrit par le HP)
    // Paramètres du classifieur, écrits par le HE avant he_ready : le HP recadre à leur mesure
    uint32_t patch_side;  // côté de l'imagette du classifieur
    float crop_margin;    // marge de recadrage relative (kCropMargin du classifieur)
    uint32_t he_rejected;   // imagettes rejetées comme « fond » (DUAL_REJET_MARGE ; écrit par le HE seul, remis à 0 par le HP au boot)
    uint32_t he_classified; // imagettes classées par le HE depuis le démarrage (écrit par le HE seul)
    // Repères de démarrage du HE (R2, REQ-035) : écrits par le HE seul, sur la ligne 1 (nettoyée vers la SRAM par le HE).
    // `he_ready` reste à 1 après un reset du HE seul : seuls ces quatre champs séparent le démarrage du HE de la
    // republication par le HP. Le HP ne les touche pas (même position qu'avant : reserved0[4]).
    uint32_t he_boot;        // compteur de démarrages du HE : +1 à l'entrée de main(), plateforme (SE, NPU) initialisée
    uint32_t he_boot_ms;     // ms estimées : bits 0-15 constructeur -> main() (plateforme), bits 16-31 main() -> prêt (modèle)
    uint32_t he_ready_boot;  // = he_boot quand le HE est prêt de CE démarrage (he_ready = 1 écrit juste après)
    uint32_t he_stale;       // demandes périmées abandonnées au démarrage du HE (réponse « état 4 », jamais classées)
    // Statistiques du HP (écrites par lui seul)
    uint32_t hp_posted;       // demandes publiées
    uint32_t hp_collected;    // réponses lues
    uint32_t hp_stalls;       // fois où le HP a dû attendre un emplacement libre
    uint32_t hp_stall_us_max; // plus longue attente d'un emplacement
    uint32_t e2e_us;          // dernière image : de la fin de capture à la réponse lue
    uint32_t e2e_us_max;
    uint32_t hp_crop_us;      // dernier recadrage des imagettes par le HP
    uint32_t hp_dropped;      // demandes non envoyées (HE absent ou en retard)
    dual::DualMailboxMem box;   // boîte aux lettres HP -> HE -> HP (alignée sur 32 octets)
    // Poignée de main de démarrage (REQ-035), sur sa propre ligne de cache : écrite par le HP seul (puis nettoyée en
    // SRAM), lue par le HE seul (après invalidation). 0 = le HP démarre ; sinon identifiant du démarrage du HP.
    alignas(32) uint32_t boot_id;
    // État Défaut du HP (DUAL_HP_DEFAUT) : sur la ligne de boot_id (même taille qu'avant, sans effet si OFF).
    uint32_t hp_faults;       // fautes du HP depuis le démarrage à froid (survit aux reprises par Défaut)
    uint32_t hp_fault_code;   // dernier code : 1 board, 2 SRAM8, 3 init NPU/modèle, 4 entrée, 5 sorties, 6 init caméra, 7 caméra, 8 capture, 9 inférence
    uint32_t hp_fault_mark;   // kFaultMark juste avant le reset : le démarrage suivant garde hp_faults
    uint32_t boot_id_pad[4];
};

// Même symbole, même adresse dans les deux images (section .bss.dual_shared, 0x02340000).
extern "C" DualShared g_dual;
