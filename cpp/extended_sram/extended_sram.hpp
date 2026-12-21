// SRAM étendue de l'Ensemble E7 : les blocs SRAM6 à SRAM9 (5,25 Mio) que le SDK
// du porteur laisse hors tension et hors de la table MPU.
//
// Le SDK n'alimente que SRAM0, SRAM1 et la MRAM (profil d'exécution de
// platform_init(), champs memory_blocks et power_domains), et coupe PRIVDEFENA :
// une adresse absente de sa table MPU déclenche une MemManage fault. Pour se
// servir de ces blocs, après board::init() et avant tout accès :
//   1. power_on()   : les met sous tension par le Secure Enclave ;
//   2. map_in_mpu() : déclare 0x60000000-0x633FFFFF dans la MPU ;
//   3. readable()   : contrôle d'accès qui ne bloque pas le cœur si le bus répond
//                     par une erreur (pare-feu, par exemple).
// Un bloc hors tension, lui, ne répond pas du tout : l'accès bloque le cœur, et
// readable() n'y peut rien. D'où l'ordre ci-dessus, à respecter.
//
// Ces blocs sont cadencés à 160 MHz, contre 400 MHz pour SRAM0 et SRAM1 (livre
// blanc AWPR0003 d'Alif) : plus lents, ils conviennent à des tampons volumineux.
//
// Les tampons s'y placent avec EXTENDED_SRAM_SECTION("sram8"), par exemple
// (script extended_sram.ld) : tableaux sans constructeur uniquement, ni lus ni
// écrits avant power_on() ; rien ne les met à zéro au démarrage.
//
// Cf. REQ-004 (SRAM <= 8 Mo) et REQ-101 à REQ-105 (budget mémoire),
// Consigne du porteur : « activer les mémoires, configurer la compilation avec le fichier de link ».
#pragma once

#include <cstddef>
#include <cstdint>

#define EXTENDED_SRAM_SECTION(bank) __attribute__((section(".bss." bank), aligned(32)))

namespace extended_sram {

// Un bloc contigu : nom, adresse, taille, bits d'alimentation (memory_blocks, aipm.h).
struct Bank {
    const char* name;
    uintptr_t base;
    size_t size;
    uint32_t power_mask;
};

constexpr int kBankCount = 5;
const Bank& bank(int index);
size_t total_size();

// Met les blocs sous tension : bits de memory_blocks, plus les domaines
// PD_SRAM_CTRL_AON et PD_SRAMS, sans lesquels les bits restent sans effet (FAQ
// d'Alif). extra_power_domains : domaines à garder en plus (par exemple
// PD_DBSS_MASK, le sous-système de débogage, que le profil du SDK coupe).
// Renvoie 0 en cas de succès, sinon le code d'erreur du Secure Enclave. En cas de
// succès, default_runprof (la copie du SDK) est mis à jour.
uint32_t power_on(uint32_t extra_power_domains);

// Déclare 0x60000000-0x633FFFFF dans la MPU, avec l'attribut que le SDK donne à
// SRAM0 et SRAM1. Renvoie le numéro de région, -1 s'il n'y a plus de région
// libre, -2 si une région existante chevauche déjà la plage. Idempotent.
int map_in_mpu();

// Lit un mot sans faute bloquante : faux si le bus répond par une erreur.
// À appeler après map_in_mpu().
bool readable(uintptr_t address);

}  // namespace extended_sram
