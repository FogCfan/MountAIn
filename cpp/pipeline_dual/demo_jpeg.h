// Décodage JPEG du mode démo (format DEMO_JPEG de demo_feed.h) : TJpgDec (ChaN), JPEG de base (non progressif), sortie
// RGB888, espace de travail statique, sans malloc. Aucune dépendance au matériel : le même code est compilé par le test
// hôte (host_test_jpeg/) et par le HP.
#pragma once
#include <stdint.h>

#define DEMO_JPEG_OK 0
// Codes d'erreur : 1 à 8 = JRESULT de TJpgDec (1 interrompu, 2 flux, 3 mémoire d'espace de travail, 4 tampon d'entrée,
// 5 paramètre, 6 format, 7 format non géré, 8 norme non gérée) ; au-delà, refus propres au démo.
#define DEMO_JPEG_ERR_TAILLE 100     // largeur × hauteur de l'image différentes de l'entrée du détecteur (pas de redimensionnement)
#define DEMO_JPEG_ERR_OCTETS 101     // nombre d'octets nul ou supérieur à l'emplacement

#ifdef __cplusplus
extern "C" {
#endif

// Décode `jpeg` (`n` octets) vers `rgb` (largeur × hauteur × 3, lignes contiguës). Rend DEMO_JPEG_OK ou un code
// d'erreur ; `rgb` n'est pas touché si l'en-tête est refusé (taille, format), il peut l'être à moitié si le flux est
// corrompu plus loin. Non réentrant (espace de travail statique).
int demo_jpeg_decode(const uint8_t* jpeg, uint32_t n, uint8_t* rgb, uint32_t largeur, uint32_t hauteur);

// Octets de l'espace de travail réellement pris par jd_prepare lors du dernier décodage (pour dimensionner le pool).
uint32_t demo_jpeg_pool_utilise(void);

#ifdef __cplusplus
}
#endif
