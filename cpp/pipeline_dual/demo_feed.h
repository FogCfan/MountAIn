// Mode démo du HP (-DDUAL_DEMO=ON) : la trame de la caméra est remplacée par une image écrite par le PC dans la
// SRAM8 par la J-Link, pendant que le cœur tourne. Protocole dans ce fichier.
//
// Le PC n'écrit jamais dans l'emplacement `courant` ni dans un emplacement publié mais pas encore pris : il attend
// `seq_lu` = dernier `seq` publié, écrit l'image dans l'autre emplacement, puis son format, puis `seq` en dernier. Le HP
// prend l'emplacement de `seq` le plus grand ; sans image nouvelle, il retraite le dernier (l'écran reste vivant) ; sans
// aucune image, ou avec `force_camera` = 1, la caméra sert comme d'habitude. g_demo est en DTCM, hors des caches.
//
// Décodage sauté : le HP retient, pour chacun de ses deux tampons RGB, le `seq` de l'image qu'il contient (le tampon n'est lu que par
// l'affichage et le recadrage). Sans image nouvelle, chaque tour retraite la dernière image : le décodage (≈ 90 ms, plus que la marge
// sous le NPU) n'est refait que si le tampon de destination ne la contient pas déjà, soit deux décodages par image au plus. Le tampon
// est oublié dès que la caméra le réécrit.
//
// Format DEMO_JPEG (version 2) : le PC écrit les octets du JPEG au début de l'emplacement, puis `taille[slot]`, puis
// `format`, puis `seq` en dernier. Le HP décode (demo_jpeg.h) vers le tampon RGB888 de la chaîne. Image refusée (taille
// autre que largeur × hauteur, flux corrompu, octets hors emplacement) : `erreurs` + 1, `derniere_erreur` renseigné, et
// le HP garde l'image précédente : `courant` ne bouge pas, l'emplacement refusé est rendu au PC (`seq_lu`), qui écrira
// donc dans l'emplacement refusé (règle du PC : toujours dans l'emplacement qui n'est pas `courant`, ou, tant que `courant` vaut DEMO_AUCUN, dans
// celui qui n'a pas reçu le dernier `seq`). Sans image précédente, la caméra sert.
#pragma once
#include <stdint.h>

#define DEMO_MAGIC 0x44454D4Fu   // "DEMO"
#define DEMO_VERSION 2u
#define DEMO_AUCUN 0xFFFFFFFFu
#define DEMO_RGB888 0u           // largeur × hauteur × 3 octets, R V B
#define DEMO_RGB565 1u           // largeur × hauteur × 2 octets, mots de 16 bits petit-boutiste (comme la caméra)
#define DEMO_JPEG 2u             // JPEG de base (non progressif), exactement largeur × hauteur, `taille` octets

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t magic;          // 0 jusqu'à la fin de l'initialisation par le HP (écrit en dernier)
    uint32_t version;
    uint32_t largeur;        // entrée du détecteur : les images injectées doivent avoir cette taille
    uint32_t hauteur;
    uint32_t slot_octets;    // taille d'un emplacement
    uint32_t slot_adr[2];    // adresses des deux emplacements (SRAM8)
    uint32_t seq[2];         // PC : numéro de l'image de chaque emplacement, écrit APRÈS l'image ; 0 = vide
    uint32_t format[2];      // PC : DEMO_RGB888, DEMO_RGB565 ou DEMO_JPEG, écrit avant `seq`
    uint32_t taille[2];      // PC : octets du JPEG de l'emplacement (format DEMO_JPEG), écrit avant `seq`
    uint32_t force_camera;   // PC : 1 = ignorer les images injectées (retour à la caméra)
    uint32_t seq_lu;         // HP : dernier `seq` pris (écrit avant la copie : l'autre emplacement est alors libre)
    uint32_t courant;        // HP : emplacement en cours de lecture (0 ou 1), DEMO_AUCUN avant la première image
    uint32_t traitees;       // HP : images injectées fournies à la chaîne (nouvelles + relues)
    uint32_t nouvelles;      // HP : dont images nouvelles
    uint32_t camera;         // HP : appels servis par la caméra (aucune image injectée, ou force_camera)
    uint32_t erreurs;        // HP : image refusée (format, taille, décodage) : image précédente gardée, ou caméra sans précédente
    uint32_t derniere_erreur;   // HP : code de la dernière image refusée (demo_jpeg.h ; 200 = format inconnu ou RGB trop grand)
    uint32_t decode_us;      // HP : durée du dernier décodage JPEG réussi (µs)
    uint32_t decode_us_max;  // HP : la plus longue
    uint32_t decodees;       // HP : images JPEG décodées avec succès (y compris les relectures de la précédente)
    uint32_t sautees;        // HP : relectures servies sans décoder (le tampon RGB de destination contenait déjà l'image)
} DemoCtl;

extern volatile DemoCtl g_demo;

// Remplit image_data (largeur × hauteur × 3, RGB888) avec l'image injectée. Rend 1 si c'est fait, 0 si la caméra doit
// servir.
int demo_feed_get(uint8_t* image_data, int largeur, int hauteur);

#ifdef __cplusplus
}
#endif
