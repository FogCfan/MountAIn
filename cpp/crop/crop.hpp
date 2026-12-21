// Recadrage de l'imagette d'un animal, pour le classifieur (cf. REQ-013).
//
// C++ pur, sans allocation ni dépendance : le même fichier est compilé dans le firmware et dans le build hôte
// (host_test/), qui le compare à la référence Python mountain.crop (tests/check_crop_cpp.py).
//
// Deux étapes :
//   1. square_rect : le carré de recadrage autour de la boîte du détecteur. C'est la géométrie de
//      mountain.preprocess.square_crop_box, celle du jeu de données et de l'entraînement : côté = plus grand côté
//      de la boîte, agrandi d'une marge de chaque bord, ramené dans l'image ; puis arrondi au pixel.
//   2. resize_rgb888 : ce carré rééchantillonné à la taille d'entrée du classifieur, en bilinéaire, centres de
//      pixels alignés, sans filtre anti-repliement. Le calcul est en entiers (poids sur 8 bits) : la référence
//      Python donne les mêmes octets.
#pragma once

#include <cstdint>

namespace crop {

// Rectangle de l'image source, en pixels : colonnes [left, right[, lignes [top, bottom[.
struct Rect {
    int left, top, right, bottom;
};

// Carré de recadrage autour de la boîte (x1, y1, x2, y2), qui peut dépasser de l'image (le décodeur ne borne
// pas ses boîtes). `margin` : part du plus grand côté ajoutée de chaque bord. Après l'arrondi, largeur et hauteur
// peuvent différer d'un pixel. Renvoie false si la boîte est vide ou non finie, ou l'image vide : `rect` n'est alors pas écrit.
bool square_rect(float x1, float y1, float x2, float y2, int width, int height, float margin, Rect* rect);

// Rééchantillonne `rect` de l'image `src` (RGB888 entrelacé, `src_width` pixels par ligne) vers `dst`,
// dst_size x dst_size pixels RGB888. `rect` doit être non vide et contenu dans l'image ; le calcul tient sur
// 32 bits tant que (côté de rect) × dst_size reste sous 4 millions.
void resize_rgb888(const uint8_t* src, int src_width, const Rect& rect, uint8_t* dst, int dst_size);

// Les deux étapes à la suite. Renvoie false, sans toucher à `dst`, si square_rect échoue.
bool crop_rgb888(const uint8_t* src, int width, int height, float x1, float y1, float x2, float y2, float margin,
                 uint8_t* dst, int dst_size, Rect* rect = nullptr);

}  // namespace crop
