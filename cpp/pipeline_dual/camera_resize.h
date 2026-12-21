// Redimensionnement de la trame caméra (voir camera_resize.cpp).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Trame source srcW × srcH en RGB565 (octets 2 par pixel, sans pas de ligne supplémentaire), recadrée au centre au
// rapport de la sortie, réduite vers dst (dstW × dstH RGB888). Identique octet pour octet à crop_and_interpolate()
// du SDK, sans modifier la trame source. Rend 0, ou -1 si les dimensions ne conviennent pas.
int camres_resize_rgb565(const uint8_t* src, int srcW, int srcH, uint8_t* dst, int dstW, int dstH);

#ifdef __cplusplus
}
#endif
