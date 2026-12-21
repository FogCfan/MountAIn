// Remplace get_image_data() du SDK (--wrap, voir CMakeLists.txt) pour la caméra MT9M114 en RGB565 1280 × 720 :
// au lieu de crop_and_interpolate() (recadrage en place puis redimensionnement à un pixel par itération), appelle
// camres_resize_rgb565() (cpp/pipeline_dual/camera_resize.cpp), identique octet pour octet. Le SDK n'est pas modifié.
// tprof2 (recadrage, supprimé : 0) et tprof3 (redimensionnement) gardent leur sens pour scripts/board/lire_dual.py.
#include <stdint.h>
#include <stddef.h>
#include "image_processing.h"
#include "tiff.h"
#include "timer_alif.h"
#include "camera_resize.h"
#ifdef DUAL_DEMO
#include "demo_feed.h"
#endif

#if !CIMAGE_USE_RGB565 || CIMAGE_COLOR_CORRECTION
#error "camera_wrap.c ne couvre que la chaîne RGB565 sans correction de couleur (MT9M114 1280x720)"
#endif

extern uint32_t tprof2, tprof3;


const uint8_t *__wrap_get_image_data(int ml_width, int ml_height, tiff_header_t tiff_header,
                                     uint8_t *image_data, int image_size, uint8_t *raw_image)
{
    (void)tiff_header;   // en-tête TIFF de débogage, sans usage ici
    if (!raw_image || ml_width * ml_height * 3 > image_size) {
        return NULL;
    }
    tprof2 = 0;
    const uint32_t t0 = Get_SysTick_Cycle_Count32();
#ifdef DUAL_DEMO
    // Mode démo (demo_feed.h) : image injectée par la J-Link à la place de la trame caméra, qui reste lue mais ignorée.
    if (demo_feed_get(image_data, ml_width, ml_height)) {
        tprof3 = Get_SysTick_Cycle_Count32() - t0;
        return image_data;
    }
#endif
    const int res = camres_resize_rgb565(raw_image, CIMAGE_X, CIMAGE_Y, image_data, ml_width, ml_height);
    tprof3 = Get_SysTick_Cycle_Count32() - t0;
    return res < 0 ? NULL : image_data;
}
