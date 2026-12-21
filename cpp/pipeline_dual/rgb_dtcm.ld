/*
 * HP : place l'image RGB du détecteur (.bss.camera_frame_bayer_to_rgb_buf, 786 608 o) en DTCM (zéro attente, hors
 * SRAM0 en écriture immédiate) au lieu de SRAM0. Complément du script du SDK, passé en second -T (CMakeLists.txt,
 * option DUAL_RGB_DTCM). INSERT BEFORE .bss.sram0 : l'ordre des instructions décide quelle section de sortie
 * ramasse la section d'entrée ; celle-ci doit passer avant .bss.sram0 du SDK. Aucun DMA ne lit ce tampon
 * (CPI -> raw_image, NPU -> arène). Section NOLOAD, non remise à zéro (entièrement écrite par le redimensionnement).
 */
SECTIONS
{
  .bss.rgb_dtcm (NOLOAD) : ALIGN(32)
  {
    KEEP(*(.bss.camera_frame_bayer_to_rgb_buf))
  } > DTCM
}
INSERT BEFORE .bss.sram0;
