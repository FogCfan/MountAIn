/*
 * HP, DUAL_DOUBLE_TAMPON : second tampon RGB du détecteur (.bss.dual_rgb_b, 786 432 o) en DTCM. Le premier reste
 * celui du HAL (rgb_image, SRAM0). Même mécanisme que rgb_dtcm.ld : INSERT BEFORE .bss.sram0, avant le motif
 * *(.bss.*) du SDK. Section NOLOAD, hors table de mise à zéro : entièrement écrite avant d'être lue.
 */
SECTIONS
{
  .bss.rgb_b_dtcm (NOLOAD) : ALIGN(32)
  {
    KEEP(*(.bss.dual_rgb_b))
  } > DTCM
}
INSERT BEFORE .bss.sram0;
