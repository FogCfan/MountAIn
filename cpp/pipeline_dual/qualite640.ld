/*
 * HP, carte mémoire « Qualité » (-DDUAL_DETECTOR=640, annexe Qualité, E3, plan mémoire A). SDK intact : ces règles
 * précèdent celles du SDK (INSERT BEFORE .bss.sram0), la première qui correspond gagne.
 *   SRAM0 (0x02000000, 0x361000 o) : arène TFLM du détecteur 640 (E0 : même débit que SRAM1, 31 ms contre 31 ms) ;
 *   SRAM1 (HP : 2 Mio) : image RVB du HAL (640² × 3 + en-tête) et tampon LCD ;
 *   SRAM8 (0x63200000, lente, extended_sram.ld) : trame caméra brute (RGB565 1280 × 720), écrite par le CPI, lue une fois
 *     par le redimensionnement. SRAM8 doit être sous tension et dans la MPU avant la première capture (main.cpp).
 */
SECTIONS
{
  .bss.arene_640 (NOLOAD) : ALIGN(32)
  {
    *(.bss.NoInit.activation_buf_sram)
  } > SRAM0

  .bss.qualite_sram1 (NOLOAD) : ALIGN(32)
  {
    *(.bss.camera_frame_bayer_to_rgb_buf)
    *(.bss.lcd_image_buf)
  } > SRAM1

  .bss.qualite_sram8 (NOLOAD) : ALIGN(32)
  {
    *(.bss.camera_frame_buf)
  } > SRAM8
}
INSERT BEFORE .bss.sram0;
