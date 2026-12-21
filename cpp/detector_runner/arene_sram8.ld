/*
 * Banc de débit du NPU (E0) : arène TFLM dans SRAM8 (0x63200000, 2 Mio, lente), avec
 * cpp/extended_sram/ (qui déclare la région SRAM8 et met le bloc sous tension). Voir arene_sram.ld.
 */
SECTIONS
{
  .bss.arene_sram8 (NOLOAD) : ALIGN(32)
  {
    *(.bss.NoInit.activation_buf_sram)
  } > SRAM8
}
INSERT BEFORE .bss.sram0;
