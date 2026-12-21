/*
 * Banc de débit du NPU (annexe « Qualité », E0) : déplace l'arène TFLM du SDK
 * (section .bss.NoInit.activation_buf_sram, normalement dans SRAM1) sans modifier le SDK.
 * Passé en -T supplémentaire (CMakeLists.txt, DETECTOR_ARENA_BANK) avec INSERT BEFORE
 * .bss.sram0 : la règle de ce script précède celle du SDK, la première qui correspond gagne.
 */
SECTIONS
{
  .bss.arene_sram0 (NOLOAD) : ALIGN(32)
  {
    *(.bss.NoInit.activation_buf_sram)
  } > SRAM0
}
INSERT BEFORE .bss.sram0;
