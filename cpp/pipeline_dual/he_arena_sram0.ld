/*
 * HE, DUAL_HE_ARENA_SRAM0 : arène TFLM du classifieur (section .bss.NoInit.activation_buf_sram du SDK, normalement en
 * SRAM1 à 0x08200000, dans le même bloc que l'arène du détecteur du HP) placée en SRAM0, au-delà de la zone partagée
 * (dual_shared.ld : fin au plus à 0x023B8400). But : sortir le trafic du NPU-128 de la SRAM1 que le NPU-256 du HP utilise
 * (contention mesurée : le HP ralentit quand le HE classe sous son NPU). Taille de l'arène :
 * 0x47C00 = 293 888 o pour 264 592 o occupés (marge 29 Kio) ; ACTIVATION_BUF_SZ
 * doit rester <= LENGTH. Section NOLOAD, hors table de mise à zéro. Même mécanisme que arene_sram.ld.
 */
MEMORY
{
  HE_ARENA0 (rw) : ORIGIN = 0x023B8400, LENGTH = 0x00047C00
}

SECTIONS
{
  .bss.he_arena (NOLOAD) : ALIGN(32)
  {
    KEEP(*(.bss.NoInit.activation_buf_sram))
  } > HE_ARENA0
}
INSERT BEFORE .bss.sram0;
