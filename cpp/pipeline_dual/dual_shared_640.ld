/*
 * Zone partagée HP/HE de la carte mémoire « Qualité » (-DDUAL_DETECTOR=640, annexe Qualité, E3) : même rôle que
 * dual_shared.ld, mais après l'arène du détecteur 640 (3 542 016 o dès 0x02000000, soit jusqu'à 0x02361000).
 * Même adresse dans les deux images. 0x79000 o (484 Kio) suffisent pour g_dual (0x782A0 o) ; la fin, 0x023DA000, laisse
 * le dernier Kio… jusqu'à 0x023E0000 au HE (dual.cmake). Section NOLOAD : ni copiée ni mise à zéro au démarrage.
 */
MEMORY
{
  DUAL_SHARED (rw) : ORIGIN = 0x02361000, LENGTH = 0x00079000
}

SECTIONS
{
  .bss.dual_shared (NOLOAD) : ALIGN(32)
  {
    KEEP(*(.bss.dual_shared .bss.dual_shared.*))
  } > DUAL_SHARED
}
INSERT AFTER .bss.sram1;
