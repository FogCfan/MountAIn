/*
 * Zone partagée HP/HE (768 Kio au plus en SRAM0 : 2 emplacements de ~240 Kio) : complément du script d'édition de liens du SDK, passé en second -T
 * (dual.cmake). Même adresse dans les deux images. Section NOLOAD : ni copiée ni mise à zéro au démarrage.
 * INSERT AFTER .bss.sram1 : avant la section .bss du SDK, dont le motif *(.bss.*) ramasserait sinon ce tampon en DTCM.
 */
MEMORY
{
  DUAL_SHARED (rw) : ORIGIN = 0x02340000, LENGTH = 0x000C0000
}

SECTIONS
{
  .bss.dual_shared (NOLOAD) : ALIGN(32)
  {
    KEEP(*(.bss.dual_shared .bss.dual_shared.*))
  } > DUAL_SHARED
}
ASSERT(ADDR(.bss.dual_shared) + SIZEOF(.bss.dual_shared) <= 0x023B8400, "zone partagée > 0x023B8400 : recouvre l'arène du HE (he_arena_sram0.ld)")
INSERT AFTER .bss.sram1;
