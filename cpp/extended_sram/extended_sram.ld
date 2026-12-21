/*
 * SRAM étendue (SRAM6 à SRAM9) : complément du script d'édition de liens du SDK,
 * qu'il ne modifie pas. Passé en second -T (extended_sram.cmake).
 *
 * Adresses : global_map.h de cmsis-alif (AE722F80F55D5). SRAM9_A et SRAM9_B sont
 * contigus (768 Kio). Sections NOLOAD : rien n'y est écrit au démarrage, les blocs
 * étant hors tension jusqu'à extended_sram::power_on().
 *
 * INSERT AFTER .bss.sram1 place ces sections avant la section .bss du SDK, dont le
 * motif générique *(.bss.*) ramasserait sinon ces tampons en DTCM.
 */
MEMORY
{
  SRAM9  (rw) : ORIGIN = 0x60000000, LENGTH = 0x000C0000
  SRAM6A (rw) : ORIGIN = 0x62000000, LENGTH = 0x00100000
  SRAM6B (rw) : ORIGIN = 0x62400000, LENGTH = 0x00100000
  SRAM7  (rw) : ORIGIN = 0x63000000, LENGTH = 0x00080000
  SRAM8  (rw) : ORIGIN = 0x63200000, LENGTH = 0x00200000
}

SECTIONS
{
  .bss.sram9 (NOLOAD) : ALIGN(32)
  {
    *(.bss.sram9 .bss.sram9.*)
  } > SRAM9

  .bss.sram6a (NOLOAD) : ALIGN(32)
  {
    *(.bss.sram6a .bss.sram6a.*)
  } > SRAM6A

  .bss.sram6b (NOLOAD) : ALIGN(32)
  {
    *(.bss.sram6b .bss.sram6b.*)
  } > SRAM6B

  .bss.sram7 (NOLOAD) : ALIGN(32)
  {
    *(.bss.sram7 .bss.sram7.*)
  } > SRAM7

  .bss.sram8 (NOLOAD) : ALIGN(32)
  {
    *(.bss.sram8 .bss.sram8.*)
  } > SRAM8
}
INSERT AFTER .bss.sram1;
