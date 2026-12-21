# Sonde de la SRAM étendue (SRAM6 à SRAM9)

Firmware sans modèle pour le cœur M55-HP. Il met sous tension les blocs SRAM6 à SRAM9, les déclare dans la MPU, les
teste, puis mesure leur débit. Il sert à vérifier sur la carte, avant d'y placer des tampons d'image ou des tenseurs,
ce que le module [`cpp/extended_sram/`](../extended_sram/) rend utilisable.

## État au 2026-11-20

- **Version 1, exécutée sur la carte.** Le Secure Enclave a accepté le profil (`memory_blocks` = 0x1CFF03), le
  sous-système de débogage est resté allumé (`dbgtop` ON dans `getpower`) et la MPU a pris la région 8. Mais le cœur
  s'est **bloqué à la première lecture de SRAM9**, sans erreur de bus. La version 1 ne demandait que les bits de
  `memory_blocks` ; la FAQ d'Alif (« How do I enable SRAM6 through SRAM9 in an application? ») exige en plus les
  domaines `PD_SRAM_CTRL_AON` et `PD_SRAMS` : sans eux, « the memory blocks will remain powered off ».
- **Version 2, exécutée sur la carte : les cinq blocs sont utilisables.** `extended_sram::power_on()` demande ces
  deux domaines. Le motif est relu sans erreur dans les 5,25 Mio. `getpower` montre alors `modem_aon` ON et
  `modem_ppu` à 0x100, contre OFF et 0 avant. La J-Link se connecte au cœur HP et lit la structure de résultats.

## Mesures du 2026-11-20 (version 2)

Cœur HP à 400 MHz, attribut MPU « normal, write-through, read-allocate » (celui du SDK pour SRAM0 et SRAM1),
accès séquentiels de 32 bits, une seule passe. Résultats lus par la J-Link.

| Bloc | Lecture de contrôle | Mots faux | Écriture (Mo/s) | Lecture (Mo/s) |
|---|---|---|---|---|
| SRAM9 | oui | 0 | 184 | 88 |
| SRAM6A | oui | 0 | 153 | 73 |
| SRAM6B | oui | 0 | 204 | 97 |
| SRAM7 | oui | 0 | 175 | 188 |
| SRAM8 | oui | 0 | 175 | 188 |
| *DTCM (référence)* | | | 1420 | 710 |
| *SRAM1 (référence)* | | | 1421 | 687 |
| *MRAM (référence)* | | | – | 206 |

- Pour la DTCM et SRAM1, c'est la boucle de mesure qui limite (la lecture additionne chaque mot) : ces deux lignes
  sont des minorants, pas le débit de la mémoire.
- Vu du CPU, SRAM6 à SRAM9 sont 7 à 9 fois plus lentes que SRAM1 en écriture, et 4 à 9 fois en lecture. En lecture,
  SRAM7 et SRAM8 font à peu près comme la MRAM ; SRAM6 et SRAM9 sont deux fois plus lentes encore, sans explication
  pour l'instant.
- Ces chiffres ne disent rien du débit vu par le NPU, qui passe par ses propres ports AXI : à mesurer à part.

## Pourquoi

En dehors des TCM du cœur, le SDK du porteur n'utilise que SRAM0 (4 Mio : tampons caméra et LCD) et SRAM1
(2,5 Mio : l'arène). Les blocs SRAM6 à SRAM9, soit 5,25 Mio, restent inutilisables pour deux raisons, relevées dans
`third_party/mlek/platform/source/platform_drivers.c` :

- **ils ne sont pas alimentés.** Le profil d'exécution demandé au Secure Enclave ne contient ni leurs bits dans
  `memory_blocks` (seulement SERAM, SRAM0, SRAM1, MRAM, FWRAM et BACKUP4K), ni les domaines `PD_SRAM_CTRL_AON` et
  `PD_SRAMS` dans `power_domains` ;
- **ils sont absents de la MPU.** Le SDK active la MPU sans `PRIVDEFENA`, et sa table ne couvre pas
  0x60000000-0x633FFFFF : le moindre accès y déclenche une MemManage fault.

C'est la piste n° 2 donnée par le porteur : « activer les mémoires, configurer la compilation avec le
fichier de link ». Cf. REQ-004 et REQ-101 à REQ-105.

## Blocs visés

| Bloc | Adresse | Taille | Bits de `memory_blocks` (aipm.h) | Nom dans aipm.h |
|---|---|---|---|---|
| SRAM9 (A + B, contigus) | 0x60000000 | 768 Kio | `SRAM9_MASK` (14) | – |
| SRAM6A | 0x62000000 | 1 Mio | `SRAM6A_MASK` (8) | « Modem ITCM » |
| SRAM6B | 0x62400000 | 1 Mio | `SRAM6B_MASK` (9) | « Modem DTCM » |
| SRAM7 | 0x63000000 | 512 Kio | `SRAM7_1_MASK` à `SRAM7_3_MASK` (10 à 12) | « XTENSA ITCM » |
| SRAM8 | 0x63200000 | 2 Mio | `SRAM8_MASK` (13) | – |

Adresses et tailles : `global_map.h` de cmsis-alif (AE722F80F55D5AS), confirmées par le pdsc d'Alif et par la table
des adresses de chargement d'AUGD0005. Le livre blanc AWPR0003 d'Alif donne pour sa part SRAM8 à 0x63100000, dans une
table générique « Gen 2 » ; la sonde teste l'adresse de `global_map.h`.

Les domaines `PD_SRAM_CTRL_AON` (bit 1) et `PD_SRAMS` (bit 4) de `power_domains` alimentent les cinq blocs.

## Ce que fait la sonde

Chaque étape s'affiche avant d'être exécutée : si la carte se bloque, la dernière ligne jaune indique où.

1. **Mise sous tension** par `extended_sram::power_on()`. Elle reprend le profil du SDK (`default_runprof`) et y
   ajoute :
   - les bits des cinq blocs dans `memory_blocks` ;
   - les domaines `PD_SRAM_CTRL_AON` et `PD_SRAMS` ;
   - le domaine de débogage `PD_DBSS`, que le profil du SDK coupe, ce qui empêchait la J-Link de trouver les cœurs.
     Si le Secure Enclave le refuse, la sonde réessaie sans.
2. **Région MPU** pour 0x60000000-0x633FFFFF (`map_in_mpu()`), avec l'attribut que le SDK donne à SRAM0 et SRAM1.
3. **Lecture de contrôle** du premier, puis du dernier mot de chaque bloc (`readable()`), avec le résultat affiché
   aussitôt. Une erreur de bus (pare-feu, par exemple) ne bloque pas le cœur : elle est signalée « ERREUR BUS ». Un
   bloc qui ne répond pas du tout, en revanche, bloque le cœur, comme en version 1 : l'écran reste alors sur
   `LIT DEBUT...` ou `LIT FIN...` pour ce bloc.
4. **Motif** écrit dans tous les blocs lisibles, puis relu. Le motif dépend de l'adresse : un repliement d'adresses
   donnerait des mots faux.
5. **Débit CPU** en écriture et en lecture (mots de 32 bits, accès séquentiels), à comparer à trois références :
   DTCM, SRAM1 (l'arène) et MRAM (lecture seule).

## Compiler

```sh
source scripts/board/env.sh
cmake -S cpp/sram_probe -B build/sram_probe -DALIF_SUBSYSTEM=HP -DTARGET_BOARD=AppKit-e7 -DALIF_CAMERA_MODULE=MT9M114
cmake --build build/sram_probe -j8     # -> build/sram_probe/sram_probe.mram.bin (environ 145 Kio)
```

- Sans les sous-modules du SDK, ajouter les variables de dépendances de [GUIDE_CARTE.md](../../docs/GUIDE_CARTE.md) §1.
- `-DALIF_SDK=<chemin>` si le SDK n'est pas dans `external/organisateur/alif_aidge_sdk`.
- `-DSRAM_PROBE_KEEP_DEBUG=OFF` pour ne pas demander `PD_DBSS`.
- L'avertissement `LOAD segment with RWX permissions` vient des sections MRAM du script du SDK
  (`.startup.at_mram`, `.readonly.at_mram`), comme pour l'exemple du SDK.

## Flasher

**Opération à faire valider** (jamais sans validation humaine) : elle écrit la MRAM et remplace l'application en place. Même
commande et mêmes précautions que [GUIDE_CARTE.md](../../docs/GUIDE_CARTE.md) §5, avec
`build/sram_probe/sram_probe.mram.bin`. Pour revenir à l'application précédente, reflasher son `.mram.bin`. Une sonde
bloquée n'empêche pas de reflasher : l'écriture passe par le Secure Enclave.

## Lire le résultat

### À l'écran

| Ligne | Contenu |
|---|---|
| titre | `SONDE SRAM6-9 V2 (HP)` : la version de la sonde |
| `ALIM` | `OK` suivi du champ `memory_blocks` appliqué, ou `REFUS` suivi du code d'erreur du Secure Enclave |
| `DOMAINES` | champ `power_domains` appliqué (bits 1 et 4 attendus, bit 8 si `PD_DBSS` est gardé) |
| `DEBUG (PD_DBSS)` | `GARDE` ou `COUPE` |
| `MPU` | numéro de la région utilisée, ou `ECHEC -1` (aucune région libre) / `ECHEC -2` (chevauchement) |
| une ligne par bloc | `LIT DEBUT...`, `LIT FIN...` (en cours), `LISIBLE` ou `ERREUR BUS` ; puis `MOTIF OK` ou `<n> FAUX` ; enfin `OK <écriture> <lecture>` en Mo/s |
| `REFERENCES` | débits de la DTCM, de SRAM1 et de la MRAM |
| bilan | `UTILISABLE: <n> KIO`, ou `ECHEC: <n> BLOC(S)` |

### Sur la console

Les mêmes lignes, sur UART2 à 115 200 bauds : passer les cavaliers J15 sur UART2, puis les remettre sur SEUART avant
de flasher.

### Par la J-Link

La structure `Results` (140 octets) est recopiée au début de SRAM1 à chaque arrêt de la sonde. La J-Link ne voit le
cœur que si `PD_DBSS` est resté sous tension (ligne `DEBUG`). Avec la version 1, elle trouvait le cœur sans pouvoir
lire sa mémoire, car le cœur était bloqué sur la lecture de SRAM9. Avec la version 2, la lecture fonctionne.

```
J-Link> mem32 0x08000000 35
```

| Décalage | Champ |
|---|---|
| 0x00 | `magic` = 0x42525053 (« SPRB » en mémoire) |
| 0x04 | `version` = 2 |
| 0x08 | `done` = 1 si toutes les étapes ont eu lieu |
| 0x0C | `core_clock_hz` |
| 0x10 | `power_error` (0 : profil accepté) |
| 0x14 | `mpu_region` |
| 0x18 / 0x1C | `power_domains` / `memory_blocks` appliqués |
| 0x20 | `debug_kept` |
| 0x24 + 16 × i | bloc i (ordre du tableau des blocs) : `readable`, `errors`, `write_mbps`, `read_mbps` |
| 0x74 / 0x7C / 0x84 | DTCM / SRAM1 / MRAM : `write_mbps`, `read_mbps` |

Pour savoir quels domaines sont allumés, sans J-Link :
`(cd "$ALIF_SETOOLS_ROOT" && ./maintenance -c "$ALIF_SEUART_PORT" -opt getpower)`. Commande en lecture seule.

## Réutiliser le module

```cmake
include(${CMAKE_CURRENT_SOURCE_DIR}/../extended_sram/extended_sram.cmake)
alif_add_runner(mon_firmware SOURCES main.cpp ...)
extended_sram_enable(mon_firmware)
```

```cpp
#include "extended_sram.hpp"

EXTENDED_SRAM_SECTION("sram8") uint8_t g_tampon[1024 * 1024];   // 1 Mio dans SRAM8

int main() {
    board::init();
    if (extended_sram::power_on(0) != 0 || extended_sram::map_in_mpu() < 0) {
        // blocs indisponibles : rester dans SRAM0 et SRAM1
    }
    // g_tampon est utilisable à partir d'ici
}
```

- **Rien n'est mis à zéro au démarrage** : les sections sont `NOLOAD` et absentes de la table de mise à zéro du SDK,
  puisque les blocs sont hors tension à ce moment-là. N'y placer que des tableaux sans constructeur ni initialiseur,
  et n'y accéder qu'après `power_on()` et `map_in_mpu()`. Un accès avant `power_on()` bloque le cœur.
- Sections disponibles : `sram9`, `sram6a`, `sram6b`, `sram7` et `sram8`. Un tampon trop gros pour son bloc fait
  échouer l'édition de liens (`region ... overflowed`).
- `extended_sram.ld` complète le script du SDK sans le modifier : il est passé en premier `-T` et se termine par
  `INSERT AFTER .bss.sram1`. Les adresses des sections du SDK ne changent pas, et l'image MRAM non plus.
- D'après la FAQ d'Alif, retirer les deux domaines du profil coupe les blocs et efface leur contenu, et le profil
  d'exécution n'est pas conservé après un réveil du mode STOP : il faut alors rappeler `power_on()`.

## Limites et suites

- **Débit.** Ces blocs sont cadencés à 160 MHz, contre 400 MHz pour SRAM0 et SRAM1 (AWPR0003). Les mesures CPU
  ci-dessus les destinent plutôt aux tampons volumineux et peu sollicités (images, imagettes) qu'aux données que le
  CPU parcourt à chaque image. L'attribut write-back (celui de l'exemple MPU d'AWPR0003) n'a pas été essayé.
- **NPU.** D'après `platform_drivers.c`, l'Ethos-U55 du cœur HP atteint ces adresses par son port M1
  (`U55_M1_HIGHER_ADDRESS` = 0x58000000). Y placer l'arène ou les poids demande d'en informer Vela. Le fichier
  `ensemble_vela.ini` du kit d'Alif décrit une configuration `RTSS_HP_DTCM_Modem`, où la mémoire du modem est
  modélisée à 0,200 de l'horloge avec 53 cycles de latence, contre 0,889 et 5 cycles pour la SRAM. Ce sont des
  hypothèses d'Alif, à confronter aux débits mesurés ici.
- **Cœur HE.** Non essayé : il a sa propre MPU, que `map_in_mpu()` devra configurer aussi.
- **Consommation.** Alimenter 5,25 Mio de plus a un coût statique, à mesurer au regard de REQ-034 (≤ 150 mW,
  [POSÉ]).
