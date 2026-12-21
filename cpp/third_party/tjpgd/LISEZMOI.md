# TJpgDec (Tiny JPEG Decompressor) R0.03

Décodeur JPEG de ChaN, utilisé par le mode démo du HP (`-DDUAL_DEMO=ON`, `cpp/pipeline_dual/demo_jpeg.cpp`) ; jamais compilé sans cette option.

- **Auteur** : ChaN, © 2021. Page d'origine : http://elm-chan.org/fsw/tjpgd/ (renvoyait 404 le 2026-12-20).
- **Source de la copie** : `src/libs/tjpgd/` de LVGL (https://github.com/lvgl/lvgl, branche `master`, récupéré le 2026-12-20), qui reprend R0.03.
- **Licence** (en-tête de `tjpgd.c`) : logiciel libre sans garantie ; aucune restriction d'usage, modification et redistribution permises pour
  un usage personnel, non lucratif ou commercial ; les redistributions du code source doivent conserver la mention de droits d'auteur.
  Licence permissive, **compatible avec l'AGPL v3** du projet (elle n'impose rien qui contredise l'AGPL ; le texte de ChaN reste attaché aux fichiers).
  Elle n'est pas une licence OSI à nom, d'où la copie intégrale de la mention dans chaque fichier.
- **Modifications par rapport à la copie de LVGL** :
  1. `tjpgd.h`, `tjpgd.c` : retrait des gardes `LV_USE_TJPGD` et des inclusions de LVGL (`stdint.h` à la place) ;
  2. `tjpgd.c`, `jd_mcu_output` : ordre des octets de sortie remis en R, G, B (LVGL le faisait en B, G, R ; ChaN sort R, G, B) ;
  3. `tjpgdcnf.h` inchangé : `JD_SZBUF` 512, `JD_FORMAT` 0 (RGB888), `JD_USE_SCALE` 0, `JD_TBLCLIP` 1, `JD_FASTDECODE` 1.
- **Contraintes** : JPEG de base uniquement (le progressif est refusé, code 8), pas d'allocation dynamique (le pool est fourni par l'appelant :
  3 480 o utilisés pour un 4:2:0, 4 096 o réservés).
