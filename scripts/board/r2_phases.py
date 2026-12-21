"""R2 (REQ-035) : analyse d'un reset du HE seul à partir des repères de démarrage du HE (g_dual.he_boot, he_ready_boot, he_classified).
Logique pure, testée par tests/test_r2_phases.py ; utilisée par r2_reset_he.py.

Un échantillon est un dict {dt, he_boot, he_ready, he_ready_boot, he_classified, he_stale, he_boot_ms, hp_dropped} : `dt` en
secondes depuis la fin de la commande de reset (le reset a eu lieu un peu avant : biais de quelques dixièmes de seconde).
`base` : mêmes champs lus juste avant le reset.

Phases :
  plateforme    reset -> he_boot change      (constructeur, services du Secure Enclave, profil d'alimentation, NPU)
  modele        he_boot change -> prêt       (g_classifier.init, demandes périmées refermées, he_ready_boot == he_boot)
  republication prêt -> première classification (le HP publie à la prochaine image avec animal, puis le HE sert)
La reprise REQ-035 = reset -> première classification (he_classified augmente), seuil 2 s.
"""
from __future__ import annotations

SEUIL_S = 2.0


def analyser(base: dict, serie: list[dict], seuil_s: float = SEUIL_S) -> dict:
    t_main = t_pret = t_cls = None
    for e in serie:
        if t_main is None and e["he_boot"] != base["he_boot"]:
            t_main = e["dt"]
        if (t_pret is None and e["he_boot"] != base["he_boot"] and e["he_ready_boot"] == e["he_boot"]
                and e["he_ready"] == 1):
            t_pret = e["dt"]
        if t_cls is None and e["he_classified"] > base["he_classified"]:
            t_cls = e["dt"]
    if t_main is None:
        etat = "bloqué avant main() : plateforme, NPU (faute à l'activation de l'IRQ ?) ou services SE"
    elif t_pret is None:
        etat = "main() atteint, jamais prêt : chargement du modèle ou he_ready retombé"
    elif t_cls is None:
        etat = "prêt, aucune classification : le HP ne publie pas, ou le HE ne sert pas"
    else:
        etat = "repris"
    arr = lambda v: None if v is None else round(v, 2)  # noqa: E731
    return {
        "etat": etat,
        "plateforme_s": arr(t_main),
        "modele_s": arr(None if t_main is None or t_pret is None else t_pret - t_main),
        "republication_s": arr(None if t_pret is None or t_cls is None else t_cls - t_pret),
        "reprise_s": arr(t_cls),
        "tenue": t_cls is not None and t_cls < seuil_s,
    }


def bilan(essais: list[dict]) -> dict:
    ok = sum(1 for e in essais if e["phases"]["tenue"])
    return {"essais": len(essais), "tenus": ok, "critere": f"{len(essais)}/{len(essais)} repris en moins de {SEUIL_S} s",
            "valide": ok == len(essais) and bool(essais)}
