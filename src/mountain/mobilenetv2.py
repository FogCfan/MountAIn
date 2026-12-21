"""MobileNetV2 du classifieur d'espèces, au format que le SDK du porteur sait exporter (cf. REQ-014, REQ-025).

Trois choix le distinguent d'un MobileNetV2 pris tel quel dans ``timm`` :

- **l'entrée est dans [0, 1]**, sans normalisation ImageNet. C'est ce que la carte envoie au modèle
  (``code = round(pixel / 255 * 127)``). La normalisation des poids pré-entraînés est repliée dans la première
  convolution à la construction, puis le réseau est affiné tel quel : l'entraînement, l'ONNX et la carte voient
  exactement les mêmes valeurs, bords de l'image compris ;
- **la tête est une convolution 1 x 1** appliquée après la moyenne globale. La sortie vaut ``[1, N, 1, 1]``,
  seule forme vérifiée avec le firmware de l'exemple du SDK (``docs/GUIDE_CARTE.md`` §8) ;
- **les activations sont des ReLU**, pas les ReLU6 d'origine. La quantification d'Aidge refuse l'opérateur Clip
  que donne un ReLU6 (« node type Clip is not supported », mesuré le 2026-12-08), et le MobileNetV2 de l'exemple
  du SDK n'a lui aussi que des Relu. Les poids pré-entraînés avec ReLU6 servent de point de départ ;
- **l'ONNX ne contient que des opérateurs déjà passés par la chaîne** Aidge -> TOSA -> Vela : voir
  ``OPERATEURS_ADMIS``.

Ce module importe ``torch`` et ``timm`` : il ne sert que sur la machine d'entraînement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: Opérateurs ONNX qu'un modèle exporté a le droit de contenir. Tout autre opérateur (BatchNormalization non
#: fusionnée, Flatten, Gemm, ReduceMean) fait échouer l'export, plutôt que de le découvrir dans Vela.
OPERATEURS_ADMIS = {"Conv", "Relu", "Add", "GlobalAveragePool"}


def plier_normalisation(conv: nn.Conv2d) -> nn.Conv2d:
    """Première convolution équivalente pour une entrée dans [0, 1] au lieu d'une entrée normalisée.

    ``conv((x - mean) / std)`` vaut ``conv'(x)`` avec ``W' = W / std`` et ``b' = b - somme(W' * mean)``, sauf sur
    le bord rempli de zéros. L'affinage qui suit absorbe cet écart.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    pliee = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                      conv.dilation, conv.groups, bias=True)
    with torch.no_grad():
        poids = conv.weight / std
        pliee.weight.copy_(poids)
        biais = -(poids * mean).sum(dim=(1, 2, 3))
        pliee.bias.copy_(biais if conv.bias is None else conv.bias + biais)
    return pliee


class Classifieur(nn.Module):
    """MobileNetV2 de ``timm`` dont l'entrée est dans [0, 1] et la sortie ``[B, N, 1, 1]``."""

    def __init__(self, nb_classes: int, architecture: str = "mobilenetv2_050", pretrained: bool = True,
                 dropout: float = 0.2):
        super().__init__()
        import timm

        self.corps = timm.create_model(architecture, pretrained=pretrained, num_classes=0, global_pool="",
                                       act_layer=nn.ReLU)
        self.corps.conv_stem = plier_normalisation(self.corps.conv_stem)
        self.dropout = nn.Dropout(dropout)
        self.tete = nn.Conv2d(self.corps.num_features, nb_classes, kernel_size=1)

    def forward(self, x):
        x = self.corps.forward_features(x)
        x = F.adaptive_avg_pool2d(x, 1)   # exporté en GlobalAveragePool
        return self.tete(self.dropout(x))


class Professeur(nn.Module):
    """Grand modèle de ``timm`` servant de professeur pour la distillation : jamais exporté, jamais sur la carte.

    Même convention que :class:`Classifieur` (entrée dans [0, 1], sortie ``[B, N, 1, 1]``) ; la normalisation
    attendue par les poids pré-entraînés est appliquée ici.
    """

    def __init__(self, nb_classes: int, architecture: str, pretrained: bool = True):
        super().__init__()
        import timm

        self.corps = timm.create_model(architecture, pretrained=pretrained, num_classes=nb_classes)
        reglages = getattr(self.corps, "pretrained_cfg", None) or {}
        self.register_buffer("moyenne", torch.tensor(reglages.get("mean", IMAGENET_MEAN)).view(1, 3, 1, 1))
        self.register_buffer("ecart", torch.tensor(reglages.get("std", IMAGENET_STD)).view(1, 3, 1, 1))

    def forward(self, x):
        return self.corps((x - self.moyenne) / self.ecart)[:, :, None, None]


def exporter_onnx(modele: nn.Module, taille: int, chemin: Path, opset: int = 13) -> dict:
    """Écrit l'ONNX (une entrée ``input`` NCHW dans [0, 1], une sortie ``logits``) et le contrôle.

    Trois contrôles : opérateurs dans ``OPERATEURS_ADMIS``, forme de sortie ``[1, N, 1, 1]``, et même sortie que
    PyTorch avec ONNX Runtime. Retourne ce qui a été mesuré.
    """
    import onnx
    import onnxruntime

    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    modele = modele.to("cpu").eval()
    entree = torch.rand(1, 3, taille, taille)
    with torch.no_grad():
        attendu = modele(entree).numpy()
        torch.onnx.export(modele, entree, str(chemin), opset_version=opset, do_constant_folding=True,
                          input_names=["input"], output_names=["logits"], dynamo=False)

    # onnxslim replie les nœuds Constant que l'export de PyTorch peut laisser dans le graphe
    import onnxslim

    onnx_modele = onnxslim.slim(onnx.load(str(chemin)))
    onnx.save(onnx_modele, str(chemin))
    onnx.checker.check_model(onnx_modele)
    operateurs = sorted({n.op_type for n in onnx_modele.graph.node})
    inconnus = set(operateurs) - OPERATEURS_ADMIS
    if inconnus:
        raise SystemExit(f"{chemin} : opérateurs hors de la chaîne vérifiée : {sorted(inconnus)}")
    forme = [d.dim_value for d in onnx_modele.graph.output[0].type.tensor_type.shape.dim]
    if forme != [1, attendu.shape[1], 1, 1]:
        raise SystemExit(f"{chemin} : sortie {forme}, [1, N, 1, 1] attendu")

    session = onnxruntime.InferenceSession(str(chemin), providers=["CPUExecutionProvider"])
    obtenu = session.run(None, {"input": entree.numpy()})[0]
    ecart = float(np.abs(attendu - obtenu).max())
    if ecart > 1e-4:
        raise SystemExit(f"{chemin} : écart PyTorch / ONNX Runtime de {ecart:.2e}")
    parametres = sum(int(np.prod(t.dims)) for t in onnx_modele.graph.initializer)
    return {"onnx": chemin.name, "taille": taille, "opset": opset, "operateurs": operateurs, "sortie": forme,
            "parametres": parametres, "ecart_pytorch_onnx": ecart}
