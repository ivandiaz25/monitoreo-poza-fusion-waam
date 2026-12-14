"""Modelos y pérdida.

- UNetLigera: red de segmentación pequeña (≈1,9 M de parámetros) pensada para correr en CPU.
- deeplab_articulo: DeepLabv3-ResNet50 con los pesos publicados por Kim et al. (2025).
- DiceLoss, DiceBCELoss y EarlyStopper: tomados del repositorio original, igual que en el
  cuaderno 02 de la metodología adaptada.
"""
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50


def bloque(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNetLigera(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([bloque(1, c[0])] + [bloque(c[i], c[i + 1]) for i in range(4)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([bloque(c[i] * 2, c[i]) for i in reversed(range(4))])
        self.salida = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        saltos = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else self.pool(x))
            saltos.append(x)
        x = saltos.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), saltos.pop()], dim=1))
        return self.salida(x)


def deeplab_articulo(ruta_pesos):
    """Carga el checkpoint publicado, igual que evaluation.py del repositorio original."""
    m = deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=False, num_classes=21)
    m.classifier[4] = nn.Conv2d(256, 1, kernel_size=1)
    sd = torch.load(ruta_pesos, map_location="cpu")
    m.load_state_dict({k: v for k, v in sd.items() if "aux_classifier" not in k}, strict=True)
    return m.eval()


class DiceLoss(nn.Module):
    def forward(self, inputs, targets, smooth=1e-8):
        inputs = torch.sigmoid(inputs).view(-1); targets = targets.view(-1)
        inter = (inputs * targets).sum()
        return 1 - (2. * inter + smooth) / (inputs.sum() + targets.sum() + smooth)


class DiceBCELoss(nn.Module):
    def __init__(self, weight_dice=0.5, weight_bce=0.5):
        super().__init__(); self.wd, self.wb = weight_dice, weight_bce
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        return self.wd * DiceLoss()(inputs, targets) + self.wb * self.bce(inputs, targets.float())


class EarlyStopper:
    def __init__(self, patience=10):
        self.patience, self.counter, self.min_loss = patience, 0, np.inf

    def early_stop(self, loss):
        if loss < self.min_loss:
            self.min_loss, self.counter = loss, 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def contar_parametros(m):
    return sum(p.numel() for p in m.parameters())
