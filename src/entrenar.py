"""Entrena la UNetLigera.  Uso:  python -m src.entrenar [--ciclos Cycle_1 ...] [--nombre unet_ciclos1a5]

Reutiliza del cuaderno 02 de la metodología adaptada: reducción gamma, aumentos (rotación ±10°,
brillo/contraste ±5 %), pérdida Dice+BCE, ReduceLROnPlateau y parada temprana.
Diferencias: red pequeña entrenada desde cero en lugar de DeepLabv3-ResNet50 preentrenada, y
validación con videos completos reservados (no cuadros al azar), para no validar con cuadros
casi idénticos a los de entrenamiento.
"""
import argparse, json, random, time

import cv2
import numpy as np
import pandas as pd
import torch

from .config import CICLOS, MODELS, OUT, SEMILLA, VIDEOS_VALIDACION
from .datos import leer_parte, realzar
from .modelos import DiceBCELoss, EarlyStopper, UNetLigera


def sembrar(s=SEMILLA):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def a_tensor(imgs):
    x = realzar(imgs) if imgs.ndim == 2 else np.stack([realzar(i) for i in imgs])
    return torch.from_numpy((x.astype(np.float32) / 255.0 - 0.5) / 0.25).unsqueeze(-3)


def aumento_fuerte(im, mk):
    """Aumentos amplios para que la red no dependa de una cámara o un encuadre: escala, giro, traslación,
    espejo, brillo, contraste, gamma, desenfoque y ruido. Simula cambios de montaje que no están en las etiquetas."""
    h, w = im.shape
    if random.random() < 0.9:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-15, 15), random.uniform(0.8, 1.25))
        M[:, 2] += (random.uniform(-0.1, 0.1) * w, random.uniform(-0.1, 0.1) * h)
        im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        mk = cv2.warpAffine(mk, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    if random.random() < 0.5:
        im, mk = cv2.flip(im, 1), cv2.flip(mk, 1)
    if random.random() < 0.8:
        im = cv2.convertScaleAbs(im, alpha=random.uniform(0.6, 1.4), beta=255 * random.uniform(-0.15, 0.15))
    if random.random() < 0.5:
        g = random.uniform(0.6, 1.6)
        im = cv2.LUT(im, (255 * (np.arange(256) / 255.0) ** g).astype(np.uint8))
    if random.random() < 0.3:
        im = cv2.GaussianBlur(im, (random.choice([3, 5]),) * 2, 0)
    if random.random() < 0.3:
        ruido = np.random.normal(0, random.uniform(3, 10), im.shape)
        im = np.clip(im.astype(np.float32) + ruido, 0, 255).astype(np.uint8)
    return im, mk


class Cuadros(torch.utils.data.Dataset):
    def __init__(self, imgs, masks, aumentar, fuerte=False):
        self.imgs, self.masks, self.aumentar, self.fuerte = imgs, masks, aumentar, fuerte

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        im, mk = self.imgs[i], self.masks[i]
        if self.aumentar and self.fuerte:
            im, mk = aumento_fuerte(im, mk)
        elif self.aumentar:
            h, w = im.shape
            if random.random() < 0.7:
                M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), 1.0)
                im = cv2.warpAffine(im, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
                mk = cv2.warpAffine(mk, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
            if random.random() < 0.7:
                a = 1 + random.uniform(-0.05, 0.05); b = 255 * random.uniform(-0.05, 0.05)
                im = cv2.convertScaleAbs(im, alpha=a, beta=b)
        return a_tensor(im), torch.from_numpy(mk.astype(np.float32)).unsqueeze(0)


def cargar(ciclos):
    partes = [leer_parte(c) for c in ciclos]
    imgs = np.concatenate([p[0] for p in partes]); masks = np.concatenate([p[1] for p in partes])
    idx = pd.concat([p[2] for p in partes], ignore_index=True)
    return imgs, masks, idx


def bucle(modelo, cargador, perdida, opt=None):
    modelo.train(opt is not None); total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for x, y in cargador:
            out = modelo(x); l = perdida(out, y)
            if opt is not None:
                opt.zero_grad(); l.backward(); opt.step()
            total += l.item() * len(x); n += len(x)
    return total / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ciclos", nargs="+", default=CICLOS)
    ap.add_argument("--nombre", default="unet_ciclos1a5")
    ap.add_argument("--max_epocas", type=int, default=14)
    ap.add_argument("--inicio", default=None, help="pesos de partida (ajuste fino)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fuerte", action="store_true", help="aumentos amplios de escala, giro y fotometría")
    ap.add_argument("--repetir_pseudo", type=int, default=1, help="veces que se repite cada cuadro pseudoetiquetado por época")
    a = ap.parse_args()
    torch.set_num_threads(2); sembrar()
    imgs, masks, idx = cargar(a.ciclos)
    if a.repetir_pseudo > 1 and (idx.parte == "Pseudo").any():
        extra = np.flatnonzero(idx.parte.to_numpy() == "Pseudo")
        rep = np.concatenate([np.arange(len(idx))] + [extra] * (a.repetir_pseudo - 1))
        imgs, masks, idx = imgs[rep], masks[rep], idx.iloc[rep].reset_index(drop=True)
    es_val = idx["video"].isin(VIDEOS_VALIDACION).to_numpy()
    if not es_val.any():           # con un solo ciclo no hay videos reservados: se usa el 10 % de videos
        vids = sorted(idx.video.unique()); es_val = idx.video.isin(vids[-1:]).to_numpy()
    print(f"entrenamiento: {(~es_val).sum()} cuadros | validación: {es_val.sum()} cuadros "
          f"(videos {sorted(idx.video[es_val].unique())})", flush=True)
    dl_tr = torch.utils.data.DataLoader(Cuadros(imgs[~es_val], masks[~es_val], True, a.fuerte), batch_size=16,
                                        shuffle=True, drop_last=True,
                                        generator=torch.Generator().manual_seed(SEMILLA))
    dl_va = torch.utils.data.DataLoader(Cuadros(imgs[es_val], masks[es_val], False), batch_size=32)
    modelo = UNetLigera()
    if a.inicio:
        modelo.load_state_dict(torch.load(a.inicio, map_location="cpu"))
    opt = torch.optim.Adam(modelo.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=2, factor=0.3, min_lr=1e-6)
    perdida, parada = DiceBCELoss(), EarlyStopper(patience=4)
    MODELS.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    mejor, hist = np.inf, []
    for ep in range(1, a.max_epocas + 1):
        t0 = time.time()
        l_tr = bucle(modelo, dl_tr, perdida, opt); l_va = bucle(modelo, dl_va, perdida)
        sch.step(l_va)
        if l_va < mejor:
            mejor = l_va; torch.save(modelo.state_dict(), MODELS / f"{a.nombre}.pt")
        hist.append(dict(epoca=ep, perdida_entrenamiento=l_tr, perdida_validacion=l_va,
                         lr=opt.param_groups[0]["lr"], segundos=round(time.time() - t0)))
        pd.DataFrame(hist).to_csv(OUT / f"curva_{a.nombre}.csv", index=False)
        print(hist[-1], flush=True)
        if parada.early_stop(l_va):
            break
    json.dump({"ciclos": a.ciclos, "inicio": a.inicio, "lr": a.lr, "aumento_fuerte": a.fuerte, "cuadros_entrenamiento": int((~es_val).sum()),
               "cuadros_validacion": int(es_val.sum()), "epocas": len(hist), "mejor_perdida_validacion": mejor},
              open(OUT / f"entrenamiento_{a.nombre}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
