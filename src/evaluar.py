"""Evalúa los tres métodos sobre los 1.650 cuadros de prueba.  Uso:  python -m src.evaluar

1. Clásico: reducción gamma + umbral de Otsu + post-proceso.
2. DeepLabv3-ResNet50 del artículo (pesos publicados, entrada 256x256 como en evaluation.py).
3. UNetLigera entrenada solo con los cuadros anotados a mano (entrada 128x160).
4. La misma red después de la destilación: ajuste fino con los cuadros anotados más 2.378 cuadros
   que etiquetó el modelo del artículo, con aumentos amplios de escala, giro y fotometría.

Todas las máscaras se comparan a 256x320 contra la anotación del conjunto de datos, con el mismo
post-proceso (mayor región conexa + relleno) del cuaderno 02 de la metodología adaptada.
"""
import json, sys, time

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from .config import ALTO, ANCHO, MODELS, OUT
from .datos import leer_parte, realzar
from .entrenar import a_tensor
from .modelos import UNetLigera, deeplab_articulo

H, W = 256, 320
MEDIA, DESV = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
VIDEOS_MONTAJE_NUEVO = [100, 110]   # montajes sin ninguna etiqueta manual (la destilación sí vio cuadros sin anotar de otros videos de esos montajes)


def post_proceso(mask):
    """post_processing() del repositorio: mayor región conexa + relleno de huecos."""
    mask = np.where(mask >= 0.5, 1, 0)
    labels, n = ndi.label(mask)
    hist = np.histogram(labels.flat, bins=(n + 1), range=(-0.5, n + 0.5))[0]
    if len(hist) <= 1 or np.all(hist[1:] == 0):
        return mask.astype(np.uint8)
    mask = (labels != (np.argmax(hist[1:]) + 1)).astype(np.uint8)
    labels, n = ndi.label(mask)
    hist = np.histogram(labels.flat, bins=(n + 1), range=(-0.5, n + 0.5))[0]
    if len(hist) <= 1 or np.all(hist[1:] == 0):
        return mask
    return (labels != (np.argmax(hist[1:]) + 1)).astype(np.uint8)


def metricas(p, g):
    p, g = p.astype(bool), g.astype(bool)
    if not p.any() and not g.any():
        return dict(dice=1.0, iou=1.0, precision=1.0, recall=1.0)
    inter = (p & g).sum(); union = (p | g).sum()
    return dict(dice=2 * inter / (p.sum() + g.sum()), iou=inter / union,
                precision=inter / max(p.sum(), 1), recall=inter / max(g.sum(), 1))


def geometria(mask):
    """Largo y ancho de la poza en píxeles sobre sus ejes principales (no depende del ángulo)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return dict(largo_px=np.nan, ancho_px=np.nan, area_px=float(len(xs)))
    P = np.c_[xs, ys].astype(float); P -= P.mean(0)
    _, vec = np.linalg.eigh(np.cov(P.T))
    u, n = vec[:, 1], vec[:, 0]
    return dict(largo_px=float(np.ptp(P @ u) + 1), ancho_px=float(np.ptp(P @ n) + 1), area_px=float(len(xs)))


def predecir_clasico(img):
    g = realzar(img)
    _, m = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m.astype(np.float32)


@torch.no_grad()
def predecir_deeplab(modelo, imgs):
    x = np.stack([cv2.resize(realzar(i), (256, 256), interpolation=cv2.INTER_LINEAR) for i in imgs])
    x = np.repeat(x[..., None], 3, -1).astype(np.float32) / 255.0
    x = torch.from_numpy(((x - MEDIA) / DESV).astype(np.float32)).permute(0, 3, 1, 2)
    p = torch.sigmoid(modelo(x)["out"]).numpy()[:, 0]
    return np.stack([cv2.resize(pi, (W, H), interpolation=cv2.INTER_LINEAR) for pi in p])


@torch.no_grad()
def predecir_unet(modelo, imgs):
    x = np.stack([cv2.resize(i, (ANCHO, ALTO), interpolation=cv2.INTER_AREA) for i in imgs])
    p = torch.sigmoid(modelo(a_tensor(x))).numpy()[:, 0]
    return np.stack([cv2.resize(pi, (W, H), interpolation=cv2.INTER_LINEAR) for pi in p])


def tiempo_por_cuadro(fn, imgs, n=150, repeticiones=3):
    """Milisegundos por cuadro, un cuadro a la vez: mediana de varias repeticiones para no depender del ruido."""
    fn(imgs[:2])                                   # calentamiento
    medidas = []
    for _ in range(repeticiones):
        t = time.perf_counter()
        for i in range(n):
            fn(imgs[i:i + 1])
        medidas.append((time.perf_counter() - t) / n * 1000)
    return float(np.median(medidas))


def cargar_unet(nombre):
    m = UNetLigera(); m.load_state_dict(torch.load(MODELS / f"{nombre}.pt", map_location="cpu")); m.eval()
    return m


def main():
    torch.set_num_threads(2)
    imgs, gts, idx = leer_parte("Test", H, W)
    print(f"prueba: {len(imgs)} cuadros, videos {sorted(idx.video.unique())}", flush=True)
    unet0, unet1 = cargar_unet("unet_ciclos1a5"), cargar_unet("unet_destilada")
    deeplab = deeplab_articulo(MODELS.parent / "data" / "semantic_segmentation.pth")
    metodos = {
        "Umbral clásico (Otsu)": lambda b: np.stack([predecir_clasico(i) for i in b]),
        "DeepLabv3-ResNet50 (artículo)": lambda b: predecir_deeplab(deeplab, b),
        "U-Net, solo etiquetas manuales": lambda b: predecir_unet(unet0, b),
        "U-Net con destilación (final)": lambda b: predecir_unet(unet1, b),
    }
    filas, tiempos = [], {}
    for nombre, fn in metodos.items():
        tiempos[nombre] = tiempo_por_cuadro(fn, imgs)
        print(f"{nombre}: {tiempos[nombre]:.1f} ms por cuadro", flush=True)
        for i in range(0, len(imgs), 16):
            probs = fn(imgs[i:i + 16])
            for j, p in enumerate(probs):
                k = i + j
                m = post_proceso(p > 0.5)
                fila = dict(metodo=nombre, clave=idx.clave[k], video=int(idx.video[k]), montaje=int(idx.montaje[k]),
                            camara=idx.camara[k], **metricas(m, gts[k]))
                gp, gg = geometria(m), geometria(gts[k])
                fila.update({f"{c}_pred": v for c, v in gp.items()}); fila.update({f"{c}_real": v for c, v in gg.items()})
                filas.append(fila)
        print(f"  listo", flush=True)
    df = pd.DataFrame(filas)
    df["montaje_nuevo"] = df.video.isin(VIDEOS_MONTAJE_NUEVO)
    df.to_csv(OUT / "evaluacion_por_cuadro.csv", index=False)
    con_poza = df[df.area_px_real >= 20]
    resumen = {}
    for nombre, g in df.groupby("metodo", sort=False):
        c = con_poza[con_poza.metodo == nombre]
        err_ancho = (c.ancho_px_pred - c.ancho_px_real).abs() / c.ancho_px_real
        err_largo = (c.largo_px_pred - c.largo_px_real).abs() / c.largo_px_real
        resumen[nombre] = dict(
            ms_por_cuadro=round(tiempos[nombre], 1),
            dice_mediana=round(g.dice.median() * 100, 2), dice_media=round(g.dice.mean() * 100, 2),
            iou_media=round(g.iou.mean() * 100, 2),
            dice_mediana_montajes_vistos=round(g[~g.montaje_nuevo].dice.median() * 100, 2),
            dice_mediana_montajes_nuevos=round(g[g.montaje_nuevo].dice.median() * 100, 2),
            error_ancho_mediano_pct=round(err_ancho.median() * 100, 1),
            error_largo_mediano_pct=round(err_largo.median() * 100, 1))
        print(nombre, resumen[nombre], flush=True)
    por_video = (df.groupby(["metodo", "video", "montaje", "camara", "montaje_nuevo"], sort=False)
                 .dice.median().mul(100).round(2).reset_index())
    por_video.to_csv(OUT / "dice_por_video.csv", index=False)
    json.dump(resumen, open(OUT / "resumen_evaluacion.json", "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
