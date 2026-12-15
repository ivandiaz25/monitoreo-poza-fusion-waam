"""Destilación: el modelo grande del artículo etiqueta cuadros sin anotar.  Uso: python -m src.pseudoetiquetar

Toma los cuadros extraídos de 100 videos (se excluyen los 8 de prueba y los 2 de validación),
predice con DeepLabv3-ResNet50 (pesos publicados) y guarda solo las máscaras en las que el
maestro está seguro. La incertidumbre se mide como la entropía total de la máscara dividida por el
área de la poza: así un cuadro con una poza pequeña y un borde dudoso no pasa por "seguro" solo
porque casi toda la imagen es fondo. También se descartan máscaras de menos de 300 píxeles (arranque
o apagado del arco). El resultado tiene el mismo formato que los ciclos anotados.

Uso para cambiar solo el filtro sin volver a correr el maestro:  python -m src.pseudoetiquetar --refiltrar
"""
import argparse
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch

from .config import DATA, montaje_de
from .evaluar import post_proceso, predecir_deeplab
from .modelos import deeplab_articulo

UMBRAL_INCERTIDUMBRE = 0.5    # bits de entropía total por píxel de poza
AREA_MINIMA = 300             # píxeles, en cuadros de 256 x 320
PIXELES = 256 * 320


def entropia(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def refiltrar():
    """Aplica el filtro actual sobre las máscaras ya calculadas (el maestro tarda unos 40 minutos en CPU)."""
    ruta_csv = DATA.parent / "reports" / "salidas" / "pseudoetiquetas.csv"
    df = pd.read_csv(ruta_csv)
    df["incertidumbre"] = df.entropia * PIXELES / df.area.clip(lower=1)
    df["aceptado"] = (df.incertidumbre < UMBRAL_INCERTIDUMBRE) & (df.area >= AREA_MINIMA)
    viejo = zipfile.ZipFile(DATA / "Pseudo_v2.zip")
    contenido = {n: viejo.read(n) for n in viejo.namelist() if not n.endswith(".csv")}
    viejo.close()
    escribir(df, contenido)


def escribir(df, contenido):
    ok = df[df.aceptado]
    claves = [f"Pseudo/v{v:03d}_f{int(n.split('_f')[1][:5]):05d}" for v, n in zip(ok.video, ok.nombre)]
    out = zipfile.ZipFile(DATA / "Pseudo_v2.zip", "w", zipfile.ZIP_STORED)
    for c in claves:
        out.writestr(c + ".jpg", contenido[c + ".jpg"]); out.writestr(c + ".png", contenido[c + ".png"])
    idx = ok.assign(clave=claves, parte="Pseudo", cuadro=[int(n.split('_f')[1][:5]) for n in ok.nombre],
                    ancho_original=320, alto_original=256, pixeles_poza=ok.area)
    out.writestr("Pseudo/indice.csv", idx[["clave", "parte", "video", "cuadro", "ancho_original", "alto_original", "pixeles_poza"]].to_csv(index=False))
    out.close()
    df.to_csv(DATA.parent / "reports" / "salidas" / "pseudoetiquetas.csv", index=False)
    print(f"aceptados {len(ok)} de {len(df)} cuadros")
    print(df.groupby("montaje").aceptado.agg(["sum", "count"]).T.to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--refiltrar", action="store_true")
    if ap.parse_args().refiltrar:
        return refiltrar()
    torch.set_num_threads(2)
    src = zipfile.ZipFile(DATA / "cuadros_sin_anotar.zip")
    nombres = sorted(n for n in src.namelist() if n.endswith(".jpg"))
    maestro = deeplab_articulo(DATA / "semantic_segmentation.pth")
    contenido, filas = {}, []
    for i in range(0, len(nombres), 8):
        lote = nombres[i:i + 8]
        imgs = np.stack([cv2.imdecode(np.frombuffer(src.read(n), np.uint8), cv2.IMREAD_GRAYSCALE) for n in lote])
        probs = predecir_deeplab(maestro, imgs)
        for n, im, p in zip(lote, imgs, probs):
            h = float(entropia(p).mean())
            m = post_proceso(p > 0.5)
            vid = int(n[1:4]); cuadro = int(n.split("_f")[1][:5])
            rel = h * PIXELES / max(int(m.sum()), 1)
            aceptado = rel < UMBRAL_INCERTIDUMBRE and m.sum() >= AREA_MINIMA
            filas.append(dict(nombre=n, video=vid, montaje=montaje_de(vid), entropia=h, area=int(m.sum()),
                              incertidumbre=rel, aceptado=aceptado))
            if aceptado:
                clave = f"Pseudo/v{vid:03d}_f{cuadro:05d}"
                contenido[clave + ".jpg"] = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                contenido[clave + ".png"] = cv2.imencode(".png", m)[1].tobytes()
        if i % 400 == 0:
            print(f"{i}/{len(nombres)}", flush=True)
    escribir(pd.DataFrame(filas), contenido)

if __name__ == "__main__":
    main()
