"""Lectura de los cuadros anotados y preprocesamiento.

`realzar` es la misma reducción gamma del repositorio WAAM-ViD que se usó en el
cuaderno 02 de la metodología adaptada.
"""
import zipfile

import cv2
import numpy as np
import pandas as pd

from .config import ALTO, ANCHO, DATA, GAMMA, montaje_de, CAMARA

TABLA_GAMMA = np.array([((i / 255.0) ** (1.0 / GAMMA)) * 255 for i in range(256)]).astype("uint8")


def realzar(gris: np.ndarray) -> np.ndarray:
    """Reducción gamma: oscurece el arco saturado y deja ver el borde de la poza."""
    return cv2.LUT(gris, TABLA_GAMMA)


def leer_parte(nombre: str, alto: int = ALTO, ancho: int = ANCHO):
    """Devuelve imágenes (N, alto, ancho) uint8, máscaras (N, alto, ancho) uint8 e índice."""
    archivo = DATA / ("Test.zip" if nombre == "Test" else f"{nombre}_v2.zip")
    z = zipfile.ZipFile(archivo)
    indice = pd.read_csv(z.open(f"{nombre}/indice.csv"))
    imgs, masks = [], []
    for clave in indice["clave"]:
        im = cv2.imdecode(np.frombuffer(z.read(clave + ".jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imdecode(np.frombuffer(z.read(clave + ".png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        if im.shape != (alto, ancho):
            im = cv2.resize(im, (ancho, alto), interpolation=cv2.INTER_AREA)
            mk = cv2.resize(mk, (ancho, alto), interpolation=cv2.INTER_NEAREST)
        imgs.append(im); masks.append(mk)
    indice["montaje"] = indice["video"].map(montaje_de)
    indice["camara"] = indice["video"].map(CAMARA)
    return np.stack(imgs), np.stack(masks), indice
