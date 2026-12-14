"""Figuras del informe.  Uso:  python -m src.figuras"""
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import FIG, MODELS, OUT
from .datos import leer_parte
from .evaluar import post_proceso, predecir_deeplab, predecir_unet
from .modelos import UNetLigera, deeplab_articulo

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"Umbral clásico (Otsu)": AQUA, "DeepLabv3-ResNet50 (artículo)": ORANGE, "U-Net liviana (este proyecto)": BLUE}


def estilo():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "font.family": "DejaVu Sans",
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False})


def fig_comparacion(res):
    nombres = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, clave, titulo, fmt in ((axes[0], "dice_mediana", "Dice mediano (%)", "{:.1f}"),
                                   (axes[1], "ms_por_cuadro", "Milisegundos por cuadro en CPU", "{:.1f}")):
        vals = [res[n][clave] for n in nombres]
        bars = ax.barh(nombres, vals, color=[COLOR[n] for n in nombres], height=0.55)
        for b, v in zip(bars, vals):
            ax.text(v * 1.01, b.get_y() + b.get_height() / 2, fmt.format(v).replace(".", ","), va="center", fontsize=9, color=INK)
        ax.set_title(titulo); ax.grid(axis="y", visible=False); ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.18)
    axes[1].set_yticklabels([])
    fig.text(0.01, 0.01, "1.650 cuadros de prueba de 8 videos no usados en el entrenamiento. CPU de 2 núcleos, un cuadro a la vez.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG / "comparacion_metodos.png"); plt.close(fig)


def fig_por_video():
    d = pd.read_csv(OUT / "dice_por_video.csv")
    vids = sorted(d.video.unique()); nombres = list(COLOR)
    x = np.arange(len(vids)); w = 0.27
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, n in enumerate(nombres):
        v = d[d.metodo == n].set_index("video").loc[vids, "dice"]
        ax.bar(x + (i - 1) * w, v, width=w - 0.03, color=COLOR[n], label=n)
    nuevos = d.drop_duplicates("video").set_index("video").loc[vids, "montaje_nuevo"].to_numpy()
    etiquetas = [f"Video {v}\n{'montaje nuevo' if nu else 'montaje visto'}" for v, nu in zip(vids, nuevos)]
    ax.set_xticks(x, etiquetas, fontsize=8)
    ax.axvline(4.5, color=INK2, lw=0.8, ls=":")
    ax.text(2, 103, "Cámara pasiva HDR", ha="center", fontsize=9, color=INK2)
    ax.text(6, 103, "Cámara con láser", ha="center", fontsize=9, color=INK2)
    ax.set_ylim(0, 110); ax.set_ylabel("Dice mediano (%)")
    ax.set_title("Desempeño por video de prueba", pad=28); ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, ncol=3)
    fig.tight_layout(); fig.savefig(FIG / "dice_por_video.png"); plt.close(fig)


def fig_curva():
    c = pd.read_csv(OUT / "curva_unet_ciclos1a5.csv")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(c.epoca, c.perdida_entrenamiento, color=BLUE, lw=2, marker="o", ms=4)
    ax.plot(c.epoca, c.perdida_validacion, color=ORANGE, lw=2, marker="o", ms=4)
    ax.legend(["Entrenamiento", "Validación (2 videos reservados)"], loc="upper right")
    ax.set_xticks(c.epoca); ax.set_xlim(0.5, c.epoca.max() + 0.5); ax.set_xlabel("Época"); ax.set_ylabel("Pérdida Dice + BCE")
    ax.set_title("Curva de entrenamiento de la U-Net liviana")
    fig.tight_layout(); fig.savefig(FIG / "curva_entrenamiento.png"); plt.close(fig)


def fig_ejemplos():
    imgs, gts, idx = leer_parte("Test", 256, 320)
    ev = pd.read_csv(OUT / "evaluacion_por_cuadro.csv")
    u = ev[ev.metodo == "U-Net liviana (este proyecto)"].set_index("clave")
    elegidos = []
    for v in (25, 90, 110):          # pasiva / láser con montaje visto / láser con montaje nuevo
        cand = u[(u.video == v) & (u.area_px_real > 2000)]
        elegidos.append(cand.dice.sub(cand.dice.median()).abs().idxmin())   # cuadro típico, no el mejor
    unet = UNetLigera(); unet.load_state_dict(torch.load(MODELS / "unet_ciclos1a5.pt", map_location="cpu")); unet.eval()
    deeplab = deeplab_articulo(MODELS.parent / "data" / "semantic_segmentation.pth")
    fig, axes = plt.subplots(3, 4, figsize=(11, 7))
    for fila, clave in enumerate(elegidos):
        k = idx.index[idx.clave == clave][0]
        mu = post_proceso(predecir_unet(unet, imgs[k:k + 1])[0] > 0.5)
        md = post_proceso(predecir_deeplab(deeplab, imgs[k:k + 1])[0] > 0.5)
        paneles = [(imgs[k], f"Video {idx.video[k]}"), (gts[k], "Anotación del conjunto"),
                   (mu, f"U-Net liviana · Dice {u.loc[clave, 'dice'] * 100:.1f} %"),
                   (md, f"DeepLabv3 del artículo · Dice {ev[(ev.clave == clave) & ev.metodo.str.startswith('DeepLab')].dice.iloc[0] * 100:.1f} %")]
        for c, (im, t) in enumerate(paneles):
            ax = axes[fila, c]; ax.imshow(im, cmap="gray", vmin=0, vmax=255 if c == 0 else 1)
            ax.set_title(t, fontsize=9, loc="left", fontweight="normal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.text(0.01, 0.005, "Cuadros de WAAM-ViD (Kim et al., 2025; Universidad de Cranfield, CC BY-NC-ND 4.0). "
             "Se muestra un cuadro típico de cada video, no el mejor.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(FIG / "ejemplos_segmentacion.png"); plt.close(fig)


def main():
    estilo(); FIG.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2)
    res = json.load(open(OUT / "resumen_evaluacion.json", encoding="utf-8"))
    fig_comparacion(res); fig_por_video(); fig_curva(); fig_ejemplos()
    print("figuras guardadas")


if __name__ == "__main__":
    main()
