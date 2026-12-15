"""Figuras del informe, una por paso del análisis.  Uso:  python -m src.figuras  (después de src.evaluar)

01 Exploración: cómo se ve cada montaje de cámara.
02 Descriptivo: cuántas etiquetas manuales tiene cada montaje y cuánto cambia el brillo.
03 Modelo: Dice en montajes con y sin etiquetas manuales para los cuatro métodos.
04 Decisión: lo que entrega la red final (contorno sobre la imagen) y su velocidad.
"""
import json
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .config import CAMARA, DATA, FIG, MODELS, OUT, montaje_de
from .datos import leer_parte
from .evaluar import post_proceso, predecir_unet
from .modelos import UNetLigera

AZUL, NARANJA, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#9aa5b1"
TINTA, TINTA2, GRILLA = "#191919", "#666666", "#e6e6e6"
COLOR = {"Umbral clásico (Otsu)": AQUA, "DeepLabv3-ResNet50 (artículo)": NARANJA,
         "U-Net, solo etiquetas manuales": GRIS, "U-Net con destilación (final)": AZUL}
CORTO = {"pasiva HDR (Xiris)": "cámara pasiva", "láser activa (Cavitar)": "cámara con láser"}


def estilo():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "font.family": "DejaVu Sans",
        "axes.edgecolor": GRILLA, "axes.labelcolor": TINTA2, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": TINTA, "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.6,
        "xtick.color": TINTA2, "ytick.color": TINTA2, "legend.frameon": False})


def titulo(fig, texto):
    fig.suptitle(texto, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TINTA)


def cuadros_sin_anotar():
    """Un cuadro representativo (el del medio del video) por montaje, más el brillo de todos los cuadros."""
    z = zipfile.ZipFile(DATA / "cuadros_sin_anotar.zip")
    nombres = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    filas = []
    for n in nombres:
        v = int(n[1:4])
        im = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
        filas.append(dict(nombre=n, video=v, montaje=montaje_de(v), camara=CAMARA[v], brillo=float(im.mean())))
    return z, pd.DataFrame(filas)


def fig_exploracion(z, d):
    fig, axes = plt.subplots(3, 4, figsize=(11, 6.6))
    for ax, m in zip(axes.ravel(), range(1, 13)):
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        if m > 11:
            ax.text(0, 0.5, "Videos de deposición de acero\n(WAAM-ViD, Universidad de Cranfield).\n"
                    "Los cuadros se muestran sin\nprocesar, como los entrega la cámara.",
                    fontsize=8.5, color=TINTA2, va="center", transform=ax.transAxes)
            continue
        g = d[d.montaje == m]
        n = g.nombre.iloc[len(g) // 2]
        im = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE)
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"Montaje {m} · {CORTO[g.camara.iloc[0]]}", fontsize=9, loc="left", fontweight="normal")
    titulo(fig, "Once montajes y dos cámaras: la misma poza se ve muy distinta de un video a otro")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(FIG / "01_exploracion_montajes.png"); plt.close(fig)


def fig_descriptivo(d):
    etiq = pd.concat([leer_parte(f"Cycle_{c}")[2] for c in range(1, 6)])
    etiq = etiq[~etiq.video.isin([18, 69])]                        # los de validación no entrenan
    por_m = etiq.groupby("montaje").size().reindex(range(1, 12), fill_value=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    col = [AZUL if por_m[m] > 0 else NARANJA for m in por_m.index]
    a1.bar(por_m.index, por_m.values, color=col, width=0.65)
    for m, v in por_m.items():
        a1.text(m, v + 40, "0" if v == 0 else f"{v:,}".replace(",", "."), ha="center", fontsize=8,
                color=NARANJA if v == 0 else TINTA)
    a1.set_xticks(range(1, 12)); a1.set_xlabel("Montaje"); a1.set_ylabel("Cuadros con anotación manual")
    a1.set_title("Etiquetas manuales por montaje (entrenamiento)", fontsize=10); a1.grid(axis="x", visible=False)
    a1.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}".replace(",", "."))
    datos = [d[d.montaje == m].brillo for m in range(1, 12)]
    bp = a2.boxplot(datos, positions=range(1, 12), widths=0.6, patch_artist=True, showfliers=False)
    for caja, m in zip(bp["boxes"], range(1, 12)):
        caja.set_facecolor(AZUL if m <= 8 else AQUA); caja.set_edgecolor("white")
    for k in ("medians",):
        for l in bp[k]:
            l.set_color(TINTA)
    for k in ("whiskers", "caps"):
        for l in bp[k]:
            l.set_color(TINTA2)
    a2.set_xticks(range(1, 12)); a2.set_xlabel("Montaje"); a2.set_ylabel("Brillo medio del cuadro (0-255)")
    a2.set_title("Brillo de los cuadros por montaje", fontsize=10)
    a2.grid(axis="x", visible=False)
    fig.text(0.53, 0.01, "Azul: cámara pasiva. Verde: cámara con láser. 24 cuadros por video, 100 videos.",
             fontsize=7.5, color=TINTA2)
    sin = [m for m, v in por_m.items() if v == 0]
    titulo(fig, f"Los montajes {', '.join(map(str, sin[:-1]))} y {sin[-1]} no tienen ninguna etiqueta manual")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig(FIG / "02_descriptivo_etiquetas_brillo.png"); plt.close(fig)


def fig_modelo(res):
    nombres = list(COLOR)
    grupos = [("dice_mediana_montajes_vistos", "Montajes con etiquetas manuales\n(videos 5, 15, 25, 35, 45 y 90)"),
              ("dice_mediana_montajes_nuevos", "Montajes sin etiquetas manuales\n(videos 100 y 110)")]
    x = np.arange(len(grupos)); w = 0.2
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, n in enumerate(nombres):
        vals = [res[n][g] for g, _ in grupos]
        b = ax.bar(x + (i - 1.5) * w, vals, width=w - 0.02, color=COLOR[n], label=n)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=8.5, color=TINTA)
    ax.set_xticks(x, [t for _, t in grupos]); ax.set_ylim(0, 108); ax.set_ylabel("Dice mediano (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.5)
    f, o = res["U-Net con destilación (final)"], res["U-Net, solo etiquetas manuales"]
    titulo(fig, f"Con la destilación, la red pasa de {o['dice_mediana_montajes_nuevos']:.0f} a "
                f"{f['dice_mediana_montajes_nuevos']:.0f} de Dice en los montajes sin etiquetas")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "03_modelo_comparacion.png"); plt.close(fig)


def fig_decision(res):
    imgs, gts, idx = leer_parte("Test", 256, 320)
    ev = pd.read_csv(OUT / "evaluacion_por_cuadro.csv")
    u = ev[ev.metodo == "U-Net con destilación (final)"].set_index("clave")
    unet = UNetLigera(); unet.load_state_dict(torch.load(MODELS / "unet_destilada.pt", map_location="cpu")); unet.eval()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, v in zip(axes, (25, 90, 110)):
        cand = u[(u.video == v) & (u.area_px_real > 2000)]
        clave = cand.dice.sub(cand.dice.median()).abs().idxmin()        # cuadro típico, no el mejor
        k = idx.index[idx.clave == clave][0]
        m = post_proceso(predecir_unet(unet, imgs[k:k + 1])[0] > 0.5)
        rgb = cv2.cvtColor(imgs[k], cv2.COLOR_GRAY2RGB)
        cg, _ = cv2.findContours(gts[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cp, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cg, -1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.drawContours(rgb, cp, -1, (244, 114, 48), 2, cv2.LINE_AA)
        ax.imshow(rgb); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(f"Video {v} · {CORTO[CAMARA[v]]} · Dice {u.loc[clave, 'dice'] * 100:.0f}", fontsize=9,
                     loc="left", fontweight="normal")
    f = res["U-Net con destilación (final)"]; dl = res["DeepLabv3-ResNet50 (artículo)"]
    titulo(fig, f"Contorno de la poza en {f['ms_por_cuadro']:.0f} ms por cuadro en CPU "
                f"({dl['ms_por_cuadro'] / f['ms_por_cuadro']:.0f} veces más rápido que el modelo del artículo)")
    fig.text(0.01, 0.01, "Naranja: red final. Blanco: anotación del conjunto. Cuadros típicos de cada video de prueba, no los mejores. "
             "Imágenes WAAM-ViD (CC BY-NC-ND 4.0).", fontsize=7.5, color=TINTA2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92)); fig.savefig(FIG / "04_decision_contornos.png"); plt.close(fig)


def main():
    estilo(); FIG.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2)
    res = json.load(open(OUT / "resumen_evaluacion.json", encoding="utf-8"))
    z, d = cuadros_sin_anotar()
    fig_exploracion(z, d); fig_descriptivo(d); fig_modelo(res); fig_decision(res)
    print("figuras guardadas")


if __name__ == "__main__":
    main()
