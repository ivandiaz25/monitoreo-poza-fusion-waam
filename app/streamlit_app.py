"""Segmentación de la poza de fusión en WAAM.  Ejecutar:  streamlit run app/streamlit_app.py"""
import time
from pathlib import Path
import tempfile

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
ALTO, ANCHO = 128, 160
TABLA_GAMMA = np.array([((i / 255.0) ** (1.0 / 0.5)) * 255 for i in range(256)]).astype("uint8")

st.set_page_config(page_title="Poza de fusión · WAAM", layout="wide")


@st.cache_resource
def sesion():
    return ort.InferenceSession(str(ROOT / "models" / "unet_poza.onnx"), providers=["CPUExecutionProvider"])


def post_proceso(mask):
    mask = mask.astype(np.uint8)
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    mayor = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return ndi.binary_fill_holes(lab == mayor).astype(np.uint8)


def segmentar(gris):
    h, w = gris.shape
    x = cv2.resize(cv2.LUT(gris, TABLA_GAMMA), (ANCHO, ALTO), interpolation=cv2.INTER_AREA)
    x = ((x.astype(np.float32) / 255.0 - 0.5) / 0.25)[None, None]
    t = time.perf_counter()
    logits = sesion().run(None, {"imagen": x})[0][0, 0]
    ms = (time.perf_counter() - t) * 1000
    prob = cv2.resize(1 / (1 + np.exp(-logits)), (w, h), interpolation=cv2.INTER_LINEAR)
    return post_proceso(prob > 0.5), ms


def superponer(gris, mascara):
    """Imagen original con la poza rellena en naranja translúcido y su contorno marcado."""
    rgb = cv2.cvtColor(gris, cv2.COLOR_GRAY2RGB)
    capa = rgb.copy(); capa[mascara > 0] = (244, 114, 48)
    out = cv2.addWeighted(capa, 0.35, rgb, 0.65, 0)
    cont, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    grosor = max(1, round(gris.shape[1] / 220))
    cv2.drawContours(out, cont, -1, (244, 114, 48), grosor, cv2.LINE_AA)
    return out


NOMBRES = {
    "camara_pasiva_video25": "Cámara pasiva · video 25",
    "camara_pasiva_video45": "Cámara pasiva · video 45",
    "camara_laser_video90": "Cámara con láser · video 90",
    "camara_laser_montaje_nuevo_video100": "Cámara con láser, montaje sin etiquetas · video 100",
    "camara_laser_montaje_nuevo_video110": "Cámara con láser, montaje sin etiquetas · video 110",
}


def geometria(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    P = np.c_[xs, ys].astype(float); P -= P.mean(0)
    _, vec = np.linalg.eigh(np.cov(P.T))
    largo, ancho = np.ptp(P @ vec[:, 1]) + 1, np.ptp(P @ vec[:, 0]) + 1
    return dict(area=len(xs), largo=largo, ancho=ancho, relacion=largo / ancho)


st.title("Segmentación de la poza de fusión en manufactura aditiva por arco")
st.caption("Red U-Net liviana entrenada con el conjunto público WAAM-ViD (Kim et al., 2025) y ajustada por destilación "
           "con el modelo del artículo para funcionar en montajes sin etiquetas. Corre en CPU, sin tarjeta gráfica.")

with st.sidebar:
    fuente = st.radio("Imagen", ["Ejemplo del conjunto de prueba", "Cargar imagen", "Cargar video"])
    ejemplos = [e for e in NOMBRES if (ROOT / "app" / "ejemplos" / f"{e}.jpg").exists()]

if fuente == "Cargar video":
    up = st.file_uploader("Video MP4 de la poza (se analizan hasta 300 cuadros)", type=["mp4", "avi", "mov"])
    if up is None:
        st.info("Cargue un video para ver la evolución del área y del ancho de la poza cuadro a cuadro.")
        st.stop()
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix) as tmp:
        tmp.write(up.read()); tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        filas, barra, k, ultimo = [], st.progress(0.0), 0, None
        while k < 300:
            ok, frame = cap.read()
            if not ok:
                break
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            m, ms = segmentar(gris)
            g = geometria(m); ultimo = (gris, m)
            filas.append(dict(tiempo_s=k / fps, ms=ms, **(g or dict(area=np.nan, largo=np.nan, ancho=np.nan, relacion=np.nan))))
            k += 1; barra.progress(k / 300)
        cap.release()
    df = pd.DataFrame(filas)
    if ultimo is not None:
        st.image(superponer(*ultimo), caption="Último cuadro analizado con la poza detectada", width=480)
    c1, c2, c3 = st.columns(3)
    c1.metric("Cuadros analizados", len(df))
    c2.metric("Tiempo medio por cuadro", f"{df.ms.mean():.0f} ms")
    c3.metric("Variación del ancho (CV)", f"{100 * df.ancho.std() / df.ancho.mean():.1f} %")
    for col, titulo in (("area", "Área de la poza (píxeles)"), ("ancho", "Ancho de la poza (píxeles)")):
        fig = go.Figure(go.Scatter(x=df.tiempo_s, y=df[col], mode="lines", line=dict(color="#257de0", width=2)))
        fig.update_layout(title=titulo, height=300, xaxis_title="Tiempo (s)", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    st.stop()

if fuente == "Cargar imagen":
    up = st.file_uploader("Imagen de la poza (JPG o PNG)", type=["jpg", "jpeg", "png"])
    if up is None:
        st.stop()
    gris = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
else:
    nombre = st.sidebar.selectbox("Ejemplo", ejemplos, format_func=NOMBRES.get)
    gris = cv2.imread(str(ROOT / "app" / "ejemplos" / f"{nombre}.jpg"), cv2.IMREAD_GRAYSCALE)

mascara, ms = segmentar(gris)
g = geometria(mascara)
a, b = st.columns(2)
a.image(gris, caption="Imagen de entrada", width="stretch", clamp=True)
b.image(superponer(gris, mascara), caption="Poza de fusión detectada (naranja)", width="stretch")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tiempo de inferencia", f"{ms:.0f} ms")
if g:
    c2.metric("Área", f"{g['area']:,} px".replace(",", "."))
    c3.metric("Largo × ancho", f"{g['largo']:.0f} × {g['ancho']:.0f} px")
    c4.metric("Relación largo / ancho", f"{g['relacion']:.2f}".replace(".", ","))
else:
    c2.warning("No se detectó una poza en la imagen.")
st.caption("Las medidas están en píxeles de la imagen. Pasarlas a milímetros requiere la calibración de la cámara.")
st.markdown("---")
st.markdown("Imágenes de ejemplo: conjunto WAAM-ViD, Universidad de Cranfield (CC BY-NC-ND 4.0), "
            "https://doi.org/10.57996/cran.ceres-2763 · Proyecto de portafolio de **César Iván Ávila Díaz** · "
            "[Código en GitHub](https://github.com/ivandiaz25/monitoreo-poza-fusion-waam)")
