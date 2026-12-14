"""Parámetros del proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"            # paquetes generados por src/preparar_datos.py
MODELS = ROOT / "models"
OUT = ROOT / "reports" / "salidas"
FIG = ROOT / "reports" / "figures"

ALTO, ANCHO = 128, 160          # entrada del modelo liviano (la mitad de 256x320)
GAMMA = 0.5                     # misma reducción gamma del artículo
SEMILLA = 28                    # misma semilla del repositorio original
CICLOS = [f"Cycle_{k}" for k in range(1, 6)]
VIDEOS_VALIDACION = [18, 69]    # videos completos reservados para elegir la mejor época

# Montajes de cámara: los videos comparten calibración en bloques (ver metadatos).
MONTAJES = {1: range(1, 11), 2: range(11, 21), 3: range(21, 31), 4: range(31, 41),
            5: range(41, 51), 6: range(51, 61), 7: range(61, 71), 8: range(71, 81),
            9: range(81, 91), 10: range(91, 101), 11: range(101, 111)}
CAMARA = {**{v: "pasiva HDR (Xiris)" for v in range(1, 81)},
          **{v: "láser activa (Cavitar)" for v in range(81, 111)}}


def montaje_de(video: int) -> int:
    return next(k for k, r in MONTAJES.items() if video in r)
