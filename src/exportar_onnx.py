"""Exporta la U-Net a ONNX para que la app no dependa de PyTorch.  Uso:  python -m src.exportar_onnx"""
import numpy as np
import onnxruntime as ort
import torch

from .config import ALTO, ANCHO, MODELS
from .modelos import UNetLigera

if __name__ == "__main__":
    m = UNetLigera(); m.load_state_dict(torch.load(MODELS / "unet_ciclos1a5.pt", map_location="cpu")); m.eval()
    x = torch.randn(1, 1, ALTO, ANCHO)
    ruta = MODELS / "unet_poza.onnx"
    torch.onnx.export(m, x, ruta, input_names=["imagen"], output_names=["logits"],
                      dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}}, opset_version=17, dynamo=False)
    s = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        dif = np.abs(s.run(None, {"imagen": x.numpy()})[0] - m(x).numpy()).max()
    print(f"ONNX guardado en {ruta.name}; diferencia máxima con PyTorch: {dif:.2e}")
