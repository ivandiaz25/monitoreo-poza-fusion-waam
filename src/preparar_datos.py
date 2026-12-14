"""Prepara los cuadros anotados de WAAM-ViD para entrenar.

Uso (desde la carpeta donde se descomprimió el conjunto de datos):
    python -m src.preparar_datos ruta/Labelled_Frames.zip data/Test.zip Test
    python -m src.preparar_datos ruta/Labelled_Frames.zip data/Cycle_1_v2.zip Cycle_1
    ... (Cycle_2 a Cycle_5)

Lee las anotaciones COCO exportadas desde Roboflow (el campo `segmentation` viene como texto),
rasteriza los polígonos, reduce cada cuadro a 256x320 en escala de grises y guarda imagen,
máscara e índice en un zip liviano. Cada cuadro conserva su id de imagen porque Roboflow
exporta tres variantes aumentadas del mismo cuadro con el mismo nombre.
"""
import io, json, re, sys, zipfile

import cv2
import numpy as np

H, W = 256, 320


def main(src, dst, parte):
    z = zipfile.ZipFile(src)
    if parte == "Test":
        inner = zipfile.ZipFile(io.BytesIO(z.read("Labelled_Frames/Test.zip")))
    else:
        tr = zipfile.ZipFile(io.BytesIO(z.read("Labelled_Frames/Train.zip")))
        inner = zipfile.ZipFile(io.BytesIO(tr.read(f"Train/{parte}.zip")))
    jfile = [n for n in inner.namelist() if n.endswith(".json")][0]
    coco = json.loads(inner.read(jfile))
    prefix = jfile.rsplit("/", 1)[0] + "/" if "/" in jfile else ""
    anns = {}
    for a in coco["annotations"]:
        seg = json.loads(a["segmentation"]) if isinstance(a["segmentation"], str) else a["segmentation"]
        anns.setdefault(a["image_id"], []).extend(seg)
    out = zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED)
    rows = []
    for im in coco["images"]:
        img = cv2.imdecode(np.frombuffer(inner.read(prefix + im["file_name"]), np.uint8), cv2.IMREAD_GRAYSCALE)
        mask = np.zeros(img.shape, np.uint8)
        for poly in anns.get(im["id"], []):
            pts = np.array(poly, np.float32).reshape(-1, 2)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
        vid = int(re.search(r"video_(\d+)", im["file_name"]).group(1))
        frame = int(re.search(r"mp4-(\d+)", im["file_name"]).group(1))
        key = f"{parte}/v{vid:03d}_f{frame:05d}" + ("" if parte == "Test" else f"_i{im['id']:05d}")
        out.writestr(key + ".jpg", cv2.imencode(".jpg", cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA),
                                                [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        out.writestr(key + ".png", cv2.imencode(".png", cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST))[1].tobytes())
        rows.append(f"{key},{parte},{vid},{frame},{img.shape[1]},{img.shape[0]},{int(mask.sum())}")
    out.writestr(f"{parte}/indice.csv",
                 "clave,parte,video,cuadro,ancho_original,alto_original,pixeles_poza\n" + "\n".join(rows))
    out.close()
    print(parte, len(rows), "cuadros")


if __name__ == "__main__":
    main(*sys.argv[1:4])
