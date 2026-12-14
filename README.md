# Visión por computador para monitorear la poza de fusión en manufactura aditiva por arco

**Segmentación de imágenes con una red liviana para CPU · Conjunto público WAAM-ViD (Universidad de Cranfield)**

[Probar la app](https://poza-fusion-waam.streamlit.app) · [Leer el caso de estudio](https://ivandiaz25.github.io/proyectos/vision-poza-fusion.html)

> **En dos minutos.** En la manufactura aditiva por arco (WAAM), el tamaño de la poza de metal fundido indica si el cordón se está depositando bien. César Ávila entrenó una red U-Net pequeña que separa la poza del resto de la imagen y la comparó con el modelo publicado en el artículo de referencia, usando los mismos 1.650 cuadros de prueba. La red liviana alcanza un Dice mediano de 95,2 % frente a 95,6 % del modelo del artículo, con 20 veces menos parámetros, y procesa un cuadro en 14,5 ms en un CPU de dos núcleos, frente a 240 ms. Su punto débil quedó medido: con montajes de cámara que no vio en el entrenamiento, el Dice cae a 75,9 %.

![Comparación de métodos](reports/figures/comparacion_metodos.png)

---

## 1. Problema

Una cámara apuntada a la poza de fusión permite vigilar el proceso sin detenerlo, pero alguien tiene que convertir cada imagen en números: área, largo y ancho de la poza. Hacerlo a mano es imposible a 25 cuadros por segundo, y un umbral de brillo simple falla porque el arco eléctrico satura la imagen.

El artículo de referencia (Kim et al., 2025) resuelve la segmentación con DeepLabv3-ResNet50, un modelo de 39,6 millones de parámetros que necesita GPU para trabajar en tiempo real. Este proyecto responde una pregunta práctica para un taller sin tarjeta gráfica: **¿cuánta precisión se pierde con un modelo lo bastante pequeño para correr en un computador industrial común?**

## 2. Datos

| | |
|---|---|
| Conjunto | WAAM-ViD, Universidad de Cranfield ([doi.org/10.57996/cran.ceres-2763](https://doi.org/10.57996/cran.ceres-2763)) |
| Artículo | Kim, K. W. et al. (2025). *WAAM-ViD: towards universal vision-based monitoring for wire arc additive manufacturing*. Frontiers in Manufacturing Technology 5. [doi.org/10.3389/fmtec.2025.1676365](https://doi.org/10.3389/fmtec.2025.1676365) |
| Licencia de los datos | CC BY-NC-ND 4.0. Los datos no se redistribuyen en este repositorio |
| Proceso | Arco de plasma con alambre ER70S-6 de 1,2 mm, 200 A |
| Videos | 110, con dos cámaras: pasiva HDR (80 videos) y con iluminación láser (30) |
| Cuadros anotados | 9.072 de entrenamiento (3.024 cuadros más dos variantes aumentadas de cada uno) y 1.650 de prueba |

Los metadatos muestran que los videos se grabaron en bloques de diez con la misma calibración de cámara: hay 11 montajes distintos. Los cuadros de prueba vienen de 8 videos que no se usaron para entrenar. Dos de ellos (videos 100 y 110) pertenecen a montajes de la cámara láser que no tienen ningún video en el entrenamiento, así que sirven para medir qué pasa con una posición de cámara nueva.

## 3. Método

**Preparación.** `src/preparar_datos.py` lee las anotaciones COCO exportadas desde Roboflow, rasteriza los polígonos y reduce cada cuadro a 256 × 320 píxeles en escala de grises. Roboflow exporta tres variantes del mismo cuadro con el mismo nombre de archivo, así que cada cuadro conserva su identificador para no pisarse.

**Lo que se mantiene del artículo.** La reducción gamma (γ = 0,5) que oscurece el arco saturado, la pérdida Dice + entropía cruzada, los aumentos de rotación y brillo, y el post-proceso que conserva la mayor región conexa y rellena huecos.

**Lo que cambia:**

- **Modelo.** Una U-Net de 1,9 millones de parámetros, entrenada desde cero con entrada de 128 × 160, en lugar de DeepLabv3-ResNet50 preentrenada (39,6 millones).
- **Validación.** Para elegir la mejor época se reservaron dos videos completos (18 y 69), no cuadros al azar. Los cuadros vecinos de un mismo video son casi idénticos, y validar con ellos daría una cifra optimista.
- **Evaluación por montaje de cámara**, separando los montajes vistos de los nuevos.
- **Entrega.** El modelo se exportó a ONNX y la app corre con ONNX Runtime, sin PyTorch.

**Comparación justa.** Los tres métodos se evaluaron sobre los mismos 1.650 cuadros, con el mismo post-proceso y contra la misma anotación:

1. Umbral clásico: reducción gamma + umbral de Otsu.
2. DeepLabv3-ResNet50 con los pesos publicados por los autores, con su misma entrada de 256 × 256.
3. La U-Net de este proyecto.

![Curva de entrenamiento](reports/figures/curva_entrenamiento.png)

## 4. Resultados

| | Umbral clásico | DeepLabv3 del artículo | U-Net liviana |
|---|---:|---:|---:|
| Parámetros | – | 39,6 M | **1,9 M** |
| Dice mediano | 32,8 % | **95,6 %** | 95,2 % |
| Dice medio | 30,0 % | **93,3 %** | 91,2 % |
| IoU medio | 18,5 % | **88,5 %** | 85,6 % |
| Dice mediano, montajes vistos | 34,8 % | **95,8 %** | 95,5 % |
| Dice mediano, montajes nuevos | 2,1 % | **87,7 %** | 75,9 % |
| Error mediano del ancho de la poza | 152 % | **3,5 %** | 4,1 % |
| Error mediano del largo de la poza | 31,6 % | 1,4 % | **1,2 %** |
| Tiempo por cuadro en CPU | 0,1 ms | 240 ms | **14,5 ms** |

El Dice mediano que se obtuvo aquí para el modelo del artículo (95,6 %) coincide con el cercano a 96 % que reportan sus autores, lo que confirma que la evaluación está bien montada. El ancho y el largo se midieron en píxeles sobre los ejes principales de cada máscara y se compararon con los de la anotación.

![Dice por video](reports/figures/dice_por_video.png)

![Ejemplos](reports/figures/ejemplos_segmentacion.png)

## 5. Conclusiones

- **Con montajes de cámara conocidos, la red liviana rinde prácticamente igual que el modelo grande** (95,5 % frente a 95,8 %) y es 16 veces más rápida en CPU. A 14,5 ms por cuadro alcanza para procesar en vivo un video de 25-30 cuadros por segundo sin tarjeta gráfica.
- **El umbral clásico no sirve.** El brillo del arco engaña a cualquier umbral global, y con la cámara láser falla por completo.
- **El costo del modelo pequeño aparece al cambiar de cámara.** Con montajes nuevos de la cámara láser el Dice baja a 75,9 %, frente a 87,7 % del modelo preentrenado. Antes de usar la red liviana en una posición de cámara nueva conviene anotar algunos cuadros de esa posición y reentrenar.

## 6. Limitaciones

- Las medidas están en píxeles. Pasarlas a milímetros requiere la calibración de cada cámara, que el conjunto incluye pero que este proyecto no aplicó.
- La pérdida de validación seguía bajando en la última época (14). Con más cómputo, la red liviana probablemente mejoraría un poco.
- Solo hay dos videos de prueba con montaje nuevo. La caída medida es clara, pero su tamaño exacto es incierto.
- La anotación del conjunto es la referencia: el Dice mide el acuerdo con ella, no con la poza física.

## 7. Próximos pasos

- Afinar la U-Net con 20 a 50 cuadros anotados de cada montaje nuevo y medir cuánto se recupera.
- Usar la calibración de cada cámara para reportar el ancho en milímetros y compararlo con el perfilómetro.
- Probar un codificador preentrenado liviano (por ejemplo, MobileNet) para mejorar la generalización sin perder velocidad.

## 8. Estructura del repositorio

```
monitoreo-poza-fusion-waam/
├── app/
│   ├── streamlit_app.py       app: imagen o video → máscara y geometría de la poza
│   └── ejemplos/              3 cuadros de prueba con su atribución
├── models/
│   ├── unet_ciclos1a5.pt      pesos de PyTorch
│   └── unet_poza.onnx         modelo exportado para la app
├── reports/
│   ├── figures/
│   └── salidas/               métricas por cuadro y por video, curvas y resumen
└── src/
    ├── config.py              parámetros, montajes de cámara y videos de validación
    ├── preparar_datos.py      COCO de Roboflow → cuadros y máscaras 256x320
    ├── datos.py               lectura y reducción gamma
    ├── modelos.py             U-Net, DeepLabv3 del artículo y pérdida Dice + BCE
    ├── entrenar.py
    ├── evaluar.py             comparación de los tres métodos
    ├── exportar_onnx.py
    └── figuras.py
```

## 9. Cómo ejecutarlo

Solo la app (no necesita los datos):

```bash
git clone https://github.com/ivandiaz25/monitoreo-poza-fusion-waam.git
cd monitoreo-poza-fusion-waam
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Todo el flujo:

1. Descargar WAAM-ViD desde [doi.org/10.57996/cran.ceres-2763](https://doi.org/10.57996/cran.ceres-2763).
2. Generar los paquetes en `data/` con `src/preparar_datos.py` (instrucciones en el encabezado del archivo).
3. Copiar `model_checkpoint/semantic_segmentation.pth` del conjunto a `data/`.
4. Ejecutar:

```bash
pip install -r requirements-entrenamiento.txt
python -m src.entrenar        # unos 65 minutos en un CPU de 2 núcleos
python -m src.evaluar
python -m src.figuras
python -m src.exportar_onnx
```

**Herramientas:** Python, PyTorch, OpenCV, ONNX Runtime, pandas, Matplotlib, Streamlit.

---

Autor: **César Iván Ávila Díaz** · [Portafolio](https://ivandiaz25.github.io) · [GitHub](https://github.com/ivandiaz25) · ci.avila.diaz@gmail.com

Código bajo licencia MIT. Datos e imágenes de WAAM-ViD: Kim et al. (2025), Universidad de Cranfield, CC BY-NC-ND 4.0.
