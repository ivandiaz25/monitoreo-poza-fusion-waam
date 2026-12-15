# Visión por computador para monitorear la poza de fusión en manufactura aditiva por arco

**Segmentación de imágenes con una red liviana para CPU · Conjunto público WAAM-ViD (Universidad de Cranfield)**

[Probar la app](https://poza-fusion-waam.streamlit.app) · [Leer el caso de estudio](https://ivandiaz25.github.io/proyectos/vision-poza-fusion.html)

> **En dos minutos.** En la manufactura aditiva por arco (WAAM), el tamaño de la poza de metal fundido indica si el cordón se está depositando bien. César Ávila entrenó una red U-Net pequeña que dibuja el contorno de la poza y mide su ancho y largo en 13,5 ms por cuadro en un CPU de dos núcleos, 16 veces más rápido que el modelo publicado en el artículo de referencia (220 ms). La primera versión, entrenada solo con las etiquetas manuales, fallaba en los montajes de cámara sin anotar (Dice 75,9 %). Con destilación, es decir, usando el modelo grande del artículo para etiquetar 2.378 cuadros sin anotación, la red liviana llegó a 90,5 % en esos montajes y a 95,8 % en el total de la prueba, por encima del propio modelo del artículo (87,7 % y 95,6 %).

![Contornos de la red final](reports/figures/04_decision_contornos.png)

---

## 1. Problema

Una cámara apuntada a la poza de fusión permite vigilar el proceso sin detenerlo, pero alguien tiene que convertir cada imagen en números: área, largo y ancho de la poza. Hacerlo a mano es imposible a 25 cuadros por segundo, y un umbral de brillo simple falla porque el arco eléctrico satura la imagen.

El artículo de referencia (Kim et al., 2025) resuelve la segmentación con DeepLabv3-ResNet50, un modelo de 39,6 millones de parámetros que necesita GPU para trabajar en tiempo real. La pregunta práctica para un taller sin tarjeta gráfica es si un modelo lo bastante pequeño para un computador industrial común puede ser igual de preciso, también con cámaras y montajes que nadie anotó.

## 2. Datos

| | |
|---|---|
| Conjunto | WAAM-ViD, Universidad de Cranfield ([doi.org/10.57996/cran.ceres-2763](https://doi.org/10.57996/cran.ceres-2763)) |
| Artículo | Kim, K. W. et al. (2025). *WAAM-ViD: towards universal vision-based monitoring for wire arc additive manufacturing*. Frontiers in Manufacturing Technology 5. [doi.org/10.3389/fmtec.2025.1676365](https://doi.org/10.3389/fmtec.2025.1676365) |
| Licencia de los datos | CC BY-NC-ND 4.0. Los datos no se redistribuyen en este repositorio |
| Proceso | Arco de plasma con alambre ER70S-6 de 1,2 mm, 200 A |
| Videos | 110, con dos cámaras: pasiva HDR (80 videos) y con iluminación láser (30) |
| Cuadros anotados | 3.024 de entrenamiento (9.072 con las dos variantes aumentadas que exporta el conjunto) y 1.650 de prueba |

## 3. Proceso

**Exploración.** Los metadatos muestran que los videos se grabaron en bloques de diez con la misma calibración de cámara: hay 11 montajes. Cambian el ángulo, la distancia y la iluminación, así que la misma poza se ve muy distinta de un montaje a otro.

![Montajes](reports/figures/01_exploracion_montajes.png)

**Descriptivo.** Las anotaciones manuales se concentran en los primeros montajes. Los montajes 7, 8, 10 y 11 no tienen ningún cuadro anotado para entrenar (el 7 solo aparece en un video reservado para validación), y la cámara con láser produce cuadros mucho más oscuros: brillo medio de 36 a 44 frente a 55 a 76 en la cámara pasiva. Los videos de prueba 100 y 110 pertenecen a montajes sin etiquetas, así que miden qué pasa con una cámara nueva.

![Etiquetas y brillo por montaje](reports/figures/02_descriptivo_etiquetas_brillo.png)

**Modelo.** Se compararon cuatro métodos sobre los mismos 1.650 cuadros, con el mismo post-proceso (mayor región conexa y relleno de huecos) y contra la misma anotación:

1. Umbral clásico: reducción gamma (γ = 0,5) y umbral de Otsu.
2. DeepLabv3-ResNet50 con los pesos publicados por los autores y su entrada de 256 × 256.
3. U-Net de 1,9 millones de parámetros entrenada desde cero, solo con las etiquetas manuales (`src/entrenar.py`).
4. La misma U-Net después de la destilación (`src/pseudoetiquetar.py` y `src/entrenar.py --inicio ... --fuerte`).

La destilación funciona así: se extrajeron 24 cuadros de cada uno de 100 videos (se excluyeron los 8 de prueba y los 2 de validación), el modelo del artículo predijo su máscara y se descartaron las predicciones dudosas, aquellas cuya entropía total dividida por el área de la poza supera 0,5 bits por píxel o que tienen menos de 300 píxeles. Quedaron 2.378 cuadros de los 11 montajes. La U-Net partió de sus pesos anteriores y se ajustó 8 épocas con tasa de aprendizaje 3·10⁻⁴, con esos cuadros al doble de peso y con aumentos amplios de escala, giro, espejo, brillo, contraste, gamma, desenfoque y ruido.

En ambos entrenamientos la mejor época se eligió con dos videos completos reservados (18 y 69), no con cuadros al azar: los cuadros vecinos de un mismo video son casi idénticos y darían una cifra optimista.

![Comparación](reports/figures/03_modelo_comparacion.png)

## 4. Resultados

| | Umbral clásico | DeepLabv3 del artículo | U-Net, solo etiquetas manuales | U-Net con destilación |
|---|---:|---:|---:|---:|
| Parámetros | – | 39,6 M | 1,9 M | 1,9 M |
| Dice mediano | 32,8 % | 95,6 % | 95,2 % | **95,8 %** |
| Dice medio | 30,0 % | 93,3 % | 91,2 % | **93,9 %** |
| IoU medio | 18,5 % | 88,5 % | 85,6 % | **89,3 %** |
| Dice mediano, montajes con etiquetas | 34,8 % | 95,8 % | 95,5 % | **96,0 %** |
| Dice mediano, montajes sin etiquetas | 2,1 % | 87,7 % | 75,9 % | **90,5 %** |
| Error mediano del ancho de la poza | 152 % | 3,5 % | 4,1 % | **3,2 %** |
| Error mediano del largo de la poza | 31,6 % | 1,4 % | **1,2 %** | **1,2 %** |
| Tiempo por cuadro en CPU | 0,1 ms | 220 ms | 13,7 ms | 13,5 ms |

El Dice mediano que se obtuvo para el modelo del artículo (95,6 %) coincide con el cercano a 96 % que reportan sus autores, lo que confirma que la evaluación está bien montada. Que la red final supere a su maestro en los montajes sin etiquetas se explica por los aumentos amplios y por el filtro de pseudoetiquetas: la red aprende de las predicciones seguras del maestro y no de sus errores. El tiempo se midió con un cuadro a la vez, mediana de tres repeticiones de 150 cuadros.

## 5. Conclusiones

- **Para producción conviene la red liviana.** Con 13,5 ms por cuadro procesa en vivo un video de 25 a 30 cuadros por segundo sin tarjeta gráfica, y en esta prueba es tan precisa como el modelo grande o más.
- **Una cámara nueva no exige anotar a mano.** Basta grabar algunos videos con el montaje nuevo, dejar que el modelo grande los etiquete y repetir el ajuste. En los montajes sin etiquetas, el Dice pasó de 75,9 % a 90,5 %.
- **El umbral clásico no sirve.** El brillo del arco engaña a cualquier umbral global, y con la cámara láser falla por completo.

## 6. Limitaciones

- Los montajes sin etiquetas se evalúan con solo dos videos. La mejora es clara, pero su tamaño exacto es incierto.
- La destilación usó cuadros sin anotar de otros videos de esos mismos montajes (nunca de los videos de prueba). El resultado representa el caso de una cámara nueva de la que se grabó material previo, no el de una cámara nunca vista.
- Los errores del modelo maestro pasan a la red liviana; el filtro de incertidumbre los reduce, no los elimina.
- Las medidas están en píxeles. Pasarlas a milímetros requiere la calibración de cada cámara, que el conjunto incluye pero que este proyecto no aplicó.

## 7. Próximos pasos

- Usar la calibración de cada cámara para reportar el ancho en milímetros y compararlo con el perfilómetro.
- Medir cuántos cuadros sin anotar hacen falta para adaptar la red a un montaje nuevo.

## 8. Estructura del repositorio

```
monitoreo-poza-fusion-waam/
├── app/
│   ├── streamlit_app.py       app: imagen o video → máscara y geometría de la poza
│   └── ejemplos/              5 cuadros de prueba con su atribución
├── models/
│   ├── unet_ciclos1a5.pt      U-Net entrenada solo con etiquetas manuales
│   ├── unet_destilada.pt      U-Net final, después de la destilación
│   └── unet_poza.onnx         modelo final exportado para la app
├── reports/
│   ├── figures/
│   └── salidas/               métricas por cuadro y por video, curvas y resumen
└── src/
    ├── config.py              parámetros, montajes de cámara y videos de validación
    ├── preparar_datos.py      COCO de Roboflow → cuadros y máscaras 256x320
    ├── datos.py               lectura y reducción gamma
    ├── modelos.py             U-Net, DeepLabv3 del artículo y pérdida Dice + BCE
    ├── entrenar.py            entrenamiento desde cero o ajuste fino con aumentos amplios
    ├── pseudoetiquetar.py     el modelo del artículo etiqueta cuadros sin anotar (destilación)
    ├── evaluar.py             comparación de los cuatro métodos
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
3. Copiar `model_checkpoint/semantic_segmentation.pth` del conjunto a `data/` y empaquetar en `data/cuadros_sin_anotar.zip` 24 cuadros por video (nombres `v001_f00012.jpg`), sin los videos de prueba ni de validación.
4. Ejecutar:

```bash
pip install -r requirements-entrenamiento.txt
python -m src.entrenar        # unos 65 minutos en un CPU de 2 núcleos
python -m src.pseudoetiquetar # unos 40 minutos
python -m src.entrenar --ciclos Cycle_1 Cycle_2 Cycle_3 Cycle_4 Cycle_5 Pseudo --nombre unet_destilada \
       --inicio models/unet_ciclos1a5.pt --lr 3e-4 --max_epocas 8 --fuerte --repetir_pseudo 2   # unos 60 minutos
python -m src.evaluar
python -m src.figuras
python -m src.exportar_onnx
```

**Herramientas:** Python, PyTorch, OpenCV, ONNX Runtime, pandas, Matplotlib, Streamlit.

---

Autor: **César Iván Ávila Díaz** · [Portafolio](https://ivandiaz25.github.io) · [GitHub](https://github.com/ivandiaz25) · ci.avila.diaz@gmail.com

Código bajo licencia MIT. Datos e imágenes de WAAM-ViD: Kim et al. (2025), Universidad de Cranfield, CC BY-NC-ND 4.0.
