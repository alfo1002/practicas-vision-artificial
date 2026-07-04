video_path = "C:\\Users\\LENOVO\\practicas vision artificial\\2_segmentacion\\park_detection.avi"

#video_path = "/content/park_detection.avi"

import cv2
import numpy as np
import matplotlib.pyplot as plt


# Abrir video
cap = cv2.VideoCapture(video_path)

# Crear sustractor de fondo
""" history=500
    Cuántos frames usa para aprender el fondo.
    Alto: fondo más estable, se adapta lento a cambios nuevos.
    Bajo: se adapta rápido, pero puede confundir objetos lentos con fondo.
    Con 500, estás priorizando estabilidad.
varThreshold=16
    Umbral de distancia estadística para decidir si un píxel pertenece al fondo o no.
    Bajo: más sensible, detecta más movimiento (también más ruido/falsos positivos).
    Alto: más conservador, menos ruido pero puede perder movimiento sutil.
    16 es un valor razonable de partida.
detectShadows=True
    Activa detección de sombras como clase separada.
    Útil porque evita que sombra y objeto se mezclen completamente.
    Pero en tu acumulación actual, las sombras también se suman (con menor intensidad si vienen como 127), lo que puede “contaminar” el mapa de actividad real. """
bg_subtractor = cv2.createBackgroundSubtractorMOG2(
    history=500,          # Número de frames usados para construir el fondo.
    varThreshold=1000,      # Sensibilidad para detectar cambios
    detectShadows=False,   # Detección de sombras
    )

heatmap_acumulado = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Inicializar acumulador si es la primera iteración -> Que tengan las mismas dimensiones (ancho y alto)
    if heatmap_acumulado is None:
        heatmap_acumulado = np.zeros_like(frame.shape[:2], dtype=np.float32)

    # Aplicar sustracción de fondo -> Las áreas en movimiento (objetos) se resaltan
    fgmask = bg_subtractor.apply(frame)

    # Acumular la máscara (convertida a float para evitar saturación)
    heatmap_acumulado = cv2.add(heatmap_acumulado, fgmask.astype(np.float32))

# Mostrar el mapa de calor
plt.imshow(heatmap_acumulado, cmap="hot")
plt.title("Heatmap acumulado")
plt.axis("off")
plt.show()

# Paso 2
# Normalizar el heatmap a rango 0-255
""" heatmap_norm = cv2.normalize(heatmap_acumulado, None, 0, 255, cv2.NORM_MINMAX)
heatmap_norm = np.uint8(heatmap_norm)

# Aplicar un colormap (por ejemplo, COLORMAP_VIRIDIS)
colored_heatmap = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_VIRIDIS)

# Visualización con matplotlib
plt.figure(figsize=(10,8))
plt.imshow(cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB))
plt.title("Heatmap Normalizado")
plt.axis("off")
plt.show() """