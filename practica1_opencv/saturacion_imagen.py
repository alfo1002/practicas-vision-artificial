# Importaciones necesarias
import cv2
import matplotlib.pyplot as plt
import os

# Construir ruta relativa al archivo para evitar problemas por directorio actual
base_dir = os.path.dirname(__file__)
path = os.path.join(base_dir, "cctv_image.jpg")

# Cargar la imagen
image = cv2.imread(path)

# Verificar si la imagen se cargó correctamente
if image is None:
    print(f"No se pudo cargar la imagen: {path}")
    raise SystemExit(1)

import numpy as np

# Convertir a HSV
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Aumentar la saturación
hsv_image[:, :, 1] = hsv_image[:, :, 1] * 1.5  # Multiplicar el canal de saturación

# Asegurar que los valores estén dentro del rango válido
hsv_image[:, :, 1] = np.clip(hsv_image[:, :, 1], 0, 255)

# Convertir de vuelta a BGR y luego a RGB para visualización
saturated_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
saturated_image_rgb = cv2.cvtColor(saturated_image, cv2.COLOR_BGR2RGB)

# Mostrar imagen con saturación ajustada
plt.figure()
plt.title("Imagen con saturación ajustada")
plt.imshow(saturated_image_rgb)
plt.axis('off')
plt.show()

# Guardar la imagen procesada
cv2.imwrite("ajuste_saturacion.jpg", saturated_image)