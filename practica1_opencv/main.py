# Instalación (si no está instalada)
# pip install opencv-python matplotlib
# https://github.com/platzi/computer-vision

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

# Crear una copia de la imagen original
annotated_image = image.copy()

# Dibujar una línea
cv2.line(annotated_image, (50, 50), (200, 50), (255, 0, 0), 3)  # Azul en BGR

# Dibujar un rectángulo
cv2.rectangle(annotated_image, (100, 100), (300, 200), (0, 255, 0), 2)  # Verde en BGR

# Añadir texto
font = cv2.FONT_HERSHEY_SIMPLEX
cv2.putText(annotated_image, "Zona de alto tráfico", (100, 90), font, 0.7, (0, 0, 255), 2)  # Rojo en BGR

# Convertir para visualización
annotated_image_rgb = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

# Mostrar imagen anotada
plt.figure()
plt.title("Imagen con anotaciones")
plt.imshow(annotated_image_rgb)
plt.axis('off')
plt.show()