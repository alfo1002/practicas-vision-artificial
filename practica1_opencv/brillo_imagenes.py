# Instalación (si no está instalada)
# pip install opencv-python matplotlib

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

# Ajustar brillo y contraste
contrast_factor = 1.2  # Mayor que 1 aumenta el contraste
brightness_value = 30  # Valor positivo aumenta el brillo

# Aplicar transformación
enhanced_image = cv2.convertScaleAbs(image, alpha=contrast_factor, beta=brightness_value)

# Convertir para visualización
enhanced_image_rgb = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2RGB)

# Mostrar imagen mejorada
plt.figure()
plt.title("Imagen con brillo y contraste ajustados")
plt.imshow(enhanced_image_rgb)
plt.axis('off')
plt.show()

# Guardar la imagen procesada
output_path = os.path.join(base_dir, "cctv_imagen_correccion.jpg")
cv2.imwrite(output_path, enhanced_image)