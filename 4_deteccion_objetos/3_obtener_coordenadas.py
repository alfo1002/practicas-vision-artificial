import cv2
import tkinter as tk
from tkinter import filedialog

# Configurar tkinter (ocultar ventana principal)
root = tk.Tk()
root.withdraw()

# Seleccionar archivo
imagen_path = filedialog.askopenfilename(
    title="Selecciona una imagen",
    filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Todos los archivos", "*.*")]
)

if not imagen_path:
    exit()

imagen = cv2.imread(imagen_path)

def mostrar_coordenadas(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Coordenadas: x={x}, y={y}")
        cv2.circle(imagen, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(imagen, f"({x},{y})", (x+10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        cv2.imshow("Imagen interactiva", imagen)

cv2.imshow("Imagen interactiva", imagen)
cv2.setMouseCallback("Imagen interactiva", mostrar_coordenadas)
cv2.waitKey(0)
cv2.destroyAllWindows()