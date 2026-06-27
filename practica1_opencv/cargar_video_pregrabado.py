# Instalación (si no está instalada)
# pip install opencv-python matplotlib

# Importaciones necesarias
import cv2
import matplotlib.pyplot as plt

# Cargar un video desde archivo
video_path = "C:\\Users\\LENOVO\\practicas vision artificial\\practica1_opencv\\videoplayback.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("No se pudo abrir el video")
else:
    while True:
        # Capturar frame por frame
        ret, frame = cap.read()
        
        if not ret:
            print("No se pudo leer el frame")
            break
            
        # Mostrar el frame resultante
        cv2.imshow('Video CCTV', frame)
        
        # Salir si se presiona 'q'
        if cv2.waitKey(25) == ord('q'):
            break
            
    # Liberar el objeto de captura y cerrar ventanas
    cap.release()
    cv2.destroyAllWindows()