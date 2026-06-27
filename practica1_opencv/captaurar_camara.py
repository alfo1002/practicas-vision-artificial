# Instalación (si no está instalada)
# pip install opencv-python matplotlib

# Importaciones necesarias
import cv2
import matplotlib.pyplot as plt


# Iniciar la captura de video (0 para la primera cámara, 1 para la segunda, etc.)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("No se pudo abrir la cámara")
else:
    while True:
        # Capturar frame por frame
        ret, frame = cap.read()
        
        if not ret:
            print("No se pudo leer el frame")
            break
            
        # Mostrar el frame resultante
        cv2.imshow('Frame CCTV', frame)
        
        # Salir si se presiona 'q'
        if cv2.waitKey(1) == ord('q'):
            break
            
    # Liberar el objeto de captura y cerrar ventanas
    cap.release()
    cv2.destroyAllWindows()