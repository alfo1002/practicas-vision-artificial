import cv2
import mediapipe as mp

# Inicializar Face Mesh de Mediapipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Capturar video de la webcam
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultados = face_mesh.process(frame_rgb)

    if resultados.multi_face_landmarks:
        for face_landmarks in resultados.multi_face_landmarks:
            # Obtener puntos clave de los ojos
            noise = face_landmarks.landmark[1]
            
            # Pasarla a coordenadas absolutas
            h, w, _ = frame.shape
            noise_coords = (int(noise.x * w), int(noise.y * h))

            # Dibujar los puntos clave
            cv2.circle(frame, noise_coords, 3, (255, 0, 0), -1)  # Punto medio

    cv2.imshow("Seguimiento de Mirada", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()