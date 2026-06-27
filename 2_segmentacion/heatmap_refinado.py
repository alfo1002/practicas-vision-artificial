import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


# Ruta del video (ajusta si cambias de archivo)
VIDEO_PATH = r"C:\Users\LENOVO\practicas vision artificial\2_segmentacion\store-aisle-detection.mp4"

# Parámetros principales del sustractor MOG2
HISTORY = 500
VAR_THRESHOLD = 16
DETECT_SHADOWS = True

# Parámetros de limpieza de ruido
MORPH_KERNEL_SIZE = 3
GAUSSIAN_BLUR_SIZE = 5


def generar_heatmap(video_path: str) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Genera un mapa de calor acumulado de movimiento.

    Retorna:
    - heatmap_float: acumulado en float32
    - heatmap_u8: heatmap normalizado en uint8 (0-255)
    - total_frames: cantidad de frames procesados
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"No existe el archivo de video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=HISTORY,
        varThreshold=VAR_THRESHOLD,
        detectShadows=DETECT_SHADOWS,
    )

    heatmap_acumulado = None
    total_frames = 0

    # Kernel pequeño para reducir ruido puntual sin perder forma de objetos
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1

        if heatmap_acumulado is None:
            # Matriz 2D (alto x ancho) para acumular intensidad de movimiento
            heatmap_acumulado = np.zeros(frame.shape[:2], dtype=np.float32)

        fgmask = bg_subtractor.apply(frame)

        # El valor 127 representa sombras en MOG2 cuando detectShadows=True.
        # Se excluyen para enfocar el heatmap en movimiento real.
        movimiento_binario = np.where(fgmask == 255, 255, 0).astype(np.uint8)

        # Limpieza: apertura elimina ruido pequeño; cierre rellena huecos.
        movimiento_limpio = cv2.morphologyEx(
            movimiento_binario, cv2.MORPH_OPEN, kernel, iterations=1
        )
        movimiento_limpio = cv2.morphologyEx(
            movimiento_limpio, cv2.MORPH_CLOSE, kernel, iterations=1
        )

        heatmap_acumulado = cv2.add(heatmap_acumulado, movimiento_limpio.astype(np.float32))

    cap.release()

    if heatmap_acumulado is None or total_frames == 0:
        raise RuntimeError("No se procesaron frames del video.")

    # Suavizado final para transiciones más naturales en el mapa de calor
    if GAUSSIAN_BLUR_SIZE > 1 and GAUSSIAN_BLUR_SIZE % 2 == 1:
        heatmap_acumulado = cv2.GaussianBlur(
            heatmap_acumulado, (GAUSSIAN_BLUR_SIZE, GAUSSIAN_BLUR_SIZE), 0
        )

    heatmap_u8 = cv2.normalize(
        heatmap_acumulado,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U,
    )

    return heatmap_acumulado, heatmap_u8, total_frames


def guardar_y_mostrar_resultados(
    heatmap_float: np.ndarray, heatmap_u8: np.ndarray, total_frames: int, video_path: str
) -> None:
    base_dir = os.path.dirname(video_path)
    out_gray = os.path.join(base_dir, "heatmap_refinado_gris.png")
    out_color = os.path.join(base_dir, "heatmap_refinado_color.png")

    cv2.imwrite(out_gray, heatmap_u8)

    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    cv2.imwrite(out_color, heatmap_color)

    print(f"Frames procesados: {total_frames}")
    print(f"Heatmap (gris) guardado en: {out_gray}")
    print(f"Heatmap (color) guardado en: {out_color}")
    print(
        "Rango acumulado float: "
        f"min={float(heatmap_float.min()):.2f}, max={float(heatmap_float.max()):.2f}"
    )

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.title("Heatmap refinado (hot)")
    plt.imshow(heatmap_u8, cmap="hot")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Heatmap refinado (jet)")
    plt.imshow(cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    heatmap_float, heatmap_u8, total_frames = generar_heatmap(VIDEO_PATH)
    guardar_y_mostrar_resultados(heatmap_float, heatmap_u8, total_frames, VIDEO_PATH)
