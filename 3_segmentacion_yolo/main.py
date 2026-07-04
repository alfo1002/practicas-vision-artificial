# Descarga y uso de YOLO
# pip install ultralytics

from ultralytics import YOLO

model = YOLO("yolo11n-seg") # Descargara y cargara el modelo YOLOv11 para segmentación (o de tener descargado 'yolo11n-seg.pt')
model = YOLO("yolo26n-seg.pt") # Usarà el modelo ya descargado 'yolo26n-seg.pt' para segmentación