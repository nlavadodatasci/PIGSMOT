from ultralytics import YOLO

# Load the model
# model = YOLO("/home/up202207863/pigs/yolo/yolov8n.pt")
model = YOLO("/home/up202207863/pigs/yolo/yolov8x.pt")

# Train the model
model.train(
    data="/home/up202207863/pigs/yolo/datasets/yolo_dataset_3/data.yaml",
    epochs=100,
    patience=10,
    imgsz=1024,
    batch=8,
    project="/home/up202207863/pigs/yolo/runs/",
)
