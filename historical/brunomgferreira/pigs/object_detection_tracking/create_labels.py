import os
import cv2
from ultralytics import YOLO

videos_dir = "/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14"
parent_output_dir = "labels"

os.makedirs(parent_output_dir, exist_ok=True)

yolo_model = YOLO("/home/up202207863/pigs/yolo/runs/yolov8x_data_set_3_100_epochs/weights/best.pt")

img_counter = 0  # Counts total frames processed

# Iterate through all video files
for video_name in os.listdir(videos_dir):
    if not video_name.endswith((".mp4", ".avi", ".mov", ".mkv")):
        continue

    video_path = os.path.join(videos_dir, video_name)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Couldn't open video: {video_path}")
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{video_name} → total frames: {total_frames}")

    frame_index = 0

    yolo_output_dir = os.path.join(parent_output_dir, os.path.splitext(video_name)[0])
    os.makedirs(yolo_output_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inference
        yolo_results = yolo_model.predict(frame, save=False, conf=0.01)[0]
        boxes = yolo_results.boxes

        if boxes is not None and len(boxes) > 0:
            confidences = boxes.conf.cpu().numpy()
            sorted_indices = confidences.argsort()[::-1]

            # Prepare top 10 YOLO format boxes (normalized)
            yolo_boxes = []
            for idx in sorted_indices[:10]:
                x_center, y_center, width, height = boxes.xywhn[idx].cpu().numpy()
                yolo_boxes.append([0, x_center, y_center, width, height])  # class 0

            # Save to .txt
            label_filename = f"frame_{frame_index:06d}.txt"
            
            yolo_label_path = os.path.join(yolo_output_dir, label_filename)
            with open(yolo_label_path, "w") as f:
                for cls, x, y, w, h in yolo_boxes:
                    f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

            print(f"Saved frame {frame_index} → {label_filename}")
            img_counter += 1

        frame_index += 1

    cap.release()

print(f"\nDone! Total frames processed: {img_counter}")
