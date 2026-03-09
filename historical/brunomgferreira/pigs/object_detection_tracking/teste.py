import os
import cv2
import json
import numpy as np
from ultralytics import YOLO, SAM
from pycocotools import mask as mask_utils
from sort import Sort  # import your Sort class from above or from file

# Paths
videos_dir = "/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14"
output_dir = "/home/up202207863/pigs/tracking"
os.makedirs(output_dir, exist_ok=True)

# Load models
yolo_model = YOLO("/home/up202207863/pigs/yolo/runs/yolov8x_data_set_3_100_epochs/weights/best.pt")
sam_model = SAM("/home/up202207863/pigs/yolo/sam2.1_l.pt")

# selected_video_name = "1_Manual Record_2018-12-04 09-04-54_2018-12-04 09-17-31"

for video_name in sorted(os.listdir(videos_dir)):
    if not video_name.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
        continue

    # Process only selected video (remove this condition to process all)
    # if video_name.rsplit('.', 1)[0] != selected_video_name:
    #     continue

    video_path = os.path.join(videos_dir, video_name)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open video: {video_path}")
        continue

    print(f"Processing video: {video_name}")
    video_output_dir = os.path.join(output_dir, os.path.splitext(video_name)[0])
    os.makedirs(video_output_dir, exist_ok=True)

    tracker = Sort(max_age=5, iou_threshold=0.3)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection (no tracking)
        yolo_results = yolo_model.predict(frame, conf=0.01)[0]
        boxes = yolo_results.boxes

        if boxes is not None and len(boxes) > 0:
            # Extract detections: x1,y1,x2,y2,confidence
            detections = []
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy.cpu().numpy().flatten()
                conf = float(box.conf.cpu().numpy().item())
                detections.append([x1, y1, x2, y2, conf])

            # Keep only top 10 detections by confidence
            detections = sorted(detections, key=lambda x: x[4], reverse=True)[:10]
            detections_np = np.array(detections)

            # Update tracker with current detections
            tracked_objects = tracker.update(detections_np)

            bboxes = []
            track_ids = []
            for obj in tracked_objects:
                x1, y1, x2, y2, track_id = obj.astype(int)
                bboxes.append([x1, y1, x2, y2])
                track_ids.append(track_id)

            # Generate masks using SAM on tracked boxes
            sam_results = sam_model(frame, bboxes=bboxes, save=False, show=False)

            # Prepare RLE annotations for all tracked objects
            rle_annotations = []
            for mask, track_id in zip(sam_results[0].masks.data, track_ids):
                mask_np = mask.cpu().numpy()
                binary_mask = (mask_np > 0).astype(np.uint8)
                rle = mask_utils.encode(np.asfortranarray(binary_mask))
                rle["counts"] = rle["counts"].decode("utf-8")

                annotation = {
                    "frame_id": frame_idx,
                    "track_id": int(track_id),
                    "segmentation": rle
                }
                rle_annotations.append(annotation)

            # Save annotations for current frame
            json_path = os.path.join(video_output_dir, f"frame_{frame_idx:06d}.json")
            with open(json_path, "w") as f:
                json.dump(rle_annotations, f)

        frame_idx += 1

    cap.release()
    print(f"Completed processing video: {video_name}")

print("All videos have been processed and annotations saved.")
