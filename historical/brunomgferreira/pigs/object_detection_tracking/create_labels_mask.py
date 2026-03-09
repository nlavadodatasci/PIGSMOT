import os
import cv2
from ultralytics import YOLO, SAM

videos_dir = "/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14"
parent_output_dir = "labels_mask2"

os.makedirs(parent_output_dir, exist_ok=True)

yolo_model = YOLO("/home/up202207863/pigs/yolo/runs/yolov8x_data_set_3_100_epochs/weights/best.pt")
sam_model = SAM("/home/up202207863/pigs/yolo/sam2.1_l.pt")

img_counter = 0  # Counts total frames processed

finished_videos = [
    "1_Manual Record_2018-12-04 09-30-07_2018-12-04 09-42-44",
    "1_Manual Record_2018-12-04 10-07-55_2018-12-04 10-20-31",
]

# Iterate through all video files
for video_name in os.listdir(videos_dir):
    if not video_name.endswith((".mp4", ".avi", ".mov", ".mkv")):
        continue
    
    if video_name.replace(".mp4", "").replace(".avi", "").replace(".mov", "").replace(".mkv", "") in finished_videos:
        print(f"Skiping finished video: {video_name}")
        continue

    video_path = os.path.join(videos_dir, video_name)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Couldn't open video: {video_path}")
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{video_name} → total frames: {total_frames}")

    frame_index = 0

    sam_output_dir = os.path.join(parent_output_dir, os.path.splitext(video_name)[0])
    os.makedirs(sam_output_dir, exist_ok=True)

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
                x_min, y_min, x_max, y_max = boxes.xyxy[idx].cpu().numpy()
                yolo_boxes.append([x_min, y_min, x_max, y_max])

            sam_results = sam_model(frame, bboxes=yolo_boxes, save=False, show=False)
            
            for i, mask in enumerate(sam_results[0].masks.data):
                mask_np = mask.cpu().numpy()
                
                label_filename = f"frame_{frame_index:06d}_{i:03d}.png"
                sam_label_path = os.path.join(sam_output_dir, label_filename)
                
                binary_mask = mask_np.astype('uint8') * 255  # Convert to black/white
                cv2.imwrite(sam_label_path, binary_mask)

                print(f"Saved frame {frame_index} → {label_filename}")
            
            img_counter += 1

        frame_index += 1

    cap.release()

print(f"\nDone! Total frames processed: {img_counter}")
