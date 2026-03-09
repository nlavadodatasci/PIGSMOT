import os
import cv2
from ultralytics import YOLO

def print_equally_spaced_lines(filepath, num_lines=100):
    video_frames_dic = {}
    
    with open(filepath, "r") as f:
        lines = f.readlines()

    total_lines = len(lines)
    if total_lines == 0:
        print("The file is empty.")
        return

    # If fewer than requested lines, just print all
    if total_lines <= num_lines:
        for line in lines:
            print(line.strip())
        return

    # Compute step to pick lines evenly
    step = total_lines // num_lines

    for i in range(0, total_lines, step):
        line = lines[i].strip()

        parts = line.split(",")
        video_name = parts[0].strip()
        frame_part = parts[1].strip()

        # Extract the frame number
        try:
            frame_number = int(frame_part.split(":")[1].strip())
            if video_name not in video_frames_dic:
                video_frames_dic[video_name] = []
            video_frames_dic[video_name].append(frame_number)
        except (IndexError, ValueError):
            print(f"Could not parse line: {line}")
    
    return video_frames_dic

video_frames = print_equally_spaced_lines("bad_frames_yolov8n_data_set_2.txt", num_lines=500)

videos_dir = "/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14"
output_image_dir = "datasets/yolo_dataset_3/images"
output_label_dir = "datasets/yolo_dataset_3/labels"

os.makedirs(output_image_dir, exist_ok=True)
os.makedirs(output_label_dir, exist_ok=True)

model = YOLO("./runs/detect/yolov8n_data_set_2/weights/best.pt")

img_counter = 501

for video_name, frame_ids in video_frames.items():
    video_path = os.path.join(videos_dir, video_name)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Couldn't open video: {video_path}")
        continue

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{video_name} → total frames: {total}")

    for fid in frame_ids:
        if fid >= total:
            print(f"Frame {fid} out of range. Skipping.")
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()

        if not ret:
            print(f"Failed to read frame {fid}")
            continue

        # Save image
        img_filename = f"frame_{img_counter:06d}.jpg"
        img_path = os.path.join(output_image_dir, img_filename)
        cv2.imwrite(img_path, frame)

        # Run inference
        results = model.predict(frame, save=False, conf=0.5)[0]

        # Save YOLO annotation
        label_filename = img_filename.replace(".jpg", ".txt")
        label_path = os.path.join(output_label_dir, label_filename)

        with open(label_path, "w") as f:
            for box in results.boxes:
                cls = int(box.cls.item())
                x_center, y_center, width, height = box.xywhn[0]
                f.write(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

        print(f"Saved: {img_filename}")
        img_counter += 1

    cap.release()

print(f"\nDone! Total frames processed: {img_counter}")
