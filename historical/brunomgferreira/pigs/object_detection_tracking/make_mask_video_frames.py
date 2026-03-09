import json
import numpy as np
import cv2
from pycocotools import mask as mask_utils
import os
import random

video_name = "1_Manual Record_2018-12-04 10-33-06_2018-12-04 10-45-42"

video_path = f"/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/{video_name}.mp4"
json_path = f"/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/{video_name}/"
output_path = f"/home/up202207863/pigs/frames/{video_name}/"

os.makedirs(output_path, exist_ok=True)

start_second = 420

# Open video and get FPS and total frames
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

start_frame = int(start_second * fps)

distinct_colors = [
    (255, 0, 0),     # red
    (0, 255, 0),     # green
    (0, 0, 255),     # blue
    (255, 255, 0),   # yellow
    (0, 255, 255),   # cyan
    (255, 0, 255),   # magenta
    (255, 128, 0),   # orange
    (128, 0, 255),   # purple
    (0, 128, 255),   # sky blue
    (128, 255, 0),   # lime
]

def get_color(idx):
    return distinct_colors[idx % len(distinct_colors)]

# Generate deterministic random color
def random_color(seed):
    random.seed(seed)
    return [random.randint(50, 255) for _ in range(3)]

# Loop over frames
for frame_num in range(start_frame, total_frames):
    json_file = os.path.join(json_path, f"frame_{frame_num:06d}.json")
    if not os.path.exists(json_file):
        print(f"Missing JSON for frame {frame_num}, skipping...")
        continue

    # Load segmentation
    with open(json_file, 'r') as f:
        rle_list = json.load(f)

    # Set video to correct frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret:
        print(f"Failed to read frame {frame_num}, skipping...")
        continue

    height, width = frame.shape[:2]
    color_mask = np.zeros((height, width, 3), dtype=np.uint8)

    for idx, rle in enumerate(rle_list):
        rle_seg = rle["segmentation"]
        rle_copy = rle_seg.copy()
        rle_copy["counts"] = rle_copy["counts"].encode("ascii")
        mask = mask_utils.decode(rle_copy).astype(np.uint8)

        color = get_color(idx)
        for c in range(3):
            color_mask[:, :, c] += mask * color[c]
            color_mask[:, :, c] = np.clip(color_mask[:, :, c], 0, 255)

    # Overlay mask
    overlayed = cv2.addWeighted(frame, 0.7, color_mask, 0.3, 0)

    # Save result
    out_file = os.path.join(output_path, f"frame_{frame_num:06d}.jpg")
    cv2.imwrite(out_file, overlayed)
    print(f"Saved overlayed frame to: {out_file}")

cap.release()
