import os
import json
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
from pycocotools import mask as mask_utils

# Root directory containing video subfolders
root_dir = "/home/up202207863/pigs/labels_mask"

# Output directory
output_dir = "/home/up202207863/pigs/rle_json"
os.makedirs(output_dir, exist_ok=True)

# Process each video folder
for video_folder in tqdm(sorted(os.listdir(root_dir))):
    video_path = os.path.join(root_dir, video_folder)
    if not os.path.isdir(video_path):
        continue

    print(f"Processing video: {video_folder}")
    video_output_dir = os.path.join(output_dir, video_folder)
    os.makedirs(video_output_dir, exist_ok=True)

    # Gather all mask files
    mask_files = sorted(glob(os.path.join(video_path, "frame_*.png")))

    # Group mask files by frame (strip off the last _XXX)
    frames = {}
    for file_path in mask_files:
        filename = os.path.basename(file_path)
        frame_prefix = "_".join(filename.split("_")[:2])  # e.g. frame_000001
        frames.setdefault(frame_prefix, []).append(file_path)

    # Process each frame group
    for frame_id, file_list in frames.items():
        rle_list = []
        for mask_path in sorted(file_list):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            binary_mask = (mask > 0).astype(np.uint8)
            rle = mask_utils.encode(np.asfortranarray(binary_mask))

            # Store counts as ASCII for JSON compatibility
            rle_data = {
                "counts": rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"],
                "size": rle["size"],
            }
            rle_list.append(rle_data)

        # Save one JSON file per frame
        out_path = os.path.join(video_output_dir, f"{frame_id}.json")
        with open(out_path, "w") as f:
            json.dump(rle_list, f)
