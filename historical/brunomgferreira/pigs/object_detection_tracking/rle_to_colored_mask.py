import json
import numpy as np
import cv2
from pycocotools import mask as mask_utils
import random

# Path to RLE JSON file
json_path = "/home/up202207863/pigs/tracking/1_Manual Record_2018-12-04 09-04-54_2018-12-04 09-17-31/frame_000001.json"
output_path = "/home/up202207863/pigs/tracking/1_Manual Record_2018-12-04 09-04-54_2018-12-04 09-17-31/frame_000001_colored.png"

# Load RLE data
with open(json_path, "r") as f:
    rle_list = json.load(f)

height, width = rle_list[0]["segmentation"]["size"]
color_mask = np.zeros((height, width, 3), dtype=np.uint8)

# Generate random colors for each object
def random_color(seed):
    random.seed(seed)
    return [random.randint(50, 255) for _ in range(3)]

for idx, rle in enumerate(rle_list):
    rle_seg = rle["segmentation"]
    rle_copy = rle_seg.copy()
    rle_copy["counts"] = rle_copy["counts"].encode("ascii")
    mask = mask_utils.decode(rle_copy).astype(np.uint8)

    color = random_color(idx)  # deterministic but varied
    for c in range(3):
        color_mask[:, :, c] += mask * color[c]
        color_mask[:, :, c] = np.clip(color_mask[:, :, c], 0, 255)

# Save the colored mask image
cv2.imwrite(output_path, color_mask)
print(f"Saved colored mask to: {output_path}")
