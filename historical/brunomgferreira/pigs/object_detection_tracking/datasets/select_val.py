import os
import shutil
import random

# Calculate number of files to move
n = int((1151 - 501) * 0.25)

# Directories
train_images_dir = "/home/up202207863/sam2/yolo_dataset_3/train/images"
train_labels_dir = "/home/up202207863/sam2/yolo_dataset_3/train/labels"
valid_images_dir = "/home/up202207863/sam2/yolo_dataset_3/valid/images"
valid_labels_dir = "/home/up202207863/sam2/yolo_dataset_3/valid/labels"

# Generate random list of frame numbers
random_numbers = random.sample(range(501, 1151), n)
print("Moving the following frames to validation set:", sorted(random_numbers))

# Move corresponding image and label files
for num in random_numbers:
    frame_id = str(num).zfill(6)
    filename = f"frame_{frame_id}"
    
    img_src = os.path.join(train_images_dir, filename + ".jpg")
    lbl_src = os.path.join(train_labels_dir, filename + ".txt")

    img_dst = os.path.join(valid_images_dir, filename + ".jpg")
    lbl_dst = os.path.join(valid_labels_dir, filename + ".txt")

    if os.path.exists(img_src) and os.path.exists(lbl_src):
        shutil.move(img_src, img_dst)
        shutil.move(lbl_src, lbl_dst)
    else:
        print(f"Warning: Missing files for {filename}")
