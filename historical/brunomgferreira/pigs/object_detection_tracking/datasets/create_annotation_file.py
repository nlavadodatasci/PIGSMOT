import os
import json

# Path to the directory containing images and labels
images_dir = '/home/up202207863/sam2/yolo_dataset_3/images'
labels_dir = '/home/up202207863/sam2/yolo_dataset_3/labels'
json_file = '/home/up202207863/sam2/yolo_dataset_3/yolo_dataset_3.iap'

# Define a function to read YOLO annotation files
def read_yolo_annotation(label_file):
    image_width = 1280
    image_height = 960
    
    annotations = []
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])

            # Calculate bounding box corners
            x_min = int((x_center - width / 2) * image_width)
            x_max = int((x_center + width / 2) * image_width)
            y_min = int((y_center - height / 2) * image_height)
            y_max = int((y_center + height / 2) * image_height)

            # Convert to segmentation format: [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]
            segmentation = [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]
            annotations.append({
                "segmentation": segmentation,
                "category_id": class_id + 1,
                "category_name": "Pig",
                "number": 1
            })
    return annotations

# Load the existing JSON data
with open(json_file, 'r') as f:
    data = json.load(f)

# Iterate over images and update annotations
for image in data['images']:
    image_file = image['file_name']
    label_file = os.path.join(labels_dir, os.path.splitext(image_file)[0] + '.txt')

    # Check if the label file exists
    if os.path.exists(label_file):
        annotations = read_yolo_annotation(label_file)
        
        for i, annotation in enumerate(annotations):
            annotation["number"] = i + 1  # Increment the number starting from 1
        
        image['annotations'] = {"Pig": annotations}

# Save the updated JSON data
with open(json_file, 'w') as f:
    json.dump(data, f, indent=4)

print(f"Updated annotations have been saved to {json_file}")