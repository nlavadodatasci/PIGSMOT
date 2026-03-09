import cv2
import os
import random
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("./runs/detect/yolov8n_data_set_2_50_epochs/weights/best.pt")  

# Directory containing the video files
videos_dir = "/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14"
# videos_dir = "/data/bioeng/pigs/videosPenD_2018_11_26"
# videos_dir = "/data/bioeng/pigs/videosPenE_Cam5_2019_01_02"
# videos_dir = "/data/bioeng/pigs/novos_videos"

# Output file to store frames with incorrect number of boxes
output_file = "./bad_frames_yolov8n_data_set_2.txt"

# Open the output file in write mode
with open(output_file, "w") as f_out:
    # List all video files in the directory
    video_files = [f for f in os.listdir(videos_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]

    # Loop through each video file
    for video_file in video_files:
        video_path = os.path.join(videos_dir, video_file)

        # Open the video
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break  # End of video

            # Convert frame from BGR to RGB
            # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Run YOLO inference
            results = model(frame, conf=0.5)

            for r in results:
                num_boxes = len(r.boxes)
                if num_boxes != 10:
                    line = f"{video_file}, Frame: {frame_idx}, Boxes: {num_boxes}\n"
                    f_out.write(line)

            frame_idx += 1

        cap.release()

print(f"Finished processing. Results saved to {output_file}")