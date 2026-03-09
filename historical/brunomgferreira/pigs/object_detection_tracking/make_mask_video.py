import cv2
import os
import re

# Path to the directory with frames
frame_dir = "/home/up202207863/pigs/frames/1_Manual Record_2018-12-04 10-33-06_2018-12-04 10-45-42"
output_video_path = os.path.join(frame_dir, "compiled_video.mp4")

# Get list of all .jpg files matching pattern
frame_files = [f for f in os.listdir(frame_dir) if f.startswith("frame_") and f.endswith(".jpg")]

# Sort frames by the number in the filename (frame_000123.jpg → 123)
def extract_frame_number(filename):
    match = re.search(r"frame_(\d+)\.jpg", filename)
    return int(match.group(1)) if match else -1

frame_files.sort(key=extract_frame_number)

# Read first frame to get frame size
first_frame_path = os.path.join(frame_dir, frame_files[0])
first_frame = cv2.imread(first_frame_path)
height, width = first_frame.shape[:2]

# Define the video writer
fps = 30  # Adjust if you know the actual FPS
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# Write each frame to video
for frame_file in frame_files:
    frame_path = os.path.join(frame_dir, frame_file)
    frame = cv2.imread(frame_path)
    if frame is not None:
        video_writer.write(frame)
    else:
        print(f"Warning: Could not read {frame_file}")

video_writer.release()
print(f"Video saved to: {output_video_path}")
