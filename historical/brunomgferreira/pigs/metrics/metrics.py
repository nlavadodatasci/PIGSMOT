import numpy as np
from scipy.spatial.distance import cdist
from pycocotools import mask as mask_utils
from scipy.ndimage import center_of_mass
from scipy.optimize import linear_sum_assignment
import json
import os

video_folders = [
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 09-04-54_2018-12-04 09-17-31',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 09-17-31_2018-12-04 09-30-07',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 09-30-07_2018-12-04 09-42-44',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 09-42-44_2018-12-04 09-55-20',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 09-55-20_2018-12-04 10-07-55',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 10-07-55_2018-12-04 10-20-31',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 10-20-31_2018-12-04 10-33-06',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 10-33-06_2018-12-04 10-45-42',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 10-45-42_2018-12-04 10-58-20',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 10-58-20_2018-12-04 11-10-57',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 11-10-57_2018-12-04 11-23-35',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 11-23-35_2018-12-04 11-36-14',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 11-36-14_2018-12-04 11-48-51',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 11-48-51_2018-12-04 12-01-27',
 '/data/bioeng/pigs/videosPenA_2018_12_04_9h04_12h14/segmentations/1_Manual Record_2018-12-04 12-01-27_2018-12-04 12-14-03',
]

def extract_centroids(masks):
    centroids = {}
    for tid, mask in masks.items():
        cy, cx = center_of_mass(mask)
        centroids[tid] = np.array([cx, cy])
    return centroids

def match_track_ids(last_frame_masks, next_frame_masks):
    last_centroids = extract_centroids(last_frame_masks)
    next_centroids = extract_centroids(next_frame_masks)

    if not last_centroids or not next_centroids:
        return {}

    last_ids = list(last_centroids.keys())
    next_ids = list(next_centroids.keys())

    last_pts = np.stack([last_centroids[tid] for tid in last_ids])
    next_pts = np.stack([next_centroids[tid] for tid in next_ids])

    distances = cdist(last_pts, next_pts)

    row_ind, col_ind = linear_sum_assignment(distances)

    mapping = {
        last_ids[i]: next_ids[j]
        for i, j in zip(row_ind, col_ind)
    }

    return mapping

def load_masks(video_folder, frame_index='first'):
    json_files = [f for f in os.listdir(video_folder) if f.endswith('.json')]
    
    if not json_files:
        return {}
    
    json_files = sorted(json_files)
    
    if (frame_index == 'first' or frame_index == 'last'):
        json_file = json_files[0] if frame_index == 'first' else json_files[-1]   
    else:
        json_file = json_file[frame_index]
    
    json_path = os.path.join(video_folder, json_file)
    
    with open(json_path, 'r') as f:
        rle_list = json.load(f)

    masks = {}

    for idx, rle in enumerate(rle_list):
        rle_seg = rle["segmentation"]
        rle_copy = rle_seg.copy()
        rle_copy["counts"] = rle_copy["counts"].encode("ascii")
        masks[idx] = mask_utils.decode(rle_copy).astype(np.uint8)

    return masks

def map_track_ids(video_folders):
    track_id_mappings = {}
    
    for i in range(len(video_folders) - 1):
        vid_a = video_folders[i]
        vid_b = video_folders[i+1]

        last_frame_a = load_masks(vid_a, frame_index='last')
        first_frame_b = load_masks(vid_b, frame_index='first')

        mapping = match_track_ids(last_frame_a, first_frame_b)
        track_id_mappings[vid_b] = mapping
        
    return track_id_mappings

def save_centroids_positions(video_folders):
    track_id_mappings = map_track_ids(video_folders)
    centroid_positions = {}
    
    for original_id in range(10):
        current_track_id = original_id
        positions = []

        for video_folder in video_folders:
            # Get mapping once for this folder
            mapping = track_id_mappings.get(video_folder, {})
            current_track_id = mapping.get(current_track_id, current_track_id)

            json_files = sorted(f for f in os.listdir(video_folder) if f.endswith('.json'))
            for json_file in json_files:
                json_path = os.path.join(video_folder, json_file)
                with open(json_path, 'r') as f:
                    rle_list = json.load(f)

                # Fast check if current_track_id is within bounds
                if current_track_id >= len(rle_list):
                    continue

                rle = rle_list[current_track_id]
                rle_seg = rle["segmentation"]
                rle_copy = rle_seg.copy()
                rle_copy["counts"] = rle_copy["counts"].encode("ascii")

                mask = mask_utils.decode(rle_copy).astype(np.uint8)
                cy, cx = center_of_mass(mask)
                positions.append(np.array([cx, cy]))
            
            print(f"{current_track_id} : {video_folder}")
        centroid_positions[original_id] = positions
        
    output_dir = "/home/up202207863/pigs/metrics/centroid_outputs"
    os.makedirs(output_dir, exist_ok=True)

    for track_id, positions in centroid_positions.items():
        np.save(os.path.join(output_dir, f"centroids_{track_id}.npy"), np.array(positions))

def save_bounding_boxes_aux(original_id, video_folders, track_id_mappings):
    current_track_id = original_id
    all_coords = []

    for video_folder in video_folders:
        mapping = track_id_mappings.get(video_folder, {})
        current_track_id = mapping.get(current_track_id, current_track_id)

        json_files = sorted(f for f in os.listdir(video_folder) if f.endswith('.json'))
        for json_file in json_files:
            json_path = os.path.join(video_folder, json_file)
            with open(json_path, 'r') as f:
                rle_list = json.load(f)

            if current_track_id >= len(rle_list):
                continue

            rle = rle_list[current_track_id]
            rle_seg = rle["segmentation"]
            rle_copy = rle_seg.copy()
            rle_copy["counts"] = rle_copy["counts"].encode("ascii")

            mask = mask_utils.decode(rle_copy).astype(np.uint8)
            ys, xs = np.where(mask > 0)

            if len(xs) == 0 or len(ys) == 0:
                continue

            x_min, y_min = xs.min(), ys.min()
            x_max, y_max = xs.max(), ys.max()
            all_coords.append([x_min, y_min, x_max, y_max])

        print(f"{current_track_id} : {video_folder}")

    return original_id, all_coords

def save_bounding_boxes(video_folders):
    from concurrent.futures import ProcessPoolExecutor
    
    track_id_mappings = map_track_ids(video_folders)
    
    output_dir = "/home/up202207863/pigs/metrics/bbox_outputs"
    os.makedirs(output_dir, exist_ok=True)

    with ProcessPoolExecutor() as executor:
        # Use partial to fix the extra arguments
        futures = [
            executor.submit(save_bounding_boxes_aux, original_id, video_folders, track_id_mappings)
            for original_id in range(10)
        ]

        for future in futures:
            track_id, max_box = future.result()
            np.save(os.path.join(output_dir, f"bbox_{track_id}.npy"), np.array(max_box))

   
def get_movement_percentage(id):
    # Load positions (Nx2)
    positions = np.load(f"metrics/centroid_outputs/centroids_{id}.npy")

    # Number of frames
    n_frames = len(positions)

    # Calculate total movement
    if n_frames < 2:
        total_movement = 0.0
    else:
        distances = np.linalg.norm(positions[1:] - positions[:-1], axis=1)
        total_movement = np.sum(distances)

    # Keep the original movement percentage formula
    movement_percentage = (total_movement / n_frames) * 100

    # Updated prints
    print(f"Pig ID: {id}")
    print(f" - Number of frames: {n_frames}")
    print(f" - Total centroid movement: {total_movement:.2f} pixels")
    print(f" - Average movement per frame (scaled): {movement_percentage:.2f}%\n")

def get_time_eating(id):
    # Define the eating area as a rectangle
    # Format: (x_min, y_min, x_max, y_max)
    eating_area = (150, 40, 510, 185)

    # Load bounding boxes: shape (N_frames, 4)
    bboxes = np.load(f"metrics/bbox_outputs/bbox_{id}.npy")

    # Unpack eating area
    x1_e, y1_e, x2_e, y2_e = eating_area

    # Count intersection frames
    intersecting_frames = 0
    for bbox in bboxes:
        x1_b, y1_b, x2_b, y2_b = bbox
        # Check if bbox intersects with eating area
        if not (x2_b < x1_e or x1_b > x2_e or y2_b < y1_e or y1_b > y2_e):
            intersecting_frames += 1

    print(f"Pig ID: {id}")
    print(f" - Eating area: {eating_area}")
    print(f" - Number of frames intersecting eating area: {intersecting_frames}")
    print(f" - Time eating: {intersecting_frames / 30:.2f}s")
    print(f" - Percentage of time eating: {(intersecting_frames / len(bboxes)) * 100:.2f}%\n")

def get_metrics():   
    for i in range(0, 10):
        get_movement_percentage(i)
        get_time_eating(i)
        
get_metrics()