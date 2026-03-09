# sort.py (minimal implementation)
import numpy as np
from scipy.optimize import linear_sum_assignment

class Sort:
    def __init__(self, max_age=5, iou_threshold=0.3):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.next_id = 0

    def iou(self, bb_test, bb_gt):
        xx1 = np.maximum(bb_test[0], bb_gt[0])
        yy1 = np.maximum(bb_test[1], bb_gt[1])
        xx2 = np.minimum(bb_test[2], bb_gt[2])
        yy2 = np.minimum(bb_test[3], bb_gt[3])
        w = np.maximum(0., xx2 - xx1)
        h = np.maximum(0., yy2 - yy1)
        wh = w * h
        o = wh / ((bb_test[2]-bb_test[0])*(bb_test[3]-bb_test[1]) +
                  (bb_gt[2]-bb_gt[0])*(bb_gt[3]-bb_gt[1]) - wh)
        return o

    def update(self, detections):
        """
        detections: numpy array of detections [[x1,y1,x2,y2,conf], ...]
        Returns: numpy array [[x1,y1,x2,y2,track_id], ...]
        """
        self.frame_count += 1
        if len(self.trackers) == 0:
            # No existing trackers, create new ones for all detections
            for det in detections:
                self.trackers.append({'bbox': det[:4], 'id': self.next_id, 'age': 0, 'hits': 1})
                self.next_id += 1
            return np.array([[*t['bbox'], t['id']] for t in self.trackers])

        # Associate detections to existing trackers using IoU
        iou_matrix = np.zeros((len(self.trackers), len(detections)), dtype=np.float32)
        for t_idx, trk in enumerate(self.trackers):
            for d_idx, det in enumerate(detections):
                iou_matrix[t_idx, d_idx] = self.iou(trk['bbox'], det[:4])

        # Hungarian algorithm to assign detections to trackers
        row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # maximize IoU by minimizing negative IoU

        assigned_tracks = []
        assigned_detections = []
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= self.iou_threshold:
                assigned_tracks.append(r)
                assigned_detections.append(c)

        # Update matched trackers
        for t_idx in assigned_tracks:
            d_idx = col_ind[np.where(row_ind == t_idx)[0][0]]
            self.trackers[t_idx]['bbox'] = detections[d_idx][:4]
            self.trackers[t_idx]['age'] = 0
            self.trackers[t_idx]['hits'] += 1

        # Increment age for unmatched trackers
        unmatched_tracks = set(range(len(self.trackers))) - set(assigned_tracks)
        for t_idx in unmatched_tracks:
            self.trackers[t_idx]['age'] += 1

        # Delete dead trackers
        self.trackers = [t for t in self.trackers if t['age'] <= self.max_age]

        # Create new trackers for unmatched detections
        unmatched_detections = set(range(len(detections))) - set(assigned_detections)
        for d_idx in unmatched_detections:
            self.trackers.append({'bbox': detections[d_idx][:4], 'id': self.next_id, 'age': 0, 'hits': 1})
            self.next_id += 1

        # Return current tracked objects
        return np.array([[*t['bbox'], t['id']] for t in self.trackers])
