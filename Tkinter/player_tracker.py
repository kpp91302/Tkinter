import cv2
import numpy as np
from ultralytics import YOLO

class PlayerTracker:
    def __init__(self, model_path, conf_threshold=0.5):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold

    def detect_players(self, frame):
        """
        Run YOLO player detection on frame.
        Returns list of bounding boxes in format [x1, y1, x2, y2].
        """
        results = self.model.predict(frame, conf=self.conf_threshold)[0]
        boxes = []
        for box in results.boxes:
            bbox = box.xyxy.cpu().numpy()[0]
            boxes.append(bbox.tolist())
        return boxes

    def project_player_positions(self, boxes, H):
        """
        Given bounding boxes and homography H, project player bottom-center points.
        Returns list of projected (x, y) tuples in bird's eye space.
        """
        projected_pts = []
        if H is None:
            return projected_pts

        for box in boxes:
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = y2  # bottom center of bbox
            pt = np.array([[[cx, cy]]], dtype=np.float32)
            proj = cv2.perspectiveTransform(pt, H)[0][0]
            projected_pts.append(tuple(proj))
        return projected_pts

    def detect_and_project(self, frame, H):
        """
        Convenience method: detect players and get projected points.
        Returns tuple: (list of bounding boxes, list of projected points)
        """
        boxes = self.detect_players(frame)
        projected_pts = self.project_player_positions(boxes, H)
        return boxes, projected_pts
