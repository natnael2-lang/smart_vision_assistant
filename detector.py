"""
detector.py  –  Object detection + spatial direction logic
===========================================================
Loads your exported NCNN model (or .pt fallback),
runs inference on each frame, and returns structured detections
with direction (LEFT / FRONT / RIGHT) and rough distance.

Usage:
    from detector import ObjectDetector
    det = ObjectDetector()
    results = det.detect(frame)   # numpy BGR frame
    for r in results:
        print(r["label"], r["direction"], r["distance"])
"""

import os
import time
import logging
from typing import List, Dict, Any

import cv2
import numpy as np

import config

log = logging.getLogger(__name__)


class ObjectDetector:

    def __init__(self):
        self.model = None
        self._load_model()
        self.frame_w = config.FRAME_WIDTH
        self.frame_h = config.FRAME_HEIGHT

    # ── Model loading ─────────────────────────────────────────

    def _load_model(self):
        try:
            from ultralytics import YOLO

            # Prefer NCNN (fastest on Pi ARM)
            if os.path.isdir(config.MODEL_PATH):
                log.info("Loading NCNN model from: %s", config.MODEL_PATH)
                self.model = YOLO(config.MODEL_PATH, task="detect")
                log.info("NCNN model loaded ✓")

            # Fallback to .pt
            elif os.path.isfile(config.MODEL_PT_FALLBACK):
                log.warning("NCNN model not found; loading .pt fallback (slower)")
                self.model = YOLO(config.MODEL_PT_FALLBACK)
                log.info(".pt model loaded ✓")

            else:
                raise FileNotFoundError(
                    f"No model found at {config.MODEL_PATH} or {config.MODEL_PT_FALLBACK}"
                )

        except Exception as e:
            log.error("Model load failed: %s", e)
            raise

    # ── Public API ────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run inference on a BGR frame.

        Returns a list of dicts:
            {
                "label":     str,    e.g. "person"
                "confidence": float, e.g. 0.87
                "direction": str,    "left" | "front" | "right"
                "distance":  str,    "very close" | "nearby" | "far away"
                "bbox":      tuple,  (x1, y1, x2, y2) in pixels
            }
        """
        if self.model is None:
            return []

        h, w = frame.shape[:2]
        self.frame_w = w
        self.frame_h = h

        try:
            results = self.model.predict(
                source=frame,
                imgsz=config.INFERENCE_SIZE,
                conf=config.CONFIDENCE_THRESHOLD,
                iou=config.NMS_IOU_THRESHOLD,
                verbose=False,
            )
        except Exception as e:
            log.warning("Inference error: %s", e)
            return []

        detections = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            conf   = float(boxes.conf[i].item())
            xyxy   = boxes.xyxy[i].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy

            label     = self._class_name(cls_id)
            direction = self._get_direction(x1, x2, w)
            distance  = self._get_distance(y1, y2, h)

            detections.append({
                "label":      label,
                "confidence": round(conf, 2),
                "direction":  direction,
                "distance":   distance,
                "bbox":       (x1, y1, x2, y2),
            })

        # Sort by confidence descending
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    # ── Direction & distance ──────────────────────────────────

    def _get_direction(self, x1: int, x2: int, frame_w: int) -> str:
        """Divide frame into thirds; return direction of bbox centre."""
        center_x = (x1 + x2) / 2
        ratio = center_x / frame_w
        if ratio < config.LEFT_BOUNDARY:
            return "left"
        elif ratio > config.RIGHT_BOUNDARY:
            return "right"
        else:
            return "front"

    def _get_distance(self, y1: int, y2: int, frame_h: int) -> str:
        """Estimate distance from bbox height relative to frame height."""
        height_ratio = (y2 - y1) / frame_h
        if height_ratio > config.DISTANCE_NEAR:
            return "very close"
        elif height_ratio > config.DISTANCE_MEDIUM:
            return "nearby"
        else:
            return "far away"

    def _class_name(self, cls_id: int) -> str:
        if 0 <= cls_id < len(config.CLASS_NAMES):
            return config.CLASS_NAMES[cls_id]
        return f"object_{cls_id}"

    # ── Debug overlay ─────────────────────────────────────────

    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw bounding boxes on frame for debugging (not used in production)."""
        out = frame.copy()
        color_map = {"left": (255, 100, 0), "front": (0, 200, 0), "right": (0, 100, 255)}

        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            color = color_map.get(d["direction"], (200, 200, 200))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{d['label']} {d['direction']} ({d['confidence']:.0%})"
            cv2.putText(out, label, (x1, max(y1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return out


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    det = ObjectDetector()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    print("Press Q to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.time()
        dets = det.detect(frame)
        ms  = (time.time() - t0) * 1000
        print(f"{ms:.0f}ms | {[d['label']+' '+d['direction'] for d in dets]}")

        out = det.draw_detections(frame, dets)
        cv2.imshow("SmartVision - detector test", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
