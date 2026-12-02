from typing import Tuple

import cv2
import numpy as np


class BorderDetector:
    def __init__(self, width_percent: float = 0.1, threshold: float = 20.0) -> None:
        self.width_percent = width_percent
        self.threshold = threshold

    def process_mask(self, mask: np.ndarray) -> Tuple[dict, dict]:
        h, w = mask.shape
        cx, cy = w // 2, h // 2
        h_strip = int(h * self.width_percent)
        v_strip = int(w * self.width_percent)
        v_offset = int(h * 0.2)
        h_offset = int(w * 0.2)

        segments = {
            "top": (cy - v_offset - h_strip, cy - v_offset, cx - h_offset - v_strip, cx + h_offset + v_strip),
            "bottom": (cy + v_offset, cy + v_offset + h_strip, cx - h_offset - v_strip, cx + h_offset + v_strip),
            "left": (cy - v_offset - h_strip, cy + v_offset + h_strip, cx - h_offset - v_strip, cx - h_offset),
            "right": (cy - v_offset - h_strip, cy + v_offset + h_strip, cx + h_offset, cx + h_offset + v_strip),
        }

        occupancy = {}
        border_dir = {}
        for name, (y1, y2, x1, x2) in segments.items():
            y1, y2 = max(0, y1), min(h, y2)
            x1, x2 = max(0, x1), min(w, x2)

            seg_mask = mask[y1:y2, x1:x2]
            occ = np.mean(seg_mask > 0) * 100 if seg_mask.size > 0 else 0.0
            occupancy[name] = round(occ, 2)
            border_dir[name] = 0 if occ > self.threshold else np.inf

        return occupancy, border_dir

    def _draw_visualization(self, mask: np.ndarray, occupancy: dict, border_dir: dict) -> np.ndarray:
        img = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        h, w = mask.shape
        cx, cy = w // 2, h // 2
        h_strip = int(h * self.width_percent)
        v_strip = int(w * self.width_percent)
        v_offset = int(h * 0.2)
        h_offset = int(w * 0.2)

        segments = {
            "top": {
                "pos": (cx - h_offset - v_strip, cy - v_offset - h_strip, cx + h_offset + v_strip, cy - v_offset),
                "color": (0, 0, 255),
            },
            "bottom": {
                "pos": (cx - h_offset - v_strip, cy + v_offset, cx + h_offset + v_strip, cy + v_offset + h_strip),
                "color": (0, 165, 255),
            },
            "left": {
                "pos": (cx - h_offset - v_strip, cy - v_offset - h_strip, cx - h_offset, cy + v_offset + h_strip),
                "color": (0, 255, 0),
            },
            "right": {
                "pos": (cx + h_offset, cy - v_offset - h_strip, cx + h_offset + v_strip, cy + v_offset + h_strip),
                "color": (255, 0, 0),
            },
        }

        for label, seg in segments.items():
            x1, y1, x2, y2 = seg["pos"]
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)

            cv2.rectangle(img, (x1, y1), (x2, y2), seg["color"], 2)

            text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            text_x = max(5, x1)  # Ensure text doesn't go off-screen

            border_val = "INF" if border_dir[label] == np.inf else str(border_dir[label])

            cv2.putText(
                img,
                f"{label.upper()}: {occupancy[label]:.1f}% ({border_val})",
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                seg["color"],
                2,
            )

        cv2.line(img, (cx, 0), (cx, h), (255, 255, 255), 1)
        cv2.line(img, (0, cy), (w, cy), (255, 255, 255), 1)
        cv2.circle(img, (cx, cy), 5, (255, 255, 255), -1)

        return img
