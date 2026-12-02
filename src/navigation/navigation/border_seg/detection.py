from typing import Tuple

import cv2
import numpy as np


class BorderDetector:
    def __init__(
        self,
        width_percent: float = 0.1,
        threshold: float = 20.0,
        box_width_percent: float = 0.1,
        box_distance_percent: float = 0.2,
    ) -> None:
        self.width_percent = width_percent
        self.threshold = threshold

        self.box_width_percent = box_width_percent
        self.box_distance_percent = box_distance_percent

    def _calculate_segment_params(self, mask: np.ndarray) -> dict:
        """
        Calculate segment parameters once for reuse

        Args:
            mask: Binary mask from lane detection

        Returns:
            Dictionary containing all calculated parameters
        """
        h, w = mask.shape
        cx, cy = w // 2, h // 2

        # Use configurable parameters for box dimensions and positioning
        h_strip = int(h * self.box_width_percent)  # Height of horizontal boxes
        v_strip = int(w * self.box_width_percent)  # Width of vertical boxes
        v_offset = int(h * self.box_distance_percent)  # Vertical distance from center
        h_offset = int(w * self.box_distance_percent)  # Horizontal distance from center

        return {
            "h": h,
            "w": w,
            "cx": cx,
            "cy": cy,
            "h_strip": h_strip,
            "v_strip": v_strip,
            "v_offset": v_offset,
            "h_offset": h_offset,
        }

    def get_parameter_info(self) -> str:
        """
        Get current parameter information as a formatted string

        Returns:
            Formatted string with current parameters
        """
        return (
            f"Box Width: {self.box_width_percent:.2f} | "
            f"Box Distance: {self.box_distance_percent:.2f} | "
            f"Threshold: {self.threshold:.1f}"
        )

    def update_box_parameters(self, box_width_percent: float = None, box_distance_percent: float = None):
        """
        Update box parameters for segmentation

        Args:
            box_width_percent: New width percentage for boxes (optional)
            box_distance_percent: New distance percentage from center (optional)
        """
        if box_width_percent is not None:
            self.box_width_percent = max(0.01, min(0.5, box_width_percent))  # Clamp between 1% and 50%
        if box_distance_percent is not None:
            self.box_distance_percent = max(0.05, min(0.4, box_distance_percent))  # Clamp between 5% and 40%

        print(
            f"Updated parameters: box_width={self.box_width_percent:.2f}, box_distance={self.box_distance_percent:.2f}"
        )

    def process_mask(self, mask: np.ndarray) -> Tuple[dict, dict]:
        """
        Process mask to calculate occupancy and border direction for each segment

        Args:
            mask: Binary mask from lane detection

        Returns:
            Tuple of (occupancy_dict, border_direction_dict)
        """
        # Calculate segment parameters once
        params = self._calculate_segment_params(mask)
        h, w, cx, cy = params["h"], params["w"], params["cx"], params["cy"]
        h_strip, v_strip = params["h_strip"], params["v_strip"]
        v_offset, h_offset = params["v_offset"], params["h_offset"]

        segments = {
            "top": (cy - v_offset - h_strip, cy - v_offset, cx - h_offset - v_strip, cx + h_offset + v_strip),
            "bottom": (cy + v_offset, cy + v_offset + h_strip, cx - h_offset - v_strip, cx + h_offset + v_strip),
            "left": (cy - v_offset - h_strip, cy + v_offset + h_strip, cx - h_offset - v_strip, cx - h_offset),
            "right": (cy - v_offset - h_strip, cy + v_offset + h_strip, cx + h_offset, cx + h_offset + v_strip),
        }

        occupancy = {}
        border_dir = {}
        for name, (y1, y2, x1, x2) in segments.items():
            # Ensure coordinates are within bounds
            y1, y2 = max(0, y1), min(h, y2)
            x1, x2 = max(0, x1), min(w, x2)

            seg_mask = mask[y1:y2, x1:x2]
            occ = np.mean(seg_mask > 0) * 100 if seg_mask.size > 0 else 0.0
            occupancy[name] = round(occ, 2)
            border_dir[name] = 0 if occ > self.threshold else np.inf

        return occupancy, border_dir

    def _draw_visualization(self, mask: np.ndarray, occupancy: dict, border_dir: dict) -> np.ndarray:
        """
        Draw visualization overlay on the mask showing segments and their occupancy

        Args:
            mask: Binary mask
            occupancy: Occupancy percentages for each segment
            border_dir: Border direction values for each segment

        Returns:
            Visualization image
        """
        # Convert mask to 3-channel image for visualization
        img = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # Calculate segment parameters once
        params = self._calculate_segment_params(mask)
        h, w, cx, cy = params["h"], params["w"], params["cx"], params["cy"]
        h_strip, v_strip = params["h_strip"], params["v_strip"]
        v_offset, h_offset = params["v_offset"], params["h_offset"]

        # Segment definitions with colors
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

        # Draw segments and labels
        for label, seg in segments.items():
            x1, y1, x2, y2 = seg["pos"]
            # Ensure coordinates are within bounds
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)

            cv2.rectangle(img, (x1, y1), (x2, y2), seg["color"], 2)

            # Calculate text position
            text_y = y1 - 10 if y1 - 10 > 10 else y1 + 20
            text_x = max(5, x1)  # Ensure text doesn't go off-screen

            # Format border direction value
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

        # Draw crosshair
        cv2.line(img, (cx, 0), (cx, h), (255, 255, 255), 1)
        cv2.line(img, (0, cy), (w, cy), (255, 255, 255), 1)
        cv2.circle(img, (cx, cy), 5, (255, 255, 255), -1)

        # Add parameter information overlay
        param_info = self.get_parameter_info()
        cv2.putText(img, param_info, (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Add box dimension indicators
        dimension_text = f"Box Size: {h_strip}x{v_strip} | Distance: {v_offset},{h_offset}"
        cv2.putText(img, dimension_text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        return img
