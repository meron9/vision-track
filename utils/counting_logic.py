"""
utils/counting_logic.py
------------------------
ROI-based person counting using supervision PolygonZone (rectangle).

Default rectangle covers the center of the frame and tracks
people entering / exiting the zone using tracker IDs.
"""

import logging
from typing import Optional, Set, Tuple

import cv2
import numpy as np
import supervision as sv

logger = logging.getLogger("visiontrack.counting")


# Default rectangle margins (ratio of frame dimensions)
DEFAULT_LEFT   = 0.10
DEFAULT_TOP    = 0.15
DEFAULT_RIGHT  = 0.90
DEFAULT_BOTTOM = 0.85

# Colors (BGR)
COLOR_RECT  = (0, 220, 120)   # green border
COLOR_IN    = (0, 255, 128)   # green text
COLOR_OUT   = (0, 160, 255)   # orange text
COLOR_FILL  = (0, 200, 100)   # semi-transparent fill


class RectangleROICounter:
    """
    Counts people entering and exiting a fixed rectangular zone.

    Uses sv.PolygonZone to detect which tracked persons are inside
    the rectangle each frame, then computes entry/exit deltas.
    """

    def __init__(
        self,
        frame_w: int = 1280,
        frame_h: int = 720,
        left_ratio: float = DEFAULT_LEFT,
        top_ratio: float = DEFAULT_TOP,
        right_ratio: float = DEFAULT_RIGHT,
        bottom_ratio: float = DEFAULT_BOTTOM,
    ):
        """
        Args:
            frame_w / frame_h : actual frame dimensions
            left/top/right/bottom_ratio : rectangle edges as fraction of frame size
        """
        self.frame_w = frame_w
        self.frame_h = frame_h

        self.left   = int(frame_w * left_ratio)
        self.top    = int(frame_h * top_ratio)
        self.right  = int(frame_w * right_ratio)
        self.bottom = int(frame_h * bottom_ratio)

        # Build rectangle as a 4-point polygon
        self._polygon = np.array([
            [self.left,  self.top],
            [self.right, self.top],
            [self.right, self.bottom],
            [self.left,  self.bottom],
        ])

        self._zone = sv.PolygonZone(polygon=self._polygon)

        # Tracking state
        self._inside_ids: Set[int] = set()
        self._in_count:  int = 0
        self._out_count: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def trigger(self, detections: sv.Detections) -> Tuple[int, int]:
        """
        Update counts based on current detections.

        Returns:
            (in_count, out_count) cumulative totals
        """
        if detections is None or len(detections) == 0:
            return self._in_count, self._out_count

        try:
            mask = self._zone.trigger(detections=detections)
        except Exception as e:
            logger.warning(f"[RectangleROICounter] zone trigger error: {e}")
            return self._in_count, self._out_count

        if detections.tracker_id is None:
            return self._in_count, self._out_count

        all_ids     = set(int(tid) for tid in detections.tracker_id)
        current_ids = set(int(tid) for tid, inside in zip(detections.tracker_id, mask) if inside)

        # IDs that just entered the zone
        entered = current_ids - self._inside_ids
        # IDs that just left the zone (were inside, are now tracked but outside)
        exited  = self._inside_ids & (all_ids - current_ids)

        self._in_count  += len(entered)
        self._out_count += len(exited)
        self._inside_ids = current_ids

        return self._in_count, self._out_count

    def annotate(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw the rectangle zone onto the frame.

        Args:
            frame: BGR numpy array

        Returns:
            Annotated frame
        """
        # Semi-transparent fill
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (self.left, self.top),
            (self.right, self.bottom),
            COLOR_FILL, -1
        )
        cv2.addWeighted(overlay, 0.08, frame, 0.92, 0, frame)

        # Rectangle border
        cv2.rectangle(
            frame,
            (self.left, self.top),
            (self.right, self.bottom),
            COLOR_RECT, 2
        )

        # Corner markers for a premium look
        corner_len = 18
        thickness  = 3
        corners = [
            (self.left,  self.top),
            (self.right, self.top),
            (self.right, self.bottom),
            (self.left,  self.bottom),
        ]
        directions = [
            ((1, 0), (0, 1)),
            ((-1, 0), (0, 1)),
            ((-1, 0), (0, -1)),
            ((1, 0),  (0, -1)),
        ]
        for (cx, cy), ((dx1, dy1), (dx2, dy2)) in zip(corners, directions):
            cv2.line(frame, (cx, cy), (cx + dx1 * corner_len, cy + dy1 * corner_len), COLOR_RECT, thickness)
            cv2.line(frame, (cx, cy), (cx + dx2 * corner_len, cy + dy2 * corner_len), COLOR_RECT, thickness)

        # "ROI" label
        cv2.putText(
            frame, "ROI",
            (self.left + 8, self.top + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            COLOR_RECT, 2, cv2.LINE_AA
        )

        return frame

    def draw_counts_overlay(self, frame: np.ndarray, in_count: int, out_count: int) -> np.ndarray:
        """
        Draw IN / OUT counter box in the top-right corner of the frame.
        """
        h, w = frame.shape[:2]
        box_x, box_y = w - 210, 10

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (box_x, box_y), (w - 10, box_y + 90), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Border
        cv2.rectangle(frame, (box_x, box_y), (w - 10, box_y + 90), COLOR_RECT, 1)

        # IN (green)
        cv2.putText(
            frame, f"IN:  {in_count}",
            (box_x + 12, box_y + 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            COLOR_IN, 2, cv2.LINE_AA
        )
        # OUT (orange)
        cv2.putText(
            frame, f"OUT: {out_count}",
            (box_x + 12, box_y + 70),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            COLOR_OUT, 2, cv2.LINE_AA
        )
        return frame

    def reset(self) -> None:
        """Reset all counters and tracked IDs."""
        self._inside_ids.clear()
        self._in_count  = 0
        self._out_count = 0
        logger.info("[RectangleROICounter] Counters reset")

    @property
    def in_count(self) -> int:
        return self._in_count

    @property
    def out_count(self) -> int:
        return self._out_count
