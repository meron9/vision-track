"""
utils/preprocessing.py
-----------------------
Frame preprocessing utilities for VisionTrack.
Handles resizing and normalization to ensure compatibility
with YOLO model input formats.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# YOLO standard input size
YOLO_INPUT_SIZE = 640


def resize_frame(frame: np.ndarray, target_size: int = YOLO_INPUT_SIZE) -> np.ndarray:
    """
    Resize a frame while maintaining aspect ratio with letterboxing.

    Args:
        frame: Input BGR frame (H, W, 3)
        target_size: Target size for the longest dimension

    Returns:
        Resized frame (target_size, target_size, 3)
    """
    h, w = frame.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Pad to square
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left

    padded = cv2.copyMakeBorder(
        resized,
        pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)  # YOLO standard gray padding
    )
    return padded


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Full preprocessing pipeline: BGR → RGB, resize, normalize.

    Args:
        frame: Input BGR frame

    Returns:
        Preprocessed frame as float32 numpy array [0, 1]
    """
    # BGR → RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize to YOLO input size
    frame_resized = resize_frame(frame_rgb)
    # Normalize to [0, 1]
    frame_normalized = frame_resized.astype(np.float32) / 255.0
    return frame_normalized


def validate_yolo_annotations(label_path: str) -> bool:
    """
    Validate that a YOLO annotation file has correct format.
    Each line must be: class x_center y_center width height (all normalized 0-1).

    Args:
        label_path: Path to the .txt annotation file

    Returns:
        True if valid, False otherwise
    """
    try:
        with open(label_path, "r") as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                return False
            cls = int(parts[0])
            coords = [float(p) for p in parts[1:]]
            if not all(0.0 <= c <= 1.0 for c in coords):
                return False
        return True
    except Exception:
        return False


def get_frame_dimensions(frame: np.ndarray) -> Tuple[int, int]:
    """
    Get frame dimensions as (width, height).

    Args:
        frame: Input frame

    Returns:
        (width, height) tuple
    """
    h, w = frame.shape[:2]
    return w, h


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame to RGB for display in Streamlit."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def draw_fps(frame: np.ndarray, fps: float, color: Tuple = (0, 255, 128)) -> np.ndarray:
    """
    Draw FPS counter on frame.

    Args:
        frame: Input frame
        fps: Current FPS value
        color: BGR color for text

    Returns:
        Frame with FPS overlay
    """
    text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, (0, 0, 0), 4, cv2.LINE_AA       # black shadow
    )
    cv2.putText(
        frame, text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9, color, 2, cv2.LINE_AA
    )
    return frame
