from __future__ import annotations

import cv2
import numpy as np


def resize_frame(frame: np.ndarray, width: int | None = None, height: int | None = None) -> np.ndarray:
    if frame is None:
        raise ValueError("Cannot resize an empty frame")
    if width is None and height is None:
        return frame

    original_height, original_width = frame.shape[:2]
    if width is not None:
        scale = width / float(original_width)
        target_size = (int(width), int(original_height * scale))
    else:
        scale = height / float(original_height)
        target_size = (int(original_width * scale), int(height))

    return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        raise ValueError("Cannot normalize an empty frame")
    return frame.astype(np.float32) / 255.0
