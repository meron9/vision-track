"""
utils/data_loader.py
--------------------
Video source loading and metadata extraction for VisionTrack.
Supports webcam streams (by index) and video files (by path).
"""

import cv2
import os
import logging
from typing import Union, Optional, Dict, Any

logger = logging.getLogger("visiontrack.data_loader")


class VideoSourceLoader:
    """
    Unified loader for webcam and video file sources.

    Usage:
        loader = VideoSourceLoader(0)          # webcam index 0
        loader = VideoSourceLoader("path.mp4") # video file
        meta = loader.get_metadata()
        cap  = loader.open()
    """

    def __init__(self, source: Union[int, str]):
        """
        Initialize the loader.

        Args:
            source: Camera index (int) or path to video file (str)
        """
        self.source = source
        self.is_webcam = isinstance(source, int)
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def open(self) -> cv2.VideoCapture:
        """
        Open the video source and return a cv2.VideoCapture object.

        Returns:
            Opened VideoCapture instance

        Raises:
            RuntimeError: If the source cannot be opened
        """
        if not self.is_webcam and not os.path.isfile(str(self.source)):
            raise FileNotFoundError(f"Video file not found: {self.source}")

        cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open {'webcam' if self.is_webcam else 'file'}: {self.source}"
            )

        # Webcam: request 720p
        if self.is_webcam:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._cap = cap
        return cap

    def get_metadata(self) -> Dict[str, Any]:
        """
        Extract metadata from the video source.

        Returns:
            Dictionary with keys: width, height, fps, total_frames, source_type
        """
        cap = self._cap if self._cap and self._cap.isOpened() else self.open()

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not self.is_webcam else -1

        return {
            "source": str(self.source),
            "source_type": "webcam" if self.is_webcam else "video_file",
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "total_frames": total_frames,          # -1 for webcam
            "duration_sec": (total_frames / fps) if total_frames > 0 else None,
        }

    def read_frame(self) -> tuple:
        """
        Read a single frame from the source.

        Returns:
            (success: bool, frame: np.ndarray or None)
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None
        return self._cap.read()

    def reset(self) -> None:
        """Reset video file to beginning (no-op for webcam)."""
        if self._cap and not self.is_webcam:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def release(self) -> None:
        """Release the capture resource."""
        if self._cap:
            self._cap.release()
            self._cap = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __repr__(self) -> str:
        src_type = "webcam" if self.is_webcam else "file"
        return f"VideoSourceLoader({src_type}={self.source!r})"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def list_available_webcams(max_check: int = 4) -> list:
    """
    Probe system for available webcam indices.

    Args:
        max_check: Maximum index to probe

    Returns:
        List of available camera indices
    """
    available = []
    for idx in range(max_check):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            available.append(idx)
            cap.release()
    return available


def save_frame(frame, path: str) -> bool:
    """
    Save a single frame as an image file.

    Args:
        frame: BGR numpy array
        path: Output file path (.png, .jpg, etc.)

    Returns:
        True if saved successfully
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return cv2.imwrite(path, frame)
    except Exception as e:
        logger.error(f"Failed to save frame to {path}: {e}")
        return False
