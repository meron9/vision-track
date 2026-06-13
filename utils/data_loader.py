from __future__ import annotations

from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def discover_video_sources(video_dir: str | Path) -> list[Path]:
    video_dir = Path(video_dir)
    if not video_dir.exists():
        return []
    return sorted(path for path in video_dir.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)


def open_video_source(source: int | str | Path) -> cv2.VideoCapture:
    if isinstance(source, Path):
        source = str(source)
    return cv2.VideoCapture(source)


def read_frame_safe(capture: cv2.VideoCapture) -> tuple[bool, object | None]:
    if capture is None or not capture.isOpened():
        return False, None
    return capture.read()


def release_capture(capture: cv2.VideoCapture | None) -> None:
    if capture is not None:
        capture.release()
