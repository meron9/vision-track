"""
models/yolo_person_detection.py
--------------------------------
YOLOv8 detector wrapper for VisionTrack.
Handles device auto-detection (CUDA → MPS → CPU),
batch inference, and person-only filtering.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch

logger = logging.getLogger("visiontrack.detector")

# COCO class ID for "person"
PERSON_CLASS_ID = 0

# Default model weights (downloaded automatically by ultralytics on first run)
DEFAULT_MODEL = "yolov8s.pt"

# Path to save/load local weights
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"


class YOLODetector:
    """
    YOLOv8-based person detector with universal device support.

    Features:
    - Auto device selection: CUDA → MPS → CPU
    - Batch inference for multi-stream performance
    - Person-only filtering (COCO class 0)
    - Configurable confidence & IOU thresholds
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
    ):
        """
        Initialize the detector.

        Args:
            model_path: Path to .pt weights file or ultralytics model name
            conf_threshold: Minimum confidence score [0.0 – 1.0]
            iou_threshold: NMS IOU threshold [0.0 – 1.0]
            device: Force device ("cuda", "mps", "cpu") or None for auto
        """
        from ultralytics import YOLO  # imported here to avoid slow startup

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device or self._auto_detect_device()

        logger.info(f"[YOLODetector] Using device: {self.device}")
        logger.info(f"[YOLODetector] Loading model: {model_path}")

        # Load model — ultralytics downloads weights automatically if not found
        local_path = CHECKPOINT_DIR / model_path
        load_path = str(local_path) if local_path.exists() else model_path
        self.model = YOLO(load_path)
        self.model.to(self.device)

        logger.info(f"[YOLODetector] Model ready on {self.device}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def detect(self, frames: List[np.ndarray]):
        """
        Run batch inference on a list of frames.

        Args:
            frames: List of BGR numpy arrays

        Returns:
            List of ultralytics Results objects (one per frame)
        """
        if not frames:
            return []

        results = self.model(
            frames,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[PERSON_CLASS_ID],   # person only
            verbose=False,
            stream=False,
        )
        return list(results)

    def detect_single(self, frame: np.ndarray):
        """
        Run inference on a single frame.

        Args:
            frame: BGR numpy array

        Returns:
            Single ultralytics Results object
        """
        return self.detect([frame])[0]

    def benchmark(self, frame: np.ndarray, runs: int = 30) -> dict:
        """
        Measure inference latency and FPS on given frame.

        Args:
            frame: Test BGR frame
            runs: Number of warmup + measurement runs

        Returns:
            Dict with avg_ms and fps
        """
        # Warmup
        for _ in range(5):
            self.detect_single(frame)

        # Measure
        start = time.perf_counter()
        for _ in range(runs):
            self.detect_single(frame)
        elapsed = time.perf_counter() - start

        avg_ms = (elapsed / runs) * 1000
        fps = runs / elapsed
        logger.info(f"[Benchmark] avg latency: {avg_ms:.1f} ms | FPS: {fps:.1f}")
        return {"avg_ms": round(avg_ms, 2), "fps": round(fps, 1), "device": self.device}

    # ------------------------------------------------------------------
    # Device helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _auto_detect_device() -> str:
        """
        Select the best available compute device.

        Priority: CUDA (NVIDIA) → MPS (Apple Silicon) → CPU
        """
        if torch.cuda.is_available():
            device = "cuda"
            name = torch.cuda.get_device_name(0)
            logger.info(f"[Device] CUDA available — {name}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            logger.info("[Device] MPS available — Apple Silicon")
        else:
            device = "cpu"
            logger.info("[Device] Using CPU (no GPU acceleration found)")
        return device

    @property
    def device_info(self) -> dict:
        """Return human-readable device information."""
        info = {"device": self.device}
        if self.device == "cuda":
            info["name"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        return info

    def __repr__(self) -> str:
        return (
            f"YOLODetector(model=yolov8s, device={self.device}, "
            f"conf={self.conf_threshold}, iou={self.iou_threshold})"
        )
