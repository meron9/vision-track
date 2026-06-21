"""
utils/multi_stream_tracking_helpers.py
---------------------------------------
Multi-stream video processing engine for VisionTrack.

Architecture:
    [VideoStream Thread 1] → Queue_1 ─┐
                                        ├→ [Inference Thread] → result_frames dict
    [VideoStream Thread 2] → Queue_2 ─┘

Key optimizations for 20-25 FPS on dual streams:
    1. Threading  — each source reads in a dedicated daemon thread
    2. Batch Inference — 2 frames sent to YOLO in one forward pass
    3. Frame Skip — YOLO runs every Nth frame; display is always live
    4. Bounded Queues — prevents memory bloat when processing is slow
"""

import logging
import queue
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import supervision as sv

# supervision version-safe box annotator
# BoundingBoxAnnotator was added in newer versions; fall back to BoxAnnotator
try:
    _BoxAnnotator = sv.BoundingBoxAnnotator
except AttributeError:
    _BoxAnnotator = sv.BoxAnnotator

from utils.counting_logic import RectangleROICounter
from utils.preprocessing import bgr_to_rgb, draw_fps

logger = logging.getLogger("visiontrack.multistream")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class StreamConfig:
    """Configuration for a single video stream."""
    source: Union[int, str]   # webcam index or file path
    name: str = "Stream"


@dataclass
class StreamStats:
    """Runtime statistics for a single stream."""
    fps: float = 0.0
    latency_ms: float = 0.0
    in_count: int = 0
    out_count: int = 0
    total_persons: int = 0
    frame_count: int = 0
    is_active: bool = False


# ---------------------------------------------------------------------------
# VideoStream — reader thread
# ---------------------------------------------------------------------------

class VideoStream:
    """
    Reads frames from a video source in a background daemon thread.
    Puts frames into a bounded queue for the inference thread to consume.
    """

    QUEUE_SIZE = 3  # small buffer to keep latency low

    def __init__(self, source: Union[int, str], name: str = "stream"):
        self.source = source
        self.name = name
        self.is_file = isinstance(source, str)

        self._cap: Optional[cv2.VideoCapture] = None
        self._queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_SIZE)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.width: int = 1280
        self.height: int = 720
        self.native_fps: float = 30.0
        self.is_opened: bool = False

    def start(self) -> bool:
        """Open capture and launch reader thread. Returns True on success."""
        try:
            self._cap = cv2.VideoCapture(self.source)
            if not self._cap.isOpened():
                logger.error(f"[{self.name}] Cannot open source: {self.source}")
                return False

            # Webcam: request 720p
            if not self.is_file:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.native_fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.is_opened = True

            self._thread = threading.Thread(
                target=self._read_loop,
                name=f"reader-{self.name}",
                daemon=True,
            )
            self._thread.start()
            logger.info(f"[{self.name}] Started — {self.width}x{self.height} @ {self.native_fps:.0f}fps")
            return True

        except Exception as e:
            logger.error(f"[{self.name}] Start failed: {e}")
            return False

    def read(self) -> Optional[np.ndarray]:
        """
        Get the latest frame without blocking.

        Returns:
            BGR frame or None if queue is empty
        """
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        """Signal the reader thread to stop and release resources."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        self.is_opened = False
        logger.info(f"[{self.name}] Stopped")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _read_loop(self) -> None:
        """Continuously read frames and put them in the queue."""
        while not self._stop_event.is_set():
            if not self._cap or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()

            if not ret:
                if self.is_file:
                    # Loop video file
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    logger.warning(f"[{self.name}] Camera read failed")
                    time.sleep(0.1)
                    continue

            # Drop oldest frame if queue is full (keep latency low)
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

            self._queue.put(frame)


# ---------------------------------------------------------------------------
# MultiStreamProcessor — inference engine
# ---------------------------------------------------------------------------

class MultiStreamProcessor:
    """
    Manages multiple VideoStreams and runs YOLO + supervision tracking
    in a dedicated inference thread.

    Usage:
        processor = MultiStreamProcessor(detector, [
            StreamConfig(source=0, name="Webcam"),
            StreamConfig(source="video.mp4", name="Video"),
        ])
        processor.start()
        # In display loop:
        frame = processor.get_latest_frame(0)
        stats = processor.get_stats(0)
        processor.stop()
    """

    def __init__(
        self,
        detector,
        stream_configs: List[StreamConfig],
        frame_skip: int = 2,
    ):
        """
        Args:
            detector: YOLODetector instance
            stream_configs: List of StreamConfig (max 4 streams)
            frame_skip: Run YOLO every Nth frame (2 = process every other frame)
        """
        self.detector = detector
        self.frame_skip = max(1, frame_skip)

        self._streams: List[VideoStream] = []
        self._trackers: List[sv.ByteTrack] = []
        self._counters: List[Optional[RectangleROICounter]] = []
        self._box_annotators: List[sv.BoundingBoxAnnotator] = []
        self._label_annotators: List[sv.LabelAnnotator] = []

        self._latest_frames: Dict[int, np.ndarray] = {}
        self._stats: Dict[int, StreamStats] = {}
        self._last_detections: Dict[int, sv.Detections] = {}

        self._stop_event = threading.Event()
        self._inference_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._frame_counter = 0

        # Initialise per-stream objects
        for i, cfg in enumerate(stream_configs):
            stream = VideoStream(source=cfg.source, name=cfg.name)
            self._streams.append(stream)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                warnings.simplefilter("ignore", FutureWarning)
                self._trackers.append(sv.ByteTrack())
            self._counters.append(None)  # created after stream starts with real dimensions
            self._box_annotators.append(
                _BoxAnnotator(
                    thickness=2,
                    color=sv.ColorPalette.from_hex(["#00FF80", "#00C8FF", "#FF6400", "#FF0080"])
                )
            )
            self._label_annotators.append(
                sv.LabelAnnotator(text_scale=0.55, text_thickness=1, text_padding=4)
            )
            self._stats[i] = StreamStats()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> List[bool]:
        """
        Open all streams and launch the inference thread.

        Returns:
            List of bool — success status per stream
        """
        results = [stream.start() for stream in self._streams]

        # Create rectangle counters now that we know real frame dimensions
        for i, stream in enumerate(self._streams):
            if stream.is_opened:
                self._counters[i] = RectangleROICounter(
                    frame_w=stream.width,
                    frame_h=stream.height,
                )
                logger.info(f"[MultiStreamProcessor] ROI counter created for stream {i} ({stream.width}x{stream.height})")

        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name="inference",
            daemon=True,
        )
        self._inference_thread.start()
        logger.info(f"[MultiStreamProcessor] Started with {len(self._streams)} streams")
        return results

    def stop(self) -> None:
        """Stop inference thread and all stream threads."""
        self._stop_event.set()
        if self._inference_thread:
            self._inference_thread.join(timeout=3.0)
        for stream in self._streams:
            stream.stop()
        logger.info("[MultiStreamProcessor] All streams stopped")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_latest_frame(self, stream_index: int) -> Optional[np.ndarray]:
        """
        Get the most recently processed frame for the given stream (RGB).

        Args:
            stream_index: Index into stream_configs list

        Returns:
            RGB numpy array, or None if no frame available yet
        """
        with self._lock:
            frame = self._latest_frames.get(stream_index)
        if frame is None:
            return None
        return bgr_to_rgb(frame)

    def get_stats(self, stream_index: int) -> StreamStats:
        """Get live statistics for a stream."""
        return self._stats.get(stream_index, StreamStats())

    def reset_counter(self, stream_index: int) -> None:
        """Reset the In/Out counter for a stream."""
        if stream_index < len(self._counters) and self._counters[stream_index]:
            self._counters[stream_index].reset()
            self._stats[stream_index].in_count = 0
            self._stats[stream_index].out_count = 0

    def set_frame_skip(self, value: int) -> None:
        """Update frame skip value at runtime."""
        self.frame_skip = max(1, value)

    # ------------------------------------------------------------------
    # Inference loop (runs in background thread)
    # ------------------------------------------------------------------

    def _inference_loop(self) -> None:
        """
        Main inference loop:
        1. Collect one frame from each active stream
        2. Every frame_skip frames, run YOLO batch inference
        3. Run supervision tracking + ROI counting
        4. Annotate frames and store in latest_frames
        """
        fps_timers: Dict[int, List[float]] = {i: [] for i in range(len(self._streams))}

        while not self._stop_event.is_set():
            t_start = time.perf_counter()

            # ---------- collect frames ----------
            raw_frames: Dict[int, np.ndarray] = {}
            for i, stream in enumerate(self._streams):
                if not stream.is_opened:
                    continue
                frame = stream.read()
                if frame is not None:
                    raw_frames[i] = frame

            if not raw_frames:
                time.sleep(0.005)
                continue

            self._frame_counter += 1
            run_yolo = (self._frame_counter % self.frame_skip == 0)

            # ---------- YOLO batch inference ----------
            if run_yolo and raw_frames:
                indices = list(raw_frames.keys())
                batch = [raw_frames[i] for i in indices]

                try:
                    yolo_results = self.detector.detect(batch)
                except Exception as e:
                    logger.error(f"[Inference] YOLO error: {e}")
                    yolo_results = []

                for result_idx, (stream_idx, result) in enumerate(
                    zip(indices, yolo_results)
                ):
                    try:
                        detections = sv.Detections.from_ultralytics(result)
                        detections = self._trackers[stream_idx].update_with_detections(detections)
                        self._last_detections[stream_idx] = detections
                    except Exception as e:
                        logger.warning(f"[Inference] Tracking error stream {stream_idx}: {e}")

            # ---------- annotate & update stats ----------
            t_infer = time.perf_counter()

            for i, frame in raw_frames.items():
                detections = self._last_detections.get(i, sv.Detections.empty())

                # Annotate bounding boxes
                try:
                    annotated = self._box_annotators[i].annotate(
                        scene=frame.copy(), detections=detections
                    )
                except Exception:
                    annotated = frame.copy()

                # Annotate labels (tracker ID)
                try:
                    labels = []
                    if detections.tracker_id is not None:
                        labels = [f"#{tid}" for tid in detections.tracker_id]
                    annotated = self._label_annotators[i].annotate(
                        scene=annotated, detections=detections, labels=labels
                    )
                except Exception:
                    pass

                # ROI counting + annotation
                in_count, out_count = 0, 0
                if self._counters[i] is not None:
                    try:
                        in_count, out_count = self._counters[i].trigger(detections)
                        annotated = self._counters[i].annotate(annotated)
                        annotated = self._counters[i].draw_counts_overlay(
                            annotated, in_count, out_count
                        )
                    except Exception as e:
                        logger.warning(f"[Inference] Counter error stream {i}: {e}")

                # FPS calculation (rolling window of 30 samples)
                now = time.perf_counter()
                fps_timers[i].append(now)
                if len(fps_timers[i]) > 30:
                    fps_timers[i].pop(0)
                if len(fps_timers[i]) >= 2:
                    elapsed = fps_timers[i][-1] - fps_timers[i][0]
                    fps = (len(fps_timers[i]) - 1) / elapsed if elapsed > 0 else 0.0
                else:
                    fps = 0.0

                latency_ms = (t_infer - t_start) * 1000

                # Draw FPS on frame
                annotated = draw_fps(annotated, fps)

                # Store results
                with self._lock:
                    self._latest_frames[i] = annotated
                    self._stats[i] = StreamStats(
                        fps=round(fps, 1),
                        latency_ms=round(latency_ms, 1),
                        in_count=in_count,
                        out_count=out_count,
                        total_persons=len(detections),
                        frame_count=self._frame_counter,
                        is_active=True,
                    )

            # Prevent busy-spin when frame_skip > 1
            elapsed = time.perf_counter() - t_start
            sleep_time = max(0.0, 0.005 - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)
