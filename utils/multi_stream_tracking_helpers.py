from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import supervision as sv


BOX_ANNOTATOR = sv.BoxAnnotator(thickness=2)
LABEL_ANNOTATOR = None
if hasattr(sv, "LabelAnnotator"):
    LABEL_ANNOTATOR = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)


@dataclass
class MultiStreamTracker:
    trackers: dict[str, Any] = field(default_factory=dict)

    def _tracker_for(self, source: object) -> Any:
        key = str(source)
        if key not in self.trackers:
            self.trackers[key] = sv.ByteTrack()
        return self.trackers[key]

    def update(self, source: object, detections: sv.Detections) -> sv.Detections:
        tracker = self._tracker_for(source)
        return tracker.update_with_detections(detections)

    def reset(self, source: object | None = None) -> None:
        if source is None:
            self.trackers.clear()
        else:
            self.trackers.pop(str(source), None)


def _labels_for(detections: sv.Detections, show_tracking: bool) -> list[str]:
    labels: list[str] = []
    tracker_ids = detections.tracker_id if detections.tracker_id is not None else []
    confidences = detections.confidence if detections.confidence is not None else []

    for index in range(len(detections)):
        confidence = confidences[index] if len(confidences) > index else 0.0
        if show_tracking and len(tracker_ids) > index and tracker_ids[index] is not None:
            labels.append(f"person #{int(tracker_ids[index])} {confidence:.2f}")
        else:
            labels.append(f"person {confidence:.2f}")
    return labels


def draw_stream_overlay(
    frame: np.ndarray,
    detections: sv.Detections,
    counter: Any | None,
    show_boxes: bool,
    show_tracking: bool,
    fps: float,
    latency_ms: float,
    counts: dict[str, int],
) -> np.ndarray:
    annotated = frame.copy()

    if show_boxes and len(detections) > 0:
        annotated = BOX_ANNOTATOR.annotate(scene=annotated, detections=detections)

    if show_tracking and LABEL_ANNOTATOR is not None and len(detections) > 0:
        annotated = LABEL_ANNOTATOR.annotate(
            scene=annotated,
            detections=detections,
            labels=_labels_for(detections, show_tracking),
        )

    if counter is not None:
        annotated = counter.annotate(annotated)

    overlay_lines = [
        f"FPS: {fps:.1f}",
        f"Latency: {latency_ms:.0f} ms",
        f"In: {counts.get('in', 0)}  Out: {counts.get('out', 0)}",
    ]
    y = 28
    for line in overlay_lines:
        cv2.putText(annotated, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(annotated, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        y += 30

    return annotated
