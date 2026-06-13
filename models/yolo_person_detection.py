from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO


PERSON_CLASS_ID = 0


class PersonDetector:
    """YOLOv8 wrapper that returns only COCO person detections."""

    def __init__(self, model_path: str | Path = "yolov8n.pt", image_size: int = 640) -> None:
        self.model_path = str(model_path)
        self.image_size = image_size
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
        self.model = YOLO(self.model_path)
        self.model.to(self.device)
        try:
            self.model.fuse()
        except Exception:
            pass

    def predict(self, frame: np.ndarray, confidence: float = 0.35, iou: float = 0.50) -> sv.Detections:
        results = self.model.predict(
            source=frame,
            conf=confidence,
            iou=iou,
            imgsz=self.image_size,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            half=self.device.startswith("cuda"),
            verbose=False,
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        if detections.class_id is None:
            return detections
        return detections[detections.class_id == PERSON_CLASS_ID]

    @property
    def runtime_info(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "device": self.device,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }


def export_yolo_to_onnx(
    checkpoint_path: str | Path,
    output_path: str | Path,
    image_size: int = 640,
    quantize: bool = True,
) -> Path:
    """Export a YOLO checkpoint to ONNX and optionally apply dynamic quantization.

    This utility demonstrates the production optimization path. Actual speedup
    depends on hardware and model size, but ONNX Runtime commonly improves
    inference latency by about 2-4x for CPU-oriented deployments.
    """

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(checkpoint_path))
    exported = model.export(
        format="onnx",
        imgsz=image_size,
        dynamic=True,
        simplify=True,
        opset=12,
    )

    exported_path = Path(exported)
    if exported_path.resolve() != output_path.resolve():
        output_path.write_bytes(exported_path.read_bytes())

    if not quantize:
        return output_path

    quantized_path = output_path.with_name(f"{output_path.stem}.quant.onnx")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(
            model_input=str(output_path),
            model_output=str(quantized_path),
            weight_type=QuantType.QInt8,
        )
        return quantized_path
    except Exception:
        # Keep export usable even when optional ONNX quantization tooling fails.
        return output_path
