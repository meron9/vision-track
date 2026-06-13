# VisionTrack

VisionTrack is a proof-of-concept system for real-time people detection, multi-stream tracking and ROI-based counting. It combines YOLOv8 from Ultralytics, `supervision`, OpenCV and Streamlit into a compact dashboard that can process local video files or webcams.

## Project Structure

```text
vision-track/
├── data/
│   ├── raw_videos/
│   ├── raw_images/
│   └── coco_dataset/
├── models/
│   ├── yolo_person_detection.py
│   ├── __init__.py
│   └── checkpoints/
│       ├── config.yaml
├── utils/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── multi_stream_tracking_helpers.py
│   ├── counting_logic.py
│   ├── __init__.py
├── reports/
│   └── demo_results/
├── logs/
├── app.py
├── README.md
└── requirements.txt
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads the selected Ultralytics model weights, for example `yolov8n.pt`, if they are not already cached locally.

## Run the Dashboard

```bash
streamlit run app.py
```

Then open the Streamlit URL shown in the terminal. Put demo videos into `data/raw_videos/`; supported extensions are `.mp4`, `.avi`, `.mov`, `.mkv` and `.webm`. The sidebar also exposes webcam placeholders `Webcam 0` and `Webcam 1`.

## Architecture

`app.py` is the Streamlit entry point. It configures the dashboard, opens a selected source, runs inference frame by frame and renders annotated video with FPS, latency and ROI counts.

`models/yolo_person_detection.py` contains `PersonDetector`, a small wrapper around Ultralytics YOLO. It automatically selects CUDA when available and falls back to CPU otherwise. It filters detections to the COCO `person` class only.

`utils/multi_stream_tracking_helpers.py` stores one `ByteTrack` instance per stream, preserving stable object IDs independently for each source. It also contains reusable annotation helpers.

`utils/counting_logic.py` defines the ROI counting logic with `supervision.LineZone`. It includes a stub generator for `reports/performance_metrics.json`, reflecting minimum acceptance targets: Precision >= 0.85, Recall >= 0.80, F1-score >= 0.85 and FPS >= 15.

`utils/data_loader.py` discovers video files and safely opens webcam/file streams through OpenCV.

`utils/preprocessing.py` contains frame resize and normalization utilities.

Errors are logged to `logs/app_errors.log`; the dashboard catches stream failures so a missing file, disconnected camera or broken stream does not crash the application.

## ONNX Export and Quantization

`export_yolo_to_onnx()` in `models/yolo_person_detection.py` demonstrates the path from a PyTorch checkpoint such as `best.pt` to ONNX. It exports a dynamic ONNX model and optionally runs dynamic quantization with ONNX Runtime tooling. In production, an ONNX Runtime path can provide a practical 2-4x inference speedup depending on hardware, batch shape and model size.

Example:

```python
from models.yolo_person_detection import export_yolo_to_onnx

export_yolo_to_onnx("models/checkpoints/best.pt", "models/checkpoints/best.onnx")
```

## Metrics Stub

Generate the validation stub from the UI button or from Python:

```python
from utils.counting_logic import generate_performance_metrics

generate_performance_metrics("reports/performance_metrics.json")
```

Expected JSON:

```json
{
  "detection_precision": 0.92,
  "detection_recall": 0.9,
  "f1_score": 0.91,
  "average_fps_per_stream": 18.5,
  "average_latency_ms": 85.0
}
```
