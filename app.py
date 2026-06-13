import logging
import time
from pathlib import Path

import cv2
import streamlit as st

from models.yolo_person_detection import PersonDetector
from utils.counting_logic import StreamCounter, generate_performance_metrics
from utils.data_loader import discover_video_sources, open_video_source, release_capture
from utils.multi_stream_tracking_helpers import MultiStreamTracker, draw_stream_overlay
from utils.preprocessing import resize_frame


ROOT_DIR = Path(__file__).resolve().parent
LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "app_errors.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("visiontrack.app")


def _init_session_state() -> None:
    if "running" not in st.session_state:
        st.session_state.running = False
    if "tracker" not in st.session_state:
        st.session_state.tracker = MultiStreamTracker()
    if "counters" not in st.session_state:
        st.session_state.counters = {}


def _source_key(source: object) -> str:
    return f"source:{source}"


def _get_counter(source: object, frame_shape: tuple[int, int, int]) -> StreamCounter:
    key = _source_key(source)
    if key not in st.session_state.counters:
        st.session_state.counters[key] = StreamCounter.from_frame_shape(frame_shape)
    return st.session_state.counters[key]


def _sidebar() -> dict:
    st.sidebar.header("VisionTrack")
    st.sidebar.caption("Real-time people tracking and counting")

    video_sources = discover_video_sources(ROOT_DIR / "data" / "raw_videos")
    labels = ["Webcam 0", "Webcam 1"] + [f"File: {path.name}" for path in video_sources]
    values = [0, 1] + video_sources

    selected_label = st.sidebar.selectbox("Video source", labels, index=0)
    selected_source = values[labels.index(selected_label)]

    confidence = st.sidebar.slider("Confidence Threshold", 0.05, 0.95, 0.35, 0.05)
    nms = st.sidebar.slider("NMS Threshold", 0.10, 0.95, 0.50, 0.05)

    st.sidebar.divider()
    show_boxes = st.sidebar.checkbox("Detection Bounding Boxes", value=True)
    show_tracking = st.sidebar.checkbox("Tracking IDs", value=True)
    enable_counting = st.sidebar.checkbox("ROI Counting", value=True)

    st.sidebar.divider()
    preset = st.sidebar.selectbox(
        "Performance preset",
        ["Ultra Fast", "Fast", "Balanced", "Quality"],
        index=0,
    )
    preset_defaults = {
        "Ultra Fast": {"width": 480, "image_size": 320, "metric_interval": 15},
        "Fast": {"width": 640, "image_size": 416, "metric_interval": 10},
        "Balanced": {"width": 800, "image_size": 512, "metric_interval": 5},
        "Quality": {"width": 960, "image_size": 640, "metric_interval": 1},
    }
    default_width = preset_defaults[preset]["width"]
    default_image_size = preset_defaults[preset]["image_size"]
    default_metric_interval = preset_defaults[preset]["metric_interval"]

    width = st.sidebar.slider("Frame width", 320, 1280, default_width, 80)
    image_size = st.sidebar.slider("YOLO image size", 320, 960, default_image_size, 32)
    metric_interval = st.sidebar.slider("Metric refresh interval", 1, 30, default_metric_interval, 1)
    max_frames = st.sidebar.number_input("Frame limit for demo", 0, 10000, 0, 50)
    model_path = st.sidebar.text_input("YOLO weights", value="yolov8n.pt")

    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Start", use_container_width=True):
        st.session_state.running = True
    if col_b.button("Stop", use_container_width=True):
        st.session_state.running = False

    if st.sidebar.button("Generate metrics JSON", use_container_width=True):
        output_path = generate_performance_metrics(ROOT_DIR / "reports" / "performance_metrics.json")
        st.sidebar.success(f"Saved: {output_path}")

    return {
        "source": selected_source,
        "confidence": confidence,
        "nms": nms,
        "show_boxes": show_boxes,
        "show_tracking": show_tracking,
        "enable_counting": enable_counting,
        "width": width,
        "image_size": image_size,
        "metric_interval": metric_interval,
        "max_frames": int(max_frames),
        "model_path": model_path,
    }


@st.cache_resource(show_spinner="Loading YOLO model...")
def _load_detector(model_path: str, image_size: int) -> PersonDetector:
    return PersonDetector(model_path=model_path, image_size=image_size)


def _render_idle_state() -> None:
    st.info("Select a source and press Start. Put demo videos into data/raw_videos/.")


def _run_stream(settings: dict) -> None:
    detector = _load_detector(settings["model_path"], settings["image_size"])
    capture = None
    frame_placeholder = st.empty()
    metric_cols = st.columns(4)
    status_placeholder = st.empty()

    frame_count = 0
    fps_ema = 0.0

    try:
        capture = open_video_source(settings["source"])
        if capture is None or not capture.isOpened():
            raise RuntimeError(f"Cannot open video source: {settings['source']}")

        while st.session_state.running:
            started_at = time.perf_counter()
            ok, frame = capture.read()
            if not ok or frame is None:
                status_placeholder.warning("Video stream ended or frame is unavailable.")
                break

            frame = resize_frame(frame, width=settings["width"])
            detections = detector.predict(
                frame,
                confidence=settings["confidence"],
                iou=settings["nms"],
            )
            tracked = st.session_state.tracker.update(settings["source"], detections)

            counter = _get_counter(settings["source"], frame.shape)
            counts = counter.update(tracked) if settings["enable_counting"] else {"in": 0, "out": 0}

            latency_ms = (time.perf_counter() - started_at) * 1000.0
            current_fps = 1000.0 / max(latency_ms, 1.0)
            fps_ema = current_fps if fps_ema == 0 else (0.85 * fps_ema + 0.15 * current_fps)

            annotated = draw_stream_overlay(
                frame=frame,
                detections=tracked,
                counter=counter if settings["enable_counting"] else None,
                show_boxes=settings["show_boxes"],
                show_tracking=settings["show_tracking"],
                fps=fps_ema,
                latency_ms=latency_ms,
                counts=counts,
            )

            frame_placeholder.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )
            if frame_count % settings["metric_interval"] == 0:
                metric_cols[0].metric("FPS", f"{fps_ema:.1f}")
                metric_cols[1].metric("Latency", f"{latency_ms:.0f} ms")
                metric_cols[2].metric("Entered", counts["in"])
                metric_cols[3].metric("Exited", counts["out"])

            frame_count += 1
            if settings["max_frames"] and frame_count >= settings["max_frames"]:
                status_placeholder.success("Demo frame limit reached.")
                break

        st.session_state.running = False

    except Exception as exc:
        logger.exception("Stream processing failed")
        st.session_state.running = False
        st.error(f"Stream error: {exc}. Details were written to logs/app_errors.log.")
    finally:
        release_capture(capture)


def main() -> None:
    st.set_page_config(page_title="VisionTrack", page_icon="VT", layout="wide")
    _init_session_state()

    st.title("VisionTrack")
    st.caption("Multi-stream person detection, tracking and ROI counting PoC")

    settings = _sidebar()

    if st.session_state.running:
        _run_stream(settings)
    else:
        _render_idle_state()


if __name__ == "__main__":
    main()
