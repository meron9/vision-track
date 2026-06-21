"""
app.py — VisionTrack Streamlit Application
-------------------------------------------
Real-time multi-stream person detection, tracking and counting.

Run:
    streamlit run app.py
"""

import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from models.yolo_person_detection import YOLODetector
from utils.counting_logic import RectangleROICounter
from utils.data_loader import list_available_webcams
from utils.multi_stream_tracking_helpers import MultiStreamProcessor, StreamConfig

# ── logging ──────────────────────────────────────────────────────────────────
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app_errors.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("visiontrack.app")

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VisionTrack — Real-Time Person Detection",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Dark background ── */
    .stApp {
        background: linear-gradient(135deg, #0a0e1a 0%, #0d1428 50%, #0a1020 100%);
        color: #e2e8f0;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1729 0%, #111827 100%);
        border-right: 1px solid #1e3a5f;
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: #60a5fa;
    }

    /* ── Cards / Metric boxes ── */
    .metric-card {
        background: linear-gradient(135deg, rgba(15,23,42,0.9) 0%, rgba(17,24,39,0.95) 100%);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 16px 20px;
        margin: 6px 0;
        backdrop-filter: blur(10px);
    }
    .metric-row {
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
        margin: 8px 0;
    }
    .metric-item {
        flex: 1;
        min-width: 100px;
        background: rgba(30, 58, 95, 0.4);
        border-radius: 8px;
        padding: 10px 14px;
        border: 1px solid rgba(96, 165, 250, 0.2);
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .metric-label {
        font-size: 0.72rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 2px;
    }
    .val-green  { color: #34d399; }
    .val-blue   { color: #60a5fa; }
    .val-orange { color: #fb923c; }
    .val-purple { color: #a78bfa; }

    /* ── Status badges ── */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .badge-live    { background:#064e3b; color:#34d399; border:1px solid #065f46; }
    .badge-stopped { background:#1f2937; color:#6b7280; border:1px solid #374151; }
    .badge-warn    { background:#431407; color:#fb923c; border:1px solid #7c2d12; }

    /* ── Header ── */
    .vt-header {
        background: linear-gradient(90deg, #1e3a5f 0%, #0f172a 100%);
        border-radius: 14px;
        padding: 20px 28px;
        margin-bottom: 20px;
        border: 1px solid #2563eb33;
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .vt-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.2;
    }
    .vt-subtitle {
        color: #64748b;
        font-size: 0.9rem;
        margin: 0;
    }

    /* ── Stream panel ── */
    .stream-panel {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 12px;
    }
    .stream-title {
        font-size: 1rem;
        font-weight: 600;
        color: #93c5fd;
        margin-bottom: 8px;
    }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(96, 165, 250, 0.3);
    }

    /* ── Dividers ── */
    hr { border-color: #1e3a5f !important; }

    /* ── Sliders ── */
    .stSlider > div > div > div > div {
        background: #2563eb !important;
    }

    /* ── Video frame placeholder ── */
    .stImage > img {
        border-radius: 10px;
        border: 1px solid #1e3a5f;
    }

    /* ── Selectbox / file uploader ── */
    .stSelectbox > div,
    .stFileUploader > div {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Session state helpers
# ─────────────────────────────────────────────────────────────────────────────

# Stream icons used in sidebar
_STREAM_ICONS = ["📹", "📷", "🎥", "📡"]

def _init_session() -> None:
    defaults = {
        "processor": None,
        "running": False,
        "detector": None,
        "num_streams": 2,
        "conf_threshold": 0.5,
        "frame_skip": 2,
    }
    # Dynamic per-stream defaults
    for i in range(1, 5):
        defaults[f"video_path_{i}"] = None
        defaults[f"stream{i}_source"] = "Webcam 0" if i == 1 else "Video File"
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_or_load_detector(conf: float) -> YOLODetector:
    """Load detector once and cache in session state."""
    if (
        st.session_state.detector is None
        or st.session_state.conf_threshold != conf
    ):
        with st.spinner("⏳ Loading YOLOv8s model..."):
            try:
                st.session_state.detector = YOLODetector(conf_threshold=conf)
                st.session_state.conf_threshold = conf
            except Exception as e:
                logger.error(f"Failed to load detector: {e}")
                st.error(f"❌ Failed to load model: {e}")
                st.stop()
    return st.session_state.detector


def _save_uploaded_file(uploaded_file) -> str:
    """Save an uploaded file to a temp path and return the path."""
    suffix = Path(uploaded_file.name).suffix
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()
    return tmp.name





# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def _render_stream_config(idx: int, cam_options: list) -> any:
    """
    Render source selector for stream idx (1-based).
    Returns the resolved source (int for webcam, str path for file, None if not set).
    """
    icon  = _STREAM_ICONS[idx - 1]
    key_s = f"stream{idx}_source"
    key_u = f"up{idx}"
    key_p = f"video_path_{idx}"
    key_sel = f"s{idx}_source_sel"

    st.markdown(f"### {icon} Stream {idx}")
    options = cam_options + ["Video File"]
    saved   = st.session_state.get(key_s, "Video File")
    choice  = st.selectbox(
        "Source", options,
        index=options.index(saved) if saved in options else max(0, len(options) - 1),
        key=key_sel,
    )
    st.session_state[key_s] = choice

    if choice == "Video File":
        uploaded = st.file_uploader(
            f"Upload video (Stream {idx})",
            type=["mp4", "avi", "mov", "mkv"],
            key=key_u,
        )
        if uploaded:
            st.session_state[key_p] = _save_uploaded_file(uploaded)
            st.success(f"✅ {uploaded.name}")
        return st.session_state.get(key_p)
    else:
        return int(choice.split()[-1])


def render_sidebar() -> dict:
    """Render sidebar and return collected settings."""
    with st.sidebar:
        st.markdown("## 🎯 VisionTrack")
        st.markdown("---")

        # ── Model settings ─────────────────────────────────────────────────
        st.markdown("### 🤖 Model")
        conf = st.slider(
            "Confidence threshold",
            min_value=0.1, max_value=0.95,
            value=st.session_state.conf_threshold,
            step=0.05,
            key="conf_slider",
            help="Minimum score for a detection to be shown"
        )
        frame_skip = st.slider(
            "Frame skip (1 = every frame)",
            min_value=1, max_value=4,
            value=st.session_state.frame_skip,
            step=1,
            key="frame_skip_slider",
            help="Run YOLO every Nth frame. Higher = faster but less smooth."
        )
        st.session_state.frame_skip = frame_skip
        st.markdown("---")

        # ── Number of streams ──────────────────────────────────────────────
        st.markdown("### 🎬 Streams")
        num_streams = st.radio(
            "Number of streams",
            options=[1, 2, 3, 4],
            index=st.session_state.num_streams - 1,
            horizontal=True,
            key="num_streams_radio",
        )
        st.session_state.num_streams = num_streams
        st.markdown("---")

        # ── Per-stream config (dynamic) ────────────────────────────────────
        available_cams = list_available_webcams(max_check=4)
        cam_options    = [f"Webcam {i}" for i in available_cams]

        sources = []
        for i in range(1, num_streams + 1):
            src = _render_stream_config(i, cam_options)
            sources.append(src)
            if i < num_streams:
                st.markdown("---")

        st.markdown("---")

        # ── Controls ────────────────────────────────────────────────────────
        st.markdown("### ▶️ Controls")
        start_btn = st.button("🚀 Start", type="primary", use_container_width=True, key="btn_start")
        stop_btn  = st.button("⏹ Stop",  use_container_width=True, key="btn_stop")
        reset_btn = st.button("🔄 Reset Counters", use_container_width=True, key="btn_reset")

        st.markdown("---")
        st.caption("VisionTrack v1.0 · YOLOv8s · supervision")

    return {
        "conf": conf,
        "frame_skip": frame_skip,
        "num_streams": num_streams,
        "sources": sources,          # list of up to 4 sources (int | str | None)
        "start": start_btn,
        "stop": stop_btn,
        "reset": reset_btn,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Metric HTML helpers
# ─────────────────────────────────────────────────────────────────────────────

def _stat_html(label: str, value: str, css_class: str) -> str:
    return f"""
    <div class="metric-item">
        <div class="metric-value {css_class}">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def render_stream_stats(name: str, stats) -> None:
    """Render a styled stats row below a stream."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="stream-title">{name}</div>
            <div class="metric-row">
                {_stat_html("FPS", f"{stats.fps:.1f}", "val-green")}
                {_stat_html("Latency", f"{stats.latency_ms:.0f}ms", "val-blue")}
                {_stat_html("Persons", str(stats.total_persons), "val-purple")}
                {_stat_html("IN", str(stats.in_count), "val-green")}
                {_stat_html("OUT", str(stats.out_count), "val-orange")}
                {_stat_html("Total", str(stats.in_count + stats.out_count), "val-blue")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main app
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _init_session()

    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="vt-header">
            <span style="font-size:2.4rem">🎯</span>
            <div>
                <p class="vt-title">VisionTrack</p>
                <p class="vt-subtitle">Real-time multi-stream person detection, tracking &amp; counting</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────────────────
    settings = render_sidebar()

    # ── Status bar ───────────────────────────────────────────────────────────
    status_col, info_col = st.columns([2, 3])
    with status_col:
        if st.session_state.running:
            st.markdown('<span class="badge badge-live">● LIVE</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="badge badge-stopped">◼ STOPPED</span>', unsafe_allow_html=True)

    # ── Start ────────────────────────────────────────────────────────────────
    if settings["start"] and not st.session_state.running:
        sources = settings["sources"]
        valid   = [(i, src) for i, src in enumerate(sources) if src is not None]

        if not valid:
            st.error("⚠️ Please configure at least one stream source.")
            st.stop()

        stream_cfgs = [
            StreamConfig(source=src, name=f"Stream {i+1}")
            for i, src in valid
        ]

        detector = _get_or_load_detector(settings["conf"])
        proc = MultiStreamProcessor(
            detector=detector,
            stream_configs=stream_cfgs,
            frame_skip=settings["frame_skip"],
        )
        results = proc.start()

        if not any(results):
            st.error("❌ Could not open any stream. Check source settings.")
            proc.stop()
            st.stop()

        for i, ok in enumerate(results):
            if not ok:
                st.warning(f"⚠️ Stream {i+1} failed to open — skipped.")

        st.session_state.processor = proc
        st.session_state.running = True
        st.rerun()

    # ── Stop ─────────────────────────────────────────────────────────────────
    if settings["stop"] and st.session_state.running:
        st.session_state.processor.stop()
        st.session_state.processor = None
        st.session_state.running = False
        st.rerun()

    # ── Reset counters ───────────────────────────────────────────────────────
    if settings["reset"] and st.session_state.running and st.session_state.processor:
        for i in range(4):
            st.session_state.processor.reset_counter(i)
        st.toast("🔄 Counters reset!", icon="✅")

    # ── Update frame skip at runtime ─────────────────────────────────────────
    if st.session_state.running and st.session_state.processor:
        st.session_state.processor.set_frame_skip(settings["frame_skip"])

    # ── Idle state ───────────────────────────────────────────────────────────
    if not st.session_state.running:
        st.markdown("---")
        st.markdown(
            """
            <div class="metric-card" style="text-align:center;padding:40px;">
                <div style="font-size:3rem;margin-bottom:12px;">🎥</div>
                <div style="font-size:1.1rem;color:#60a5fa;font-weight:600;">Ready to start</div>
                <div style="color:#64748b;margin-top:8px;">
                    Configure your streams in the sidebar, then press <strong>🚀 Start</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Show quick-start guide
        with st.expander("📖 Quick Start Guide"):
            st.markdown("""
            1. **Streams** — pick 1, 2, 3 or 4 streams in the sidebar
            2. **Each stream** — choose a webcam or upload a video file
            3. **Confidence** — adjust detection sensitivity (0.5 recommended)
            4. **Frame Skip** — set to 2 for ~25 FPS on 2 streams, 1 for max quality
            5. Press **🚀 Start** — detections appear immediately!

            **Counting logic (rectangle ROI):**
            - 🟢 **IN** — person enters the rectangle zone
            - 🟠 **OUT** — person exits the rectangle zone
            - Each unique tracker ID is counted only once per crossing
            """)
        return

    # ── Live display ──────────────────────────────────────────────────────────
    proc: MultiStreamProcessor = st.session_state.processor
    n_streams = len(proc._streams)

    # Build grid of placeholders based on stream count
    # 1 → full width | 2 → 2 cols | 3-4 → 2×2 grid
    frame_holders = []
    stats_holders = []

    if n_streams == 1:
        row_cols = [st.columns(1)[0]]
        frame_holders = [c.empty() for c in row_cols]
        stats_holders = [c.empty() for c in row_cols]
    elif n_streams == 2:
        row_cols = st.columns(2)
        frame_holders = [c.empty() for c in row_cols]
        stats_holders = [c.empty() for c in row_cols]
    else:
        # Row 1: streams 0-1
        row1 = st.columns(2)
        frame_holders += [c.empty() for c in row1]
        stats_holders += [c.empty() for c in row1]
        # Row 2: streams 2-3 (pad with empty col if only 3 streams)
        row2 = st.columns(2)
        frame_holders += [c.empty() for c in row2]
        stats_holders += [c.empty() for c in row2]

    # ── Main refresh loop ─────────────────────────────────────────────────────
    refresh_interval = 0.033  # ~30 UI updates/sec

    while st.session_state.running:
        for i in range(n_streams):
            frame       = proc.get_latest_frame(i)
            stats       = proc.get_stats(i)
            stream_name = proc._streams[i].name

            if frame is not None:
                frame_holders[i].image(frame, channels="RGB", use_container_width=True)
            else:
                frame_holders[i].markdown(
                    '<div class="metric-card" style="height:200px;display:flex;'
                    'align-items:center;justify-content:center;color:#475569;">'
                    '⏳ Waiting for frames...</div>',
                    unsafe_allow_html=True,
                )

            with stats_holders[i].container():
                render_stream_stats(stream_name, stats)

        time.sleep(refresh_interval)
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
