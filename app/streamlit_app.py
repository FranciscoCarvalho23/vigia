"""Vigia - Streamlit dashboard.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vigia.config import COCO_NAMES, LineConfig, PipelineConfig, SpeedConfig, ZoneConfig  # noqa: E402
from vigia.pipeline import AnalyticsPipeline  # noqa: E402
from vigia.preview import render_config  # noqa: E402
from vigia.video_io import open_source, read_frame  # noqa: E402

SAMPLES = {
    "Pedestrians - outdoor junction": ("data/videos/pedestrians.avi", "configs/pedestrians.json"),
    "Traffic - residential street (speed)": ("data/videos/traffic.mp4", "configs/traffic.json"),
    "Room - people entering": ("data/videos/people.mp4", "configs/room.json"),
}
MODELS = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]
CLASS_BY_NAME = {v: k for k, v in COCO_NAMES.items()}

st.set_page_config(page_title="Vigia - Video Analytics", layout="wide")


# --------------------------------------------------------------------------- helpers
def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def lines_to_df(cfg: PipelineConfig) -> pd.DataFrame:
    rows = [{"name": ln.name, "x1": ln.start[0], "y1": ln.start[1], "x2": ln.end[0], "y2": ln.end[1]} for ln in cfg.lines]
    return pd.DataFrame(rows, columns=["name", "x1", "y1", "x2", "y2"])


def zones_to_df(cfg: PipelineConfig) -> pd.DataFrame:
    rows = [{"name": z.name, "points": "; ".join(f"{x:.2f},{y:.2f}" for x, y in z.polygon)} for z in cfg.zones]
    return pd.DataFrame(rows, columns=["name", "points"])


def df_to_lines(df: pd.DataFrame) -> list[LineConfig]:
    out = []
    for _, r in df.dropna(subset=["name"]).iterrows():
        if str(r["name"]).strip():
            out.append(LineConfig(str(r["name"]), (float(r.x1), float(r.y1)), (float(r.x2), float(r.y2))))
    return out


def df_to_zones(df: pd.DataFrame) -> list[ZoneConfig]:
    out = []
    for _, r in df.dropna(subset=["name"]).iterrows():
        if not str(r["name"]).strip():
            continue
        pts = [tuple(float(v) for v in p.split(",")) for p in str(r["points"]).split(";") if p.strip()]
        out.append(ZoneConfig(str(r["name"]), pts))
    return out


def results_zip(report) -> bytes:
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp:
        paths = report.export(tmp)
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in paths.values():
                zf.write(p, Path(p).name)
    return buf.getvalue()


# --------------------------------------------------------------------------- sidebar
st.sidebar.title("Vigia")
st.sidebar.caption("Object detection, tracking and video analytics")

source_kind = st.sidebar.radio("Source", ["Sample video", "Upload video", "Webcam (local only)"])
base_cfg = PipelineConfig()
source = None
cfg_key = "custom"

if source_kind == "Sample video":
    sample = st.sidebar.selectbox("Sample", list(SAMPLES))
    video_rel, cfg_rel = SAMPLES[sample]
    source = str(ROOT / video_rel)
    base_cfg = PipelineConfig.load(ROOT / cfg_rel)
    cfg_key = sample
    if not Path(source).exists():
        st.sidebar.error("Sample not found. Run `python scripts/download_samples.py`.")
        source = None
elif source_kind == "Upload video":
    up = st.sidebar.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
    if up is not None:
        tmp = Path(tempfile.gettempdir()) / f"vigia_upload_{up.name}"
        tmp.write_bytes(up.getvalue())
        source = str(tmp)
        cfg_key = f"upload-{up.name}"
else:
    cam = st.sidebar.number_input("Camera index", 0, 10, 0)
    source = str(cam)
    cfg_key = "webcam"

cfg_file = st.sidebar.file_uploader("Load config (JSON)", type=["json"])
if cfg_file is not None:
    base_cfg = PipelineConfig.from_dict(json.loads(cfg_file.getvalue()))
    cfg_key += f"-{cfg_file.name}"

st.sidebar.subheader("Model")
model = st.sidebar.selectbox(
    "Weights",
    MODELS,
    index=MODELS.index(base_cfg.model) if base_cfg.model in MODELS else 0,
    help="n = fastest, m = most accurate. Downloaded automatically on first use.",
)
tracker = st.sidebar.selectbox("Tracker", ["bytetrack.yaml", "botsort.yaml"])
conf = st.sidebar.slider("Confidence", 0.05, 0.95, float(base_cfg.confidence), 0.05)
default_classes = [COCO_NAMES[c] for c in (base_cfg.classes or []) if c in COCO_NAMES]
classes = st.sidebar.multiselect("Classes (empty = all 80 COCO classes)", list(CLASS_BY_NAME), default=default_classes)
stride = st.sidebar.slider("Process every Nth frame", 1, 5, base_cfg.frame_stride, help="Higher = faster, but tracking gets harder.")
max_seconds = st.sidebar.number_input("Max seconds to process (0 = all)", 0, 3600, 0 if source_kind != "Webcam (local only)" else 20)
st.sidebar.subheader("Display")
draw_heatmap = st.sidebar.checkbox("Heatmap overlay on video", value=False)
draw_trails = st.sidebar.checkbox("Trails", value=True)

# --------------------------------------------------------------------------- main
st.title("Video analytics")
if source is None:
    st.info("Pick a sample or upload a video in the sidebar.")
    st.stop()

tab_cfg, tab_run, tab_res = st.tabs(["1 · Configure", "2 · Run", "3 · Results"])

with tab_cfg:
    left, right = st.columns([3, 2])
    with right:
        st.markdown("**Counting lines** (normalised 0-1 coordinates)")
        st.caption("Crossing to the right-hand side of start→end counts as *in* (arrow on the preview).")
        lines_df = st.data_editor(lines_to_df(base_cfg), num_rows="dynamic", key=f"lines-{cfg_key}", width="stretch")
        st.markdown("**Zones** (polygon points `x,y; x,y; ...`)")
        zones_df = st.data_editor(zones_to_df(base_cfg), num_rows="dynamic", key=f"zones-{cfg_key}", width="stretch")
        with st.expander("Speed calibration (optional)"):
            st.caption("4 image points (clockwise from top-left) that form a real-world rectangle on the ground.")
            sp = base_cfg.speed
            use_speed = st.checkbox("Enable speed estimation", value=sp is not None, key=f"sp-{cfg_key}")
            sp_pts = st.text_input(
                "Points",
                "; ".join(f"{x:.2f},{y:.2f}" for x, y in sp.source) if sp else "0.30,0.40; 0.70,0.40; 0.95,0.90; 0.05,0.90",
                key=f"sppts-{cfg_key}",
            )
            c1, c2 = st.columns(2)
            sp_w = c1.number_input("Width (m)", 0.5, 200.0, sp.width_m if sp else 7.0, key=f"spw-{cfg_key}")
            sp_l = c2.number_input("Length (m)", 0.5, 500.0, sp.length_m if sp else 20.0, key=f"spl-{cfg_key}")

    try:
        cfg = PipelineConfig(
            model=model,
            tracker=tracker,
            confidence=conf,
            classes=[CLASS_BY_NAME[c] for c in classes] or None,
            frame_stride=stride,
            anchor=base_cfg.anchor,
            lines=df_to_lines(lines_df),
            zones=df_to_zones(zones_df),
            speed=SpeedConfig([tuple(float(v) for v in p.split(",")) for p in sp_pts.split(";")], sp_w, sp_l) if use_speed else None,
            draw_heatmap=draw_heatmap,
            draw_trails=draw_trails,
        )
        cfg.validate()
        cfg_error = None
    except Exception as exc:  # invalid user input in the tables
        cfg, cfg_error = None, str(exc)

    with left:
        if cfg_error:
            st.error(f"Invalid configuration: {cfg_error}")
        elif source_kind != "Webcam (local only)":
            try:
                st.image(to_rgb(render_config(read_frame(source, 0), cfg)), caption="First frame with configuration", width="stretch")
            except Exception as exc:
                st.error(f"Could not read video: {exc}")
        else:
            st.info("Live preview is not available for the webcam; lines and zones are applied while processing.")
        if cfg is not None:
            st.download_button("Download config JSON", json.dumps(cfg.to_dict(), indent=2), "vigia_config.json", "application/json")

with tab_run:
    if cfg is None:
        st.warning("Fix the configuration first.")
    elif st.button("Run analysis", type="primary"):
        try:
            _, info = open_source(source if not source.isdigit() else int(source))
        except Exception as exc:
            st.error(str(exc))
            st.stop()
        if max_seconds:
            cfg.max_frames = int(max_seconds * info.fps)
        total = cfg.max_frames or info.total_frames or 0
        out_dir = ROOT / "runs" / "app" / time.strftime("%Y%m%d-%H%M%S")

        progress = st.progress(0.0, text="Loading model...")
        col_img, col_stats = st.columns([3, 1])
        frame_slot = col_img.empty()
        stats_slot = col_stats.empty()
        events_log: list[str] = []

        def on_frame(res, info_):
            for ev in res.events:
                label = getattr(ev, "direction", None) or getattr(ev, "event", "")
                where = getattr(ev, "line", None) or getattr(ev, "zone", "")
                events_log.append(f"`{ev.time_s:6.1f}s` #{ev.track_id} {ev.class_name} **{label}** {where}")
            if res.frame_index % (3 * cfg.frame_stride) == 0:
                frame_slot.image(to_rgb(res.annotated), width="stretch")
                stats_slot.markdown(
                    f"**{res.processing_fps:.1f} FPS**  \n**{len(res.detections)}** objects  \n\n" + "  \n".join(events_log[-12:])
                )
            if total:
                pct = min(1.0, (res.frame_index + 1) / total)
                progress.progress(pct, text=f"Frame {res.frame_index + 1}/{total}")

        pipeline = AnalyticsPipeline(cfg)
        report = pipeline.run(int(source) if source.isdigit() else source, output_video=out_dir / "annotated.mp4", on_frame=on_frame)
        progress.progress(1.0, text="Done")
        st.session_state["report"] = report
        st.session_state["config"] = cfg.to_dict()
        st.success("Analysis complete - open the **Results** tab.")
    else:
        st.caption("CPU: ~10-20 FPS with yolo11n at 640px. Set *Max seconds* for a quick test.")

with tab_res:
    report = st.session_state.get("report")
    if report is None:
        st.info("Run an analysis to see results.")
        st.stop()
    s = report.summary
    k = st.columns(5)
    k[0].metric("Unique objects", s["objects"]["unique_tracks"])
    k[1].metric("Moving objects", s["objects"]["moving_tracks"])
    k[2].metric("Peak at once", s["peak_concurrent_objects"]["count"])
    k[3].metric("Duration", f"{s['video']['duration_s']:.0f}s")
    k[4].metric("Speed", f"{s['performance']['processing_fps']} FPS")

    for name, ls in s["lines"].items():
        c = st.columns(4)
        c[0].metric(f"Line '{name}' · in", ls["in"])
        c[1].metric("out", ls["out"])
        c[2].metric("net", ls["net"])
        fmt = lambda d: ", ".join(f"{k} {v}" for k, v in d.items()) or "-"  # noqa: E731
        c[3].caption(f"**in:** {fmt(ls['in_by_class'])}  \n**out:** {fmt(ls['out_by_class'])}")
    for name, zs in s["zones"].items():
        c = st.columns(4)
        c[0].metric(f"Zone '{name}' · visitors", zs["unique_visitors"])
        c[1].metric("max occupancy", zs["max_occupancy"])
        c[2].metric("avg dwell", f"{zs['avg_dwell_s']}s")
        c[3].metric("max dwell", f"{zs['max_dwell_s']}s")
    if "speed_kmh" in s:
        st.dataframe(pd.DataFrame(s["speed_kmh"]).T.rename_axis("class").reset_index(), hide_index=True)

    v, h = st.columns([3, 2])
    if report.video_path and Path(report.video_path).exists():
        v.video(str(report.video_path))
    if report.heatmap is not None:
        h.image(to_rgb(report.heatmap), caption="Where objects spent time", width="stretch")

    ts = report.timeseries
    if not ts.empty:
        count_cols = [c for c in ts.columns if c.startswith("count_")]
        if count_cols:
            fig = px.line(
                ts,
                x="time_s",
                y=count_cols,
                title="Objects in frame by class",
                labels={"value": "objects", "time_s": "time (s)", "variable": "class"},
            )
            st.plotly_chart(fig, width="stretch")
        line_cols = [c for c in ts.columns if c.startswith("line_")]
        zone_cols = [c for c in ts.columns if c.startswith("zone_")]
        c1, c2 = st.columns(2)
        if line_cols:
            c1.plotly_chart(
                px.line(
                    ts, x="time_s", y=line_cols, title="Cumulative line crossings", labels={"value": "count", "time_s": "time (s)"}
                ),
                width="stretch",
            )
        if zone_cols:
            c2.plotly_chart(
                px.area(ts, x="time_s", y=zone_cols, title="Zone occupancy", labels={"value": "objects", "time_s": "time (s)"}),
                width="stretch",
            )

    st.subheader("Tracks")
    st.dataframe(report.tracks, width="stretch", hide_index=True)
    st.subheader("Events")
    st.dataframe(report.events, width="stretch", hide_index=True)

    d = st.columns(3)
    if report.video_path and Path(report.video_path).exists():
        d[0].download_button("Annotated video (MP4)", Path(report.video_path).read_bytes(), "annotated.mp4", "video/mp4")
    d[1].download_button("Data (CSV + JSON + heatmap)", results_zip(report), "vigia_results.zip", "application/zip")
    d[2].download_button("Summary JSON", json.dumps(s, indent=2), "summary.json", "application/json")
