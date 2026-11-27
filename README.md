# Vigia — Object Detection, Tracking & Video Analytics

Turn any fixed camera into structured data: **YOLO11** detects objects, **ByteTrack** follows each one across frames, and an analytics layer turns tracks into business metrics — directional line counts, zone occupancy and dwell time, ground-plane speed and heatmaps — served through a **Streamlit** dashboard and a CLI.

![demo](docs/demo.gif)

| Configure | Live processing | Results |
|---|---|---|
| ![](docs/app_configure.png) | ![](docs/app_running.png) | ![](docs/app_results.png) |

## Features

- **Detection + multi-object tracking** — Ultralytics YOLO11 (n/s/m) with ByteTrack or BoT-SORT; any of the 80 COCO classes.
- **Directional line counting** — in/out per class, with hysteresis and a segment-intersection test so jitter and objects passing beside the line are not counted.
- **Zones** — live occupancy, entries, unique visitors, dwell time; entry confirmation and exit grace period absorb border jitter and detection drop-outs.
- **Speed estimation** — perspective (homography) calibration maps pixels to metres on the ground plane; measured only inside the calibrated area.
- **Heatmaps** — log-scaled so walking paths stay visible next to places where someone stood still.
- **Outputs** — annotated H.264 video, `events.csv`, `tracks.csv`, `timeseries.csv`, `summary.json`, `heatmap.png`.
- **Resolution-independent configs** — lines/zones stored in normalised 0–1 coordinates (JSON).
- **Tested** — 40 fast tests with a scripted tracker (no model needed, runs in CI) + ground-truth regression tests with the real model.

## Quick start

```bash
git clone https://github.com/FranciscoCarvalho23/vigia && cd vigia
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_samples.py                     # sample videos + yolo11n weights (skips files that exist)
streamlit run app/streamlit_app.py                     # http://localhost:8501
```

CLI:

```bash
python -m vigia.cli run --source data/videos/traffic.mp4 --config configs/traffic.json --out runs/traffic
python -m vigia.cli run --source 0 --show --classes 0         # webcam, people only, live window
python -m vigia.cli benchmark --source data/videos/pedestrians.avi --models yolo11n.pt,yolo11s.pt
```

Docker: `docker build -t vigia . && docker run -p 8501:8501 vigia`

## Architecture

```mermaid
flowchart LR
    A[Video / webcam] --> B[video_io<br/>frame stride]
    B --> C[YoloTracker<br/>YOLO11 + ByteTrack]
    C -->|Detections<br/>boxes, ids, classes| D[TrackHistory<br/>class vote, trails]
    D --> E[LineCounter]
    D --> F[ZoneMonitor]
    D --> G[SpeedEstimator<br/>homography]
    D --> H[Heatmap]
    E & F & G & H --> I[annotate]
    E & F & G & H --> J[AnalyticsReport<br/>CSV / JSON / PNG]
    I --> K[VideoWriter<br/>H.264]
    J & K --> L[Streamlit app / CLI]
```

```
vigia/
  config.py        dataclasses + JSON (normalised coordinates, validation)
  geometry.py      signed distance, segment intersection, point-in-polygon (pure, vectorised)
  tracking.py      Detections container, Tracker protocol, YOLO wrapper
  analytics/       line_counter, zones, speed, heatmap, tracks
  annotate.py      drawing
  pipeline.py      orchestration + report
  video_io.py      reading, frame skipping, H.264 writing
  cli.py           `run` and `benchmark` commands
app/streamlit_app.py
tests/             unit, pipeline (scripted tracker) and ground-truth tests
```

The analytics depend only on a small `Tracker` protocol (`update(frame) -> Detections`), so the model can be swapped — and in tests it is replaced by a `FakeTracker` that replays scripted trajectories.

## Validation

Line counts were checked against **manual frame-by-frame counts** and are locked in as regression tests (`tests/test_ground_truth.py`):

| Video | What was counted | Ground truth | Vigia (yolo11n + ByteTrack) |
|---|---|---|---|
| `traffic.mp4` (38 s) | cars crossing the counting line | 8 in / 0 out | **8 in / 0 out** |
| `people.mp4` (50 s) | people entering the room | 7 in / 0 out | **7 in / 0 out** |
| `pedestrians.avi` (80 s) | 19 detected crossings, each inspected before/after | — | 19/19 real crossings, correct direction (precision check only) |

On the pedestrian clip recall was not measured: groups walking together and occlusions behind the lamp post cause occasional ID switches, which can hide a crossing.

**CPU throughput** (2 vCPU, 640 px, includes tracking + analytics + drawing):

| Model | ms/frame | FPS | Tracks found (pedestrians, 150 frames) |
|---|---|---|---|
| yolo11n | 80 | 12.5 | 16 |
| yolo11s | 180 | 5.6 | 24 |

`yolo11s` picks up more small, distant people at 2.2× the cost. Use `frame_stride` or a GPU (`device: "cuda"`) for real-time on larger models.

## Design decisions

- **Bottom-centre anchor**: where an object touches the ground — the right point for ground-plane logic (lines, zones, speed). Configurable to `center` for top-down views.
- **Hysteresis + segment test for lines**: a box sitting on the line jitters by a few pixels every frame; without a dead band each wobble is a "crossing". The segment test stops objects walking past the end of a short line from being counted.
- **Debounced zones**: entry confirmed after 0.5 s inside; exit only after 0.5 s outside or undetected. On the pedestrian clip this reduced bogus entries from 20 to 15 in the first 20 s.
- **Majority-vote class per track**: detectors flicker between `car` and `truck`; counting uses the track's dominant class.
- **Homography for speed**: one metres-per-pixel factor is wrong under perspective (far pixels cover more ground). Speed uses a 1 s window to average out box jitter, and is not reported outside the calibrated area where the transform extrapolates.
- **Video time, not wall-clock time**: `t = frame_index / fps`, so results are deterministic and independent of processing speed.

## Limitations & next steps

- The speed calibration in `configs/traffic.json` assumes a 7 m × 18 m road section; real measurements are needed for accurate km/h.
- ID switches under heavy occlusion — re-identification (BoT-SORT with ReID, or a dedicated ReID model) would help.
- Counts depend on the model version; pin `ultralytics` if exact reproducibility matters.
- Next: RTSP streams with a frame queue, export to ONNX/OpenVINO for faster CPU inference, a database sink (SQLite/Postgres) for long-running deployments, and fine-tuning on a custom dataset.

## Related projects

- [siteguard](https://github.com/FranciscoCarvalho23/siteguard) — PPE compliance detection: fine-tuned YOLO11, worker-level evaluation, ONNX Runtime + FastAPI.
- [pullup-counter](https://github.com/FranciscoCarvalho23/pullup-counter) — real-time pull-up counter with pose estimation (MediaPipe).

## Sample data

- `pedestrians.avi` — OpenCV sample (`samples/data/vtest.avi`)
- `traffic.mp4` — from [ahmetozlu/vehicle_counting_tensorflow](https://github.com/ahmetozlu/vehicle_counting_tensorflow)
- `people.mp4` — [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos)

Weights: Ultralytics YOLO11 (AGPL-3.0). Code in this repository: MIT.
