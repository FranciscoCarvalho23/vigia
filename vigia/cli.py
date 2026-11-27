"""Command-line interface.

Examples
--------
    vigia run --source data/videos/pedestrians.avi --config configs/pedestrians.json --out runs/ped
    vigia run --source 0 --show                       # webcam, live window
    vigia benchmark --source data/videos/cars.mp4 --frames 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from vigia.config import PipelineConfig


def _load_config(args) -> PipelineConfig:
    cfg = PipelineConfig.load(args.config) if args.config else PipelineConfig()
    if args.model:
        cfg.model = args.model
    if args.conf is not None:
        cfg.confidence = args.conf
    if args.stride:
        cfg.frame_stride = args.stride
    if args.max_frames:
        cfg.max_frames = args.max_frames
    if args.classes:
        cfg.classes = [int(c) for c in args.classes.split(",")]
    if args.heatmap:
        cfg.draw_heatmap = True
    cfg.validate()
    return cfg


def cmd_run(args) -> int:
    from vigia.pipeline import AnalyticsPipeline

    cfg = _load_config(args)
    out_dir = Path(args.out)
    pipeline = AnalyticsPipeline(cfg)

    stop = {"flag": False}

    def on_frame(res, info):
        if args.show:
            import cv2

            cv2.imshow("Vigia", res.annotated)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                stop["flag"] = True
        if info.total_frames and res.frame_index % 25 == 0:
            pct = 100 * res.frame_index / info.total_frames
            print(f"\r  {pct:5.1f}%  frame {res.frame_index}/{info.total_frames}  {res.processing_fps:5.1f} FPS", end="", flush=True)
        for ev in res.events:
            if args.verbose:
                print(f"\n  [{ev.time_s:7.2f}s] {ev}")

    t0 = time.time()
    report = pipeline.run(
        args.source,
        output_video=None if args.no_video else out_dir / "annotated.mp4",
        on_frame=on_frame,
        should_stop=lambda: stop["flag"],
    )
    print()
    paths = report.export(out_dir)
    if report.video_path:
        paths["video"] = report.video_path
    print(json.dumps(report.summary, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s. Outputs:")
    for k, p in paths.items():
        print(f"  {k:<10} {p}")
    if args.show:
        import cv2

        cv2.destroyAllWindows()
    return 0


def cmd_benchmark(args) -> int:
    """Measure throughput for one or more model sizes on the same clip."""
    from vigia.pipeline import AnalyticsPipeline

    models = args.models.split(",")
    print(f"{'model':<12}{'imgsz':>6}{'ms/frame':>10}{'FPS':>8}{'tracks':>8}")
    for m in models:
        cfg = PipelineConfig(model=m, max_frames=args.frames, image_size=args.imgsz)
        rep = AnalyticsPipeline(cfg).run(args.source)
        perf = rep.summary["performance"]
        print(
            f"{m:<12}{args.imgsz:>6}{perf['ms_per_frame']:>10}{perf['processing_fps']:>8}{rep.summary['objects']['unique_tracks']:>8}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vigia", description="Object detection, tracking and video analytics")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="process a video file or camera")
    r.add_argument("--source", required=True, help="video path, URL or camera index (e.g. 0)")
    r.add_argument("--config", help="JSON config with lines/zones/speed calibration")
    r.add_argument("--out", default="runs/latest", help="output directory")
    r.add_argument("--model", help="YOLO weights, e.g. yolo11n.pt / yolo11s.pt")
    r.add_argument("--conf", type=float, help="confidence threshold")
    r.add_argument("--stride", type=int, help="process every Nth frame")
    r.add_argument("--max-frames", type=int)
    r.add_argument("--classes", help="comma-separated COCO class ids, e.g. 0,2")
    r.add_argument("--heatmap", action="store_true", help="draw heatmap on the output video")
    r.add_argument("--show", action="store_true", help="show a live preview window")
    r.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    r.add_argument("-v", "--verbose", action="store_true", help="print every event")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("benchmark", help="compare model speed on a clip")
    b.add_argument("--source", required=True)
    b.add_argument("--models", default="yolo11n.pt")
    b.add_argument("--frames", type=int, default=100)
    b.add_argument("--imgsz", type=int, default=640)
    b.set_defaults(func=cmd_benchmark)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
