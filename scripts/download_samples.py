"""Download the sample videos and YOLO11n weights used by the demos and tests.

    python scripts/download_samples.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    # OpenCV sample - pedestrians at a campus junction (768x576, 10 fps, 80 s)
    "data/videos/pedestrians.avi": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi",
    # Residential street traffic (640x352, 24 fps, 38 s)
    "data/videos/traffic.mp4": "https://raw.githubusercontent.com/ahmetozlu/vehicle_counting_tensorflow/master/input_video.mp4",
    # Intel IoT DevKit sample - people walking into a room (768x432, 12 fps, 50 s)
    "data/videos/people.mp4": "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4",
    # Ultralytics YOLO11 nano weights (COCO, 80 classes)
    "data/weights/yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
}


def main() -> int:
    for rel, url in FILES.items():
        dest = ROOT / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"ok       {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"download {rel} ...", end=" ", flush=True)
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"{dest.stat().st_size / 1e6:.1f} MB")
        except Exception as exc:  # network errors should not hide the others
            print(f"FAILED ({exc})")
            dest.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
