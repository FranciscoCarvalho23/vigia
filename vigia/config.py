"""Configuration objects.

Lines and zones are stored in *normalised* coordinates (0-1) so a single config
works for any resolution of the same camera view.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

Point = tuple[float, float]

# COCO class ids most useful for video analytics
COCO_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class LineConfig:
    name: str
    start: Point
    end: Point
    # Number of pixels an anchor must move past the line before the side flips.
    # Prevents double counting when a box jitters on top of the line.
    hysteresis_px: float = 4.0

    def __post_init__(self):
        self.start = (float(self.start[0]), float(self.start[1]))
        self.end = (float(self.end[0]), float(self.end[1]))


@dataclass
class ZoneConfig:
    name: str
    polygon: list[Point]

    def __post_init__(self):
        self.polygon = [(float(x), float(y)) for x, y in self.polygon]
        if len(self.polygon) < 3:
            raise ValueError(f"Zone '{self.name}' needs at least 3 points")


@dataclass
class SpeedConfig:
    """Pixel -> metre calibration.

    ``source`` is a quadrilateral in the image (normalised, clockwise from
    top-left) that corresponds to a real rectangle of ``width_m`` x ``length_m``
    metres on the ground. A perspective transform maps image points to the
    ground plane, which makes speed estimates much more accurate than a single
    metres-per-pixel factor.
    """

    source: list[Point]
    width_m: float
    length_m: float

    def __post_init__(self):
        self.source = [(float(x), float(y)) for x, y in self.source]
        if len(self.source) != 4:
            raise ValueError("Speed calibration needs exactly 4 points")


@dataclass
class PipelineConfig:
    model: str = "yolo11n.pt"
    confidence: float = 0.3
    iou: float = 0.5
    image_size: int = 640
    classes: list[int] | None = None  # None = all COCO classes
    tracker: str = "bytetrack.yaml"
    device: str = "cpu"
    frame_stride: int = 1  # process every Nth frame (speed/accuracy trade-off)
    max_frames: int | None = None
    anchor: str = "bottom_center"
    trail_length: int = 30
    lines: list[LineConfig] = field(default_factory=list)
    zones: list[ZoneConfig] = field(default_factory=list)
    speed: SpeedConfig | None = None
    draw_heatmap: bool = False
    draw_trails: bool = True

    # ---------------------------------------------------------------- io
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PipelineConfig:
        data = dict(data)
        data["lines"] = [LineConfig(**ln) for ln in data.get("lines", [])]
        data["zones"] = [ZoneConfig(**zn) for zn in data.get("zones", [])]
        if data.get("speed"):
            data["speed"] = SpeedConfig(**data["speed"])
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        cfg = cls(**data)
        cfg.validate()
        return cfg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PipelineConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def validate(self) -> None:
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")
        names = [ln.name for ln in self.lines] + [zn.name for zn in self.zones]
        if len(names) != len(set(names)):
            raise ValueError("Line and zone names must be unique")
        for pts in [p for ln in self.lines for p in (ln.start, ln.end)] + [p for zn in self.zones for p in zn.polygon]:
            if not (0 <= pts[0] <= 1 and 0 <= pts[1] <= 1):
                raise ValueError(f"Coordinates must be normalised (0-1), got {pts}")
