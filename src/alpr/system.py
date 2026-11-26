"""The complete system used by the app and the evaluation scripts.

Loads the three models once and runs one frame with switchable settings:

    frame ─► [frame enhancement] ─► Model 1 vehicles (+ tracking for video) ─► [vehicle enhancement]
          ─► Model 2 plate ─► [deskew] ─► [plate enhancement] ─► Model 3 OCR ─► Tunisian validation

``pipeline.process_frame`` stays the minimal, model-agnostic orchestrator used by the contract
tests; this module adds the settings, the enhancement steps and video tracking.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from alpr.contracts import FrameResult
from alpr.plate.recognizer import TunisianPlateRecognizer
from alpr.vehicle.detector import YoloVehicleDetector
from alpr.vehicle.preprocessing import enhance_frame

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights"


@dataclass(frozen=True)
class Settings:
    frame_enhance: bool = False
    vehicle_enhance: bool = False
    plate_deskew: bool = False
    plate_enhance: bool = False
    vehicle_conf: float = 0.35
    plate_conf: float = 0.25
    vehicle_model: str = "default"  # key of VEHICLE_MODELS; "default" = DEFAULT_VEHICLE_MODEL

    @classmethod
    def from_dict(cls, data: dict | None) -> Settings:
        if not data:
            return cls()
        fields = cls.__dataclass_fields__
        kwargs = {}
        for key, value in data.items():
            if key not in fields:
                continue
            kind = fields[key].type
            kwargs[key] = float(value) if kind == "float" else str(value) if kind == "str" else bool(value)
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return asdict(self)

    def all_off(self) -> Settings:
        return Settings(vehicle_conf=self.vehicle_conf, plate_conf=self.plate_conf, vehicle_model=self.vehicle_model)


# Model 1 candidates the app can switch between (results: experiments/vehicle_det/comparison_v1.json)
VEHICLE_MODELS = {
    "pretrained": ("COCO-pretrained YOLO11n", "yolo11n.pt"),
    "v1": ("Fine-tuned v1, traffic cameras", "vehicle_yolo11n_v1.pt"),
    "v2": ("Fine-tuned v2, balanced", "vehicle_yolo11n_v2.pt"),
}
DEFAULT_VEHICLE_MODEL = "pretrained"  # best on near/street photos; v1/v2 are better on traffic cameras (docs/vehicle_side.md)


def available_vehicle_models() -> dict[str, tuple[str, Path]]:
    return {k: (label, WEIGHTS / f) for k, (label, f) in VEHICLE_MODELS.items() if (WEIGHTS / f).exists()}


def default_vehicle_weights() -> Path:
    models = available_vehicle_models()
    key = DEFAULT_VEHICLE_MODEL if DEFAULT_VEHICLE_MODEL in models else next(iter(models))
    return models[key][1]


class ALPRSystem:
    def __init__(
        self,
        vehicle_weights: str | Path | None = None,
        plate_weights: str | Path = WEIGHTS / "plate_yolo11n_v1.pt",
        ocr_weights: str | Path = WEIGHTS / "ocr_crnn_mixed_v1.pt",
        device: str | None = None,
    ):
        self.vehicle_weights = Path(vehicle_weights or default_vehicle_weights())
        self.device = device
        self.vehicles = YoloVehicleDetector(self.vehicle_weights, device=device)
        self._detectors: dict[Path, YoloVehicleDetector] = {self.vehicle_weights: self.vehicles}
        self.plates = TunisianPlateRecognizer(plate_weights, ocr_weights, device=device)
        self.lock = threading.Lock()  # one GPU, many web requests: run frames one at a time

    def weights_for(self, settings: Settings) -> Path:
        models = available_vehicle_models()
        return models[settings.vehicle_model][1] if settings.vehicle_model in models else self.vehicle_weights

    def detector_for(self, settings: Settings) -> YoloVehicleDetector:
        weights = self.weights_for(settings)
        if weights not in self._detectors:
            self._detectors[weights] = YoloVehicleDetector(weights, device=self.device)
        return self._detectors[weights]

    def new_tracker(self, settings: Settings | None = None) -> YoloVehicleDetector:
        """A separate vehicle detector for one video stream (the tracker state lives in the model)."""
        weights = self.weights_for(settings) if settings else self.vehicle_weights
        return YoloVehicleDetector(weights, device=self.device)

    def run(
        self,
        frame: np.ndarray,
        settings: Settings = Settings(),
        tracker: YoloVehicleDetector | None = None,
        frame_index: int | None = None,
    ) -> tuple[FrameResult, np.ndarray | None]:
        """Process one BGR frame. Returns the result and the enhanced frame (None when that step is off)."""
        with self.lock:
            start = perf_counter()
            enhanced = enhance_frame(frame) if settings.frame_enhance else None
            after_enhance = perf_counter()

            detector = tracker or self.detector_for(settings)
            detector.conf, detector.enhance = settings.vehicle_conf, settings.vehicle_enhance
            vehicles = (detector.track if tracker else detector.detect)(frame, detect_on=enhanced)
            after_vehicles = perf_counter()

            rec = self.plates
            rec.enhance, rec.rectify_plates = settings.plate_enhance, settings.plate_deskew
            rec.detector.conf = settings.plate_conf
            plates = [p for v in vehicles for p in rec.recognize(v)]
            end = perf_counter()

        result = FrameResult(
            vehicles=vehicles, plates=plates, frame_index=frame_index,
            timings_ms={
                "enhance": (after_enhance - start) * 1000,
                "vehicles": (after_vehicles - after_enhance) * 1000,
                "plates": (end - after_vehicles) * 1000,
                "total": (end - start) * 1000,
            },
        )
        return result, enhanced
