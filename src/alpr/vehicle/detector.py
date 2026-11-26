"""Model 1: vehicle detector and classifier (YOLO), producing contract ``VehicleROI`` objects.

Works with two kinds of weights:

* a COCO-pretrained YOLO (``yolo11n.pt``): COCO class ids 2/3/5/7 are mapped to car/motorcycle/bus/truck;
* our fine-tuned model, whose classes are already ``car, truck, bus, motorcycle``.

``detect`` handles still images. ``track`` keeps vehicle identities across video frames with
ByteTrack (Ultralytics), so one object must be used per video stream.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from alpr.contracts import BBox, VehicleClass, VehicleROI
from alpr.vehicle.preprocessing import enhance_vehicle

_NAME_TO_CLASS = {
    "car": VehicleClass.CAR,
    "truck": VehicleClass.TRUCK,
    "bus": VehicleClass.BUS,
    "motorcycle": VehicleClass.MOTORCYCLE,
    "motorbike": VehicleClass.MOTORCYCLE,
}


class YoloVehicleDetector:
    def __init__(
        self,
        weights: str | Path,
        conf: float = 0.35,
        iou: float = 0.5,
        imgsz: int = 640,
        enhance: bool = False,
        pad: float = 0.04,
        min_size: int = 24,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        names = self.model.names  # {id: name}
        self.class_map = {i: _NAME_TO_CLASS[n] for i, n in names.items() if n in _NAME_TO_CLASS}
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.enhance, self.pad, self.min_size, self.device = enhance, pad, min_size, device

    def _rois(self, frame: np.ndarray, result) -> list[VehicleROI]:
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        rois = []
        for (x1, y1, x2, y2), cls, score, track_id in zip(
            boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist(), ids
        ):
            w, h = x2 - x1, y2 - y1
            if min(w, h) < self.min_size or cls not in self.class_map:
                continue
            try:
                bbox = BBox.from_float(x1 - self.pad * w, y1 - self.pad * h, x2 + self.pad * w, y2 + self.pad * h,
                                       frame.shape)
            except ValueError:
                continue
            crop = bbox.crop(frame)
            rois.append(VehicleROI(
                vehicle_id=len(rois), bbox=bbox, vehicle_class=self.class_map[cls], confidence=float(score),
                crop=crop, enhanced_crop=enhance_vehicle(crop) if self.enhance else None, track_id=track_id,
            ))
        return rois

    def _classes(self) -> list[int]:
        return sorted(self.class_map)

    def detect(self, frame: np.ndarray, detect_on: np.ndarray | None = None) -> list[VehicleROI]:
        """Vehicles in ``frame``. ``detect_on`` (same size, e.g. an enhanced frame) is what the model
        looks at; crops are always cut from the original ``frame``."""
        result = self.model.predict(frame if detect_on is None else detect_on, conf=self.conf, iou=self.iou,
                                    imgsz=self.imgsz, classes=self._classes(), device=self.device, verbose=False)[0]
        return self._rois(frame, result)

    def track(self, frame: np.ndarray, detect_on: np.ndarray | None = None) -> list[VehicleROI]:
        result = self.model.track(frame if detect_on is None else detect_on, persist=True, tracker="bytetrack.yaml",
                                  conf=self.conf, iou=self.iou, imgsz=self.imgsz, classes=self._classes(),
                                  device=self.device, verbose=False)[0]
        return self._rois(frame, result)
