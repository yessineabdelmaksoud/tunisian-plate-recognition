"""Train Model 1: fine-tune a COCO-pretrained YOLO on ``vehicle_det_v1`` (car, truck, bus, motorcycle).

Outputs
* ``runs/vehicle_det/<name>/``      Ultralytics run (results.csv/png curves, PR curves, confusion matrix)
* ``weights/<name>.pt``             best weights (default name vehicle_<model>_v1)

Then run ``evaluate_vehicle_detector.py`` to compare with the pretrained model on the same test images.

Usage:  python scripts/vehicle/train_vehicle_detector.py --epochs 30
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "vehicle_det_v1" / "data.yaml"))
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo11n.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    stem = Path(args.model).stem
    name = args.name or f"vehicle_{stem}_v1"
    YOLO(args.model).train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, seed=args.seed,
        deterministic=True, patience=10, project=str(ROOT / "runs" / "vehicle_det"), name=name, exist_ok=True,
        plots=True, verbose=False, workers=8,
    )
    best = ROOT / "runs" / "vehicle_det" / name / "weights" / "best.pt"
    (ROOT / "weights").mkdir(exist_ok=True)
    target = ROOT / "weights" / f"{name}.pt"  # named after the run, so versions never overwrite each other
    shutil.copy(best, target)
    print("saved", target)


if __name__ == "__main__":
    main()
