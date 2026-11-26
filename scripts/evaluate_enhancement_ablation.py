"""With vs without enhancement, measured at the stage each step is meant to help.

Weights and test images are fixed; only the preprocessing changes. Every test runs twice: on the
images as recorded, and on a dark and noisy copy (30 % brightness + noise), where enhancement
is expected to matter.

| Step                  | Applied to                  | Measured with                                  |
|-----------------------|-----------------------------|------------------------------------------------|
| Clean up the photo    | whole frame, before Model 1 | vehicle AP@0.5 (any vehicle) and recall by size |
| Enhance each vehicle  | vehicle crop, before Model 2| plate detector P / R / mAP, near and far crops  |
| Straighten plates     | plate crop, before Model 3  | exact plate accuracy and CER                    |
| Enhance plates        | plate crop, before Model 3  | exact plate accuracy and CER                    |

End-to-end accuracy (all steps together on full photos) needs the hand-checked sheet, see
``scripts/plate/evaluate_plate_side.py``.

Writes ``experiments/ablation/enhancement_v1.json``.
Usage:  python scripts/evaluate_enhancement_ablation.py [--frames 600]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from alpr.evaluation.detection_metrics import Box, evaluate
from alpr.evaluation.text_metrics import text_metrics
from alpr.plate.enhancement import enhance_plate
from alpr.plate.ocr import CRNNPlateReader
from alpr.plate.rectification import rectify
from alpr.vehicle.preprocessing import enhance_frame, enhance_vehicle

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"


def degrade(img: np.ndarray, seed: int) -> np.ndarray:
    """Night-like copy: 30 % of the brightness plus sensor noise (fixed seed per image)."""
    noise = np.random.default_rng(seed).normal(0, 10, img.shape)
    return np.clip(img.astype(np.float32) * 0.3 + noise, 0, 255).astype(np.uint8)


CONDITIONS = {"as recorded": lambda img, seed: img, "dark and noisy": degrade}


def vehicle_stage(n_frames: int) -> dict:
    from ultralytics import YOLO

    weights = WEIGHTS / "vehicle_yolo11n_v1.pt"
    if not weights.exists():
        weights = WEIGHTS / "yolo11n.pt"
    model = YOLO(str(weights))
    keep = [i for i, n in model.names.items() if n in ("car", "truck", "bus", "motorcycle")]
    list_file = ROOT / "data" / "processed" / "vehicle_det_v1" / "test_ua_detrac.txt"
    images = [Path(p) for p in list_file.read_text().split()]
    images = images[:: max(1, len(images) // n_frames)][:n_frames]
    gts, frames = [], {}
    for p in images:
        img = cv2.imread(str(p))
        frames[p.name] = img
        h, w = img.shape[:2]
        label = Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")
        for line in label.read_text().splitlines():
            _, cx, cy, bw, bh = map(float, line.split()[:5])
            gts.append(Box(p.name, 0, ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    out = {"model": weights.name, "images": len(images), "vehicles": len(gts), "source": "UA-DETRAC test videos"}
    for cond, make in CONDITIONS.items():
        out[cond] = {}
        for label, prep in (("off", lambda x: x), ("on", enhance_frame)):
            preds = []
            for k, (name, img) in enumerate(frames.items()):
                r = model.predict(prep(make(img, k)), conf=0.001, iou=0.6, classes=keep, verbose=False)[0]
                preds += [Box(name, 0, tuple(b), s) for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
            res = evaluate(preds, gts, ["vehicle"])
            out[cond][label] = {"AP50_any_vehicle": res["mAP50"],
                                "by_size": {b: {"AP50": v["mAP50"], "recall": v["recall"], "n": v["n_gt"]}
                                            for b, v in res["per_size"].items()}}
            print("frame clean-up", cond, label, round(res["mAP50"], 4),
                  {b: round(v["mAP50"], 4) for b, v in res["per_size"].items()})
    return out


def plate_detection_stage() -> dict:
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS / "plate_yolo11n_v1.pt"))
    data = ROOT / "data" / "processed" / "plate_det_v1"
    out = {"model": "plate_yolo11n_v1.pt"}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        roots = {}
        for ci, (cond, make) in enumerate(CONDITIONS.items()):
            for label, prep in (("off", lambda x: x), ("on", enhance_vehicle)):
                root = tmp / f"c{ci}_{label}"
                roots[(cond, label)] = root
                for split in ("test", "test_small"):
                    (root / "images" / split).mkdir(parents=True)
                    (root / "labels" / split).mkdir(parents=True)
                    for k, img_path in enumerate(sorted((data / "images" / split).glob("*.jpg"))):
                        img = make(cv2.imread(str(img_path)), k)
                        cv2.imwrite(str(root / "images" / split / img_path.name), prep(img))
                        lab = data / "labels" / split / (img_path.stem + ".txt")
                        (root / "labels" / split / lab.name).write_text(lab.read_text())
        for cond in CONDITIONS:
            out[cond] = {}
            for scale, split in (("near", "test"), ("far", "test_small")):
                out[cond][scale] = {}
                for label in ("off", "on"):
                    root = roots[(cond, label)]
                    yaml = tmp / f"{abs(hash((cond, scale, label)))}.yaml"
                    yaml.write_text(f"path: {root}\ntrain: images/{split}\nval: images/{split}\nnames:\n  0: license_plate\n")
                    m = model.val(data=str(yaml), split="val", imgsz=416, batch=32, verbose=False, plots=False,
                                  project=str(tmp / "runs"), name="v")
                    out[cond][scale][label] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                                               "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}
                    print("vehicle enhancement", cond, scale, label,
                          {k: round(v, 4) for k, v in out[cond][scale][label].items()})
    return out


def ocr_stage() -> dict:
    sys.path.insert(0, str(ROOT / "scripts" / "plate"))
    from train_ocr import load_real_splits

    reader = CRNNPlateReader(WEIGHTS / "ocr_crnn_mixed_v1.pt")
    test = load_real_splits(seed=42)["test"]
    images = [cv2.imread(str(p)) for p, _ in test]
    truth = [t for _, t in test]
    variants = {
        "nothing": lambda x: x,
        "straighten": rectify,
        "enhance": enhance_plate,
        "straighten+enhance": lambda x: enhance_plate(rectify(x)),
    }
    out = {"model": "ocr_crnn_mixed_v1.pt", "plates": len(test)}
    for cond, make in CONDITIONS.items():
        out[cond] = {}
        inputs = [make(img, k) for k, img in enumerate(images)]
        for name, fn in variants.items():
            preds = [p for p, _ in reader.read_batch([fn(i) for i in inputs])]
            m = text_metrics(preds, truth)
            out[cond][name] = {"exact": m["exact"], "cer": m["cer"]}
            print("plate steps", cond, name, {k: round(v, 4) for k, v in out[cond][name].items()})
    return out


def figure(report: dict) -> None:
    """Three small panels, one per stage: off vs on, as recorded and dark and noisy."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    off_c, on_c = "#2a78d6", "#eb6834"
    conds = ["as recorded", "dark and noisy"]
    m1 = report["frame_cleanup_vs_model1"]
    m2 = report["vehicle_enhancement_vs_model2"]
    m3 = report["plate_steps_vs_model3"]
    panels = [
        ("Clean up the photo\nModel 1: vehicles found (AP@0.5)", [m1[c]["off"]["AP50_any_vehicle"] for c in conds],
         [m1[c]["on"]["AP50_any_vehicle"] for c in conds]),
        ("Enhance each vehicle\nModel 2: far plates (mAP@0.5)", [m2[c]["far"]["off"]["mAP50"] for c in conds],
         [m2[c]["far"]["on"]["mAP50"] for c in conds]),
        ("Enhance plates\nModel 3: plates read fully right", [m3[c]["nothing"]["exact"] for c in conds],
         [m3[c]["enhance"]["exact"] for c in conds]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor="#fcfcfb", sharey=True)
    x = np.arange(len(conds))
    for ax, (title, off, on) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        b1 = ax.bar(x - 0.19, [100 * v for v in off], 0.36, color=off_c, label="step off")
        b2 = ax.bar(x + 0.19, [100 * v for v in on], 0.36, color=on_c, label="step on")
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=9, color="#52514e")
        ax.set_xticks(x, conds)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 105)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("%")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="lower center", frameon=False)
    fig.suptitle("With vs without enhancement (same weights, same test images)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = ROOT / "runs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "enhancement_ablation.png", dpi=160)
    print("figure", out / "enhancement_ablation.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600, help="UA-DETRAC test frames for the frame clean-up test")
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from the saved JSON")
    args = ap.parse_args()
    saved = ROOT / "experiments" / "ablation" / "enhancement_v1.json"
    if args.figure_only:
        return figure(json.loads(saved.read_text()))
    report = {
        "frame_cleanup_vs_model1": vehicle_stage(args.frames),
        "vehicle_enhancement_vs_model2": plate_detection_stage(),
        "plate_steps_vs_model3": ocr_stage(),
    }
    out = ROOT / "experiments" / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "enhancement_v1.json").write_text(json.dumps(report, indent=2))
    print("wrote", out / "enhancement_v1.json")
    figure(report)


if __name__ == "__main__":
    main()
