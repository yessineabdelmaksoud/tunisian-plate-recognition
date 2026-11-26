"""Compare Model 1 candidates on the same held-out images, with a breakdown by vehicle size.

* ``pretrained``: COCO YOLO11n, its car/motorcycle/bus/truck classes mapped to ours (no training)
* ``fine-tuned``: our YOLO11n trained on ``vehicle_det_v1``

Reports, per test source (UA-DETRAC traffic video, Open Images photos):
* mAP@0.5 over the 4 classes, and per class;
* AP@0.5 with classes ignored ("any vehicle"): did the model find the vehicle at all;
* AP@0.5 and recall by size: small < 32² px, medium, large > 96² px (in the original image);
* inference time per image.

Writes ``experiments/vehicle_det/comparison_v1.json`` and ``runs/figures/vehicle_detector_sizes.png``.

Usage:  python scripts/vehicle/evaluate_vehicle_detector.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from alpr.evaluation.detection_metrics import Box, evaluate

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["car", "truck", "bus", "motorcycle"]
COCO_TO_OURS = {2: 0, 7: 1, 5: 2, 3: 3}


def ground_truth(images: list[Path]) -> tuple[list[Box], dict[str, tuple[int, int]]]:
    gts, sizes = [], {}
    for img_path in images:
        h, w = cv2.imread(str(img_path)).shape[:2]
        sizes[img_path.name] = (w, h)
        label = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
        for line in label.read_text().splitlines() if label.exists() else []:
            c, cx, cy, bw, bh = map(float, line.split()[:5])
            gts.append(Box(img_path.name, int(c), ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return gts, sizes


def predict(weights: Path, images: list[Path], class_map: dict[int, int] | None, imgsz: int) -> tuple[list[Box], float]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    preds, times = [], []
    model.predict(str(images[0]), imgsz=imgsz, verbose=False)  # warm-up
    for p in images:
        t0 = time.perf_counter()
        r = model.predict(str(p), imgsz=imgsz, conf=0.001, iou=0.6, max_det=300, verbose=False)[0]
        times.append((time.perf_counter() - t0) * 1000)
        for xyxy, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            if class_map is not None:
                if c not in class_map:
                    continue
                c = class_map[c]
            preds.append(Box(p.name, c, tuple(xyxy), s))
    return preds, float(np.median(times))


def agnostic(boxes: list[Box]) -> list[Box]:
    return [Box(b.image, 0, b.xyxy, b.score) for b in boxes]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed" / "vehicle_det_v1"))
    ap.add_argument("--pretrained", default=str(ROOT / "weights" / "yolo11n.pt"))
    ap.add_argument("--finetuned", nargs="+", default=[str(ROOT / "weights" / "vehicle_yolo11n_v1.pt"),
                                                       str(ROOT / "weights" / "vehicle_yolo11n_v2.pt")])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from the saved JSON")
    args = ap.parse_args()
    if args.figure_only:
        return figure(json.loads((ROOT / "experiments" / "vehicle_det" / "comparison_v1.json").read_text()))

    data = Path(args.data)
    labels = {"vehicle_yolo11n_v1": "Fine-tuned v1, traffic cameras", "vehicle_yolo11n_v2": "Fine-tuned v2, balanced"}
    candidates = {"COCO-pretrained YOLO11n": (Path(args.pretrained), COCO_TO_OURS)}
    for w in map(Path, args.finetuned):
        if w.exists():
            candidates[labels.get(w.stem, w.stem)] = (w, None)

    report = {"classes": CLASSES, "imgsz": args.imgsz, "sources": {}, "models": {}}
    all_gts, all_preds = [], {name: [] for name in candidates}
    times = {name: [] for name in candidates}
    for list_file in sorted(data.glob("test_*.txt")):
        source = list_file.stem.removeprefix("test_")
        images = [Path(p) for p in list_file.read_text().split()]
        gts, _ = ground_truth(images)
        all_gts += gts
        report["sources"][source] = {"images": len(images), "objects": len(gts), "models": {}}
        for name, (weights, cmap) in candidates.items():
            preds, ms = predict(weights, images, cmap, args.imgsz)
            all_preds[name] += preds
            times[name].append(ms)
            res = evaluate(preds, gts, CLASSES)
            res["any_vehicle"] = evaluate(agnostic(preds), agnostic(gts), ["vehicle"])
            res["any_vehicle_AP50"] = res["any_vehicle"]["mAP50"]
            res["ms_per_image"] = ms
            report["sources"][source]["models"][name] = res
            print(source, name, f"mAP50 {res['mAP50']:.3f} any {res['any_vehicle_AP50']:.3f}",
                  "any-vehicle AP by size", {k: round(v["mAP50"], 3) for k, v in res["any_vehicle"]["per_size"].items()},
                  "recall", {k: round(v["recall"], 3) for k, v in res["any_vehicle"]["per_size"].items()},
                  "per class", {k: round(v["AP50"], 3) for k, v in res["per_class"].items()})

    for name in candidates:
        res = evaluate(all_preds[name], all_gts, CLASSES)
        res["any_vehicle"] = evaluate(agnostic(all_preds[name]), agnostic(all_gts), ["vehicle"])
        res["any_vehicle_AP50"] = res["any_vehicle"]["mAP50"]
        res["ms_per_image"] = float(np.mean(times[name]))
        report["models"][name] = res
    report["summary"] = ("Same held-out images for both models: UA-DETRAC test videos (traffic cameras, many small "
                         "vehicles) and Open Images test photos (mostly near). Sizes follow COCO: small < 32x32 px.")
    out = ROOT / "experiments" / "vehicle_det"
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison_v1.json").write_text(json.dumps(report, indent=2))
    print("wrote", out / "comparison_v1.json")
    figure(report)


def figure(report: dict) -> None:
    """Two panels, traffic cameras and close-up photos: AP@0.5 (any vehicle) by vehicle size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    buckets = ["small", "medium", "large"]
    titles = {"ua_detrac": "Traffic cameras (UA-DETRAC test videos)", "open_images": "Close-up photos (Open Images test)"}
    sources = [s for s in ("ua_detrac", "open_images") if s in report["sources"]]
    fig, axes = plt.subplots(1, len(sources), figsize=(12, 4.6), facecolor="#fcfcfb", sharey=True, squeeze=False)
    for ax, src in zip(axes[0], sources):
        models = report["sources"][src]["models"]
        names = list(models)
        x = np.arange(len(buckets))
        width = 0.8 / len(names)
        for i, name in enumerate(names):
            vals = [100 * models[name]["any_vehicle"]["per_size"][b]["mAP50"] for b in buckets]
            ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width * 0.92, color=colors[i], label=name)
        counts = [models[names[0]]["any_vehicle"]["per_size"][b]["n_gt"] for b in buckets]
        ax.set_xticks(x, [f"{b}\n({n} vehicles)" for b, n in zip(buckets, counts)])
        ax.set_title(titles.get(src, src), fontsize=11)
        ax.set_ylim(0, 100)
        ax.set_facecolor("#fcfcfb")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9")
        ax.set_axisbelow(True)
    axes[0][0].set_ylabel("AP@0.5, any vehicle (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=len(labels), loc="lower center", frameon=False, fontsize=9)
    fig.suptitle("Finding vehicles by size, held-out test images", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = ROOT / "runs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "vehicle_detector_sizes.png", dpi=160)
    print("figure", out / "vehicle_detector_sizes.png")


if __name__ == "__main__":
    main()
