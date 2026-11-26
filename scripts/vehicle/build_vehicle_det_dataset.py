"""Build the Model 1 dataset: near and far vehicles with harmonized classes, in YOLO format.

Sources (``scripts/download_data.py``):
* UA-DETRAC (YOLO copy, every 4th video frame): traffic cameras, many small/far vehicles,
  every vehicle labelled; train/val/test already split by video sequence.
* Open Images "Cars Detection": photos with mostly near vehicles; adds motorcycles and trucks.

Rejected after inspection: the Kaggle "traffic detection project" set (trucks labelled as car,
many vehicles left unlabelled, salt-and-pepper augmentation baked into the images).

Classes: 0 car, 1 truck, 2 bus, 3 motorcycle (same order as ``VehicleClass``). Each source's own
names are mapped explicitly; unmapped labels (person, bicycle...) are dropped.

This UA-DETRAC copy has ONE class ("vehicle") and blacks out the official ignore regions. Its boxes are
kept as drawn by people; only their class comes from a larger COCO model used as a teacher (YOLO11m):
the teacher box with IoU >= 0.5 gives car/truck/bus/motorcycle, unmatched boxes stay "car". The share
of matched boxes and the resulting class counts are printed and saved in ``teacher_stats.json``.

Consecutive video frames are near-identical, so UA-DETRAC is subsampled (``--detrac-step``) and
split by sequence, never by frame. Images are symlinked, labels rewritten, so the set costs little disk.

Usage:  python scripts/vehicle/build_vehicle_det_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CLASSES = ["car", "truck", "bus", "motorcycle"]
NAME_MAP = {
    "car": "car", "van": "car", "ambulance": "car", "suv": "car", "taxi": "car",
    "truck": "truck", "others": "truck", "other": "truck", "lorry": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "motor": "motorcycle",
}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}


def find_yaml(root: Path) -> Path:
    hits = sorted(root.rglob("data.yaml")) + sorted(root.rglob("*.yaml"))
    if not hits:
        raise SystemExit(f"no data.yaml under {root}")
    return hits[0]


def read_names(text: str) -> list[str]:
    """Class names from a YOLO data.yaml: ``names: ['a', 'b']`` or an indented ``0: a`` block."""
    inline = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
    if inline:
        return [n.strip().strip("'\"") for n in inline.group(1).split(",") if n.strip()]
    block = re.search(r"^names:\s*\n((?:[ \t]+\S.*\n?)+)", text, re.M)
    if block:
        pairs = re.findall(r"^[ \t]+(\d+)\s*:\s*(.+)$", block.group(1), re.M)
        return [n.strip().strip("'\"") for _, n in sorted(pairs, key=lambda kv: int(kv[0]))]
    raise SystemExit("no class names found in data.yaml")


def class_mapping(yaml_path: Path) -> dict[int, int]:
    names = read_names(yaml_path.read_text())
    mapping = {}
    for i, n in enumerate(names):
        target = NAME_MAP.get(str(n).strip().lower())
        if target:
            mapping[i] = CLASSES.index(target)
    print(f"  {yaml_path.relative_to(RAW)}: {names} -> {[(names[i], CLASSES[c]) for i, c in mapping.items()]}")
    return mapping


def sequence_of(name: str) -> str:
    m = re.match(r"(MVI_\d+)", name)
    return m.group(1) if m else name


def frame_number(name: str) -> int:
    m = re.search(r"img(\d+)", name)
    return int(m.group(1)) if m else 0


def collect(source: str, root: Path, step: int = 1) -> list[tuple[str, Path, Path]]:
    """(split, image, label) triples; for video data keep every ``step``-th kept frame per sequence."""
    items = []
    for img_dir in sorted(root.rglob("images")):
        split = SPLIT_ALIASES.get(img_dir.parent.name.lower())
        if split is None or not img_dir.is_dir():
            continue
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if step > 1:
            per_seq: dict[str, list[Path]] = {}
            for p in images:
                per_seq.setdefault(sequence_of(p.name), []).append(p)
            images = [p for seq in per_seq.values() for p in sorted(seq, key=lambda q: frame_number(q.name))[::step]]
        for p in images:
            label = img_dir.parent / "labels" / (p.stem + ".txt")
            items.append((split, p, label))
    print(f"  {source}: {Counter(s for s, _, _ in items)}")
    return items


COCO_TO_OURS = {2: 0, 7: 1, 5: 2, 3: 3}  # car, truck, bus, motorcycle


def teacher_classes(items, teacher_weights: Path, iou_min: float = 0.5) -> tuple[dict[Path, list[int]], dict]:
    """Class per labelled box for single-class sources, taken from the best-overlapping teacher box."""
    from ultralytics import YOLO

    teacher = YOLO(str(teacher_weights))
    classes_by_image, matched, total, counts = {}, 0, 0, Counter()
    paths = [img for _, img, _ in items]
    for start in range(0, len(paths), 16):  # 16 x 960 px fits a 6 GB GPU
        batch = paths[start:start + 16]
        for img, res in zip(batch, teacher.predict([str(p) for p in batch], classes=list(COCO_TO_OURS), conf=0.25,
                                                   verbose=False, imgsz=960)):
            h, w = res.orig_shape
            t_boxes = res.boxes.xyxy.tolist()
            t_cls = [COCO_TO_OURS[int(c)] for c in res.boxes.cls.tolist()]
            label = img.parent.parent / "labels" / (img.stem + ".txt")
            out = []
            for line in label.read_text().splitlines() if label.exists() else []:
                _, cx, cy, bw, bh = map(float, line.split()[:5])
                g = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                best, best_iou, hit = 0, iou_min, False
                for tb, tc in zip(t_boxes, t_cls):
                    ix = max(0.0, min(g[2], tb[2]) - max(g[0], tb[0]))
                    iy = max(0.0, min(g[3], tb[3]) - max(g[1], tb[1]))
                    inter = ix * iy
                    union = (g[2] - g[0]) * (g[3] - g[1]) + (tb[2] - tb[0]) * (tb[3] - tb[1]) - inter
                    if union > 0 and inter / union >= best_iou:
                        best, best_iou, hit = tc, inter / union, True
                matched += hit
                total += 1
                counts[CLASSES[best]] += 1
                out.append(best)
            classes_by_image[img] = out
    stats = {"boxes": total, "matched_by_teacher": matched, "class_counts": dict(counts), "teacher": teacher_weights.name}
    print("  teacher:", stats)
    return classes_by_image, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "processed" / "vehicle_det_v1"))
    ap.add_argument("--detrac-step", type=int, default=3, help="keep every n-th frame (on top of the source's 1/4)")
    ap.add_argument("--detrac-test-step", type=int, default=6)
    ap.add_argument("--near-repeat", type=int, default=3, help="repeat Open Images train images to balance near/far")
    ap.add_argument("--teacher", default=str(ROOT / "weights" / "yolo11m.pt"))
    args = ap.parse_args()

    out = Path(args.out)
    sources = []
    detrac = RAW / "nguynttthanh_ua-detrac-yolo"
    teacher_by_image: dict[Path, list[int]] = {}
    if detrac.exists():
        items = collect("ua_detrac", detrac, step=args.detrac_step)
        test_items = [t for t in collect("ua_detrac_test", detrac, step=args.detrac_test_step) if t[0] == "test"]
        items = [t for t in items if t[0] != "test"] + test_items
        teacher_by_image, stats = teacher_classes(items, Path(args.teacher))
        out.mkdir(parents=True, exist_ok=True)
        (out / "teacher_stats.json").write_text(__import__("json").dumps(stats, indent=2))
        sources.append(("ua_detrac", {0: 0}, items))
    cars = RAW / "abdallahwagih_cars-detection"
    if cars.exists():
        sources.append(("open_images", class_mapping(find_yaml(cars)), collect("open_images", cars)))

    lists: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    per_source_test: dict[str, list[str]] = {}
    rows, counts = [], Counter()
    for source, mapping, items in sources:
        for split, img, label in items:
            stem = f"{source}__{img.stem}"
            img_out = out / "images" / split / f"{stem}{img.suffix.lower()}"
            lab_out = out / "labels" / split / f"{stem}.txt"
            img_out.parent.mkdir(parents=True, exist_ok=True)
            lab_out.parent.mkdir(parents=True, exist_ok=True)
            if not img_out.exists():
                img_out.symlink_to(img.resolve())
            lines = []
            teacher = teacher_by_image.get(img)
            if label.exists():
                for k, line in enumerate(label.read_text().splitlines()):
                    parts = line.split()
                    if len(parts) >= 5 and int(float(parts[0])) in mapping:
                        cls = teacher[k] if teacher is not None else mapping[int(float(parts[0]))]
                        lines.append(" ".join([str(cls)] + parts[1:5]))
                        counts[(source, split, CLASSES[cls])] += 1
            lab_out.write_text("\n".join(lines) + ("\n" if lines else ""))
            repeat = args.near_repeat if (source == "open_images" and split == "train") else 1
            lists[split] += [str(img_out)] * repeat
            if split == "test":
                per_source_test.setdefault(source, []).append(str(img_out))
            rows.append({"image": f"{split}/{img_out.name}", "source": source, "split": split,
                         "sequence": sequence_of(img.name) if source == "ua_detrac" else "", "boxes": len(lines)})

    for split, paths in lists.items():
        (out / f"{split}.txt").write_text("\n".join(paths) + "\n")
    # v2 = balanced variant: half the traffic frames, each photo 6x instead of 3x (same val/test)
    traffic = [p for p in lists["train"] if "/ua_detrac__" in p]
    photos = sorted({p for p in lists["train"] if "/open_images__" in p})
    (out / "train_v2.txt").write_text("\n".join(traffic[::2] + photos * 6) + "\n")
    for source, paths in per_source_test.items():
        (out / f"test_{source}.txt").write_text("\n".join(paths) + "\n")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(f"path: {out}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n{names}\n")
    (out / "data_v2.yaml").write_text(f"path: {out}\ntrain: train_v2.txt\nval: val.txt\ntest: test.txt\nnames:\n{names}\n")
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print({k: len(v) for k, v in lists.items()}, "(train counts include repeats)")
    for key in sorted(counts):
        print(" ", key, counts[key])


if __name__ == "__main__":
    main()
