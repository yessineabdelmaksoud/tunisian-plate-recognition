"""Clean images for the slide deck: pictures only, no baked-in captions (the deck writes the labels).

Writes to ``runs/presentation/deck/``. Uses the same real models and data as ``make_assets.py``.
Usage:  python scripts/presentation/make_deck_images.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from alpr.contracts import FrameResult
from alpr.plate.enhancement import enhance_plate
from alpr.plate.ocr import preprocess
from alpr.plate.rectification import deskew, estimate_skew
from alpr.system import ALPRSystem, Settings
from alpr.vehicle.preprocessing import enhance_frame
from alpr.visualize import draw_result

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "runs" / "presentation" / "deck"
LANE, OK = (13, 185, 232), (74, 122, 47)  # BGR
CLASS_BGR = {0: (13, 185, 232), 1: (52, 104, 235), 2: (140, 79, 30), 3: (122, 175, 27)}
sys.path.insert(0, str(ROOT / "scripts" / "plate"))


def save(name: str, img: np.ndarray, max_side: int = 1800) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        f = max_side / max(h, w)
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    ext = name.rsplit(".", 1)[1]
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90] if ext == "jpg" else [])
    print("  ", name, img.shape[1], "x", img.shape[0])


def degrade(img: np.ndarray, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 10, img.shape)
    return np.clip(img.astype(np.float32) * 0.3 + noise, 0, 255).astype(np.uint8)


def boxes(img: np.ndarray, label_path: Path, color_by_class: bool = True, width: int = 2) -> np.ndarray:
    img = img.copy()
    h, w = img.shape[:2]
    for line in label_path.read_text().splitlines():
        c, cx, cy, bw, bh = map(float, line.split()[:5])
        col = CLASS_BGR.get(int(c), LANE) if color_by_class else OK
        cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), col, width)
    return img


def main() -> None:
    system = ALPRSystem()
    reader = system.plates.reader
    from train_ocr import load_real_splits
    from ultralytics import YOLO

    test_plates = load_real_splits(seed=42)["test"]

    # 1. frame clean-up example (same frame choice rule as make_assets.py)
    test_list = (ROOT / "data/processed/vehicle_det_v1/test_ua_detrac.txt").read_text().split()
    model = YOLO(str(ROOT / "weights" / "vehicle_yolo11n_v1.pt"))
    count = lambda img: len(model.predict(img, conf=0.35, verbose=False)[0].boxes)  # noqa: E731
    best, path, seed = -1, test_list[0], 0
    for k, cand in enumerate(test_list[::40]):
        d0 = degrade(cv2.imread(cand), k)
        gain = count(enhance_frame(d0)) - count(d0)
        if gain > best:
            best, path, seed = gain, cand, k
    frame = cv2.imread(path)
    dark = degrade(frame, seed)
    for name, img in (("enh_recorded.jpg", frame), ("enh_dark.jpg", dark), ("enh_cleaned.jpg", enhance_frame(dark))):
        r = model.predict(img, conf=0.35, verbose=False)[0]
        vis = img.copy()
        for x1, y1, x2, y2 in r.boxes.xyxy.int().tolist():
            cv2.rectangle(vis, (x1, y1), (x2, y2), LANE, 2)
        save(name, vis)
        print("     vehicles found:", len(r.boxes))

    # 2. plate enhancement on a dark plate that enhancement fixes
    for k, (p, truth) in enumerate(test_plates):
        img = cv2.imread(str(p))
        d = degrade(img, k)
        e = enhance_plate(d)
        rd, re_ = reader.read(d)[0], reader.read(e)[0]
        if rd != truth and re_ == truth:
            break
    up = lambda x: cv2.resize(x, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)  # noqa: E731
    save("plate_dark.png", up(d)); save("plate_enhanced.png", up(e)); save("plate_recorded.png", up(img))
    print("     dark read:", rd, "| enhanced read:", re_, "| truth:", truth)

    # 3. CLAHE vs global equalisation (walkthrough photo, darkened)
    photo = cv2.imread(str(RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/test/101.jpg"))
    photo = cv2.resize(photo, None, fx=900 / photo.shape[1], fy=900 / photo.shape[1], interpolation=cv2.INTER_AREA)
    gray = (cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) * 0.45).astype(np.uint8)
    y0 = int(gray.shape[0] * 0.25)
    gray = gray[y0:y0 + 900]  # square-ish crop around the car
    save("clahe_dark.png", gray)
    save("clahe_global.png", cv2.equalizeHist(gray))
    save("clahe_local.png", cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray))

    # 4. deskew steps on a real test plate
    p, _ = test_plates[3]
    plate = cv2.copyMakeBorder(cv2.imread(str(p)), 20, 20, 20, 20, cv2.BORDER_REPLICATE)
    h, w = plate.shape[:2]
    tilted = cv2.warpAffine(plate, cv2.getRotationMatrix2D((w / 2, h / 2), 12, 1.0), (w, h), borderMode=cv2.BORDER_REPLICATE)
    angle = estimate_skew(tilted)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY), (3, 3), 0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(10, w // 6), minLineLength=w // 3, maxLineGap=max(2, w // 20))
    with_lines = tilted.copy()
    for x1, y1, x2, y2 in (lines.reshape(-1, 4) if lines is not None else []):
        if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) <= 20:
            cv2.line(with_lines, (int(x1), int(y1)), (int(x2), int(y2)), (30, 38, 179), 2)
    save("deskew_1_tilted.png", up(tilted)); save("deskew_2_edges.png", up(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)))
    save("deskew_3_lines.png", up(with_lines)); save("deskew_4_level.png", up(deskew(tilted, angle)))
    print("     deskew: photo tilt", round(estimate_skew(plate), 1), "estimated after +12:", round(angle, 1))

    # 5. CTC: the reader input with the 32 column lines (labels are written in the deck)
    for p, truth in test_plates:
        img = cv2.imread(str(p))
        if reader.read(img)[0] == truth and len(truth) == 8:
            break
    x = torch.from_numpy(preprocess(img)[None]).to(reader.device)
    with torch.inference_mode():
        best_path = reader.model(x)[:, 0, :].cpu().argmax(1).tolist()
    raw = "".join("-" if k == 0 else reader.codec.alphabet[k - 1] for k in best_path)
    gray = ((preprocess(img)[0] * 0.5 + 0.5) * 255).astype(np.uint8)
    big = cv2.cvtColor(cv2.resize(gray, (128 * 12, 32 * 12), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for t in range(1, 32):
        cv2.line(big, (t * 48, 0), (t * 48, big.shape[0]), (110, 110, 110), 1)
    save("ctc_input_columns.png", big)
    print("     ctc:", truth, "columns:", raw)

    # 6. data examples
    train = (ROOT / "data/processed/vehicle_det_v1/train.txt").read_text().split()
    detrac = [p for p in train if "/ua_detrac__" in p]
    photos = sorted({p for p in train if "/open_images__" in p})
    pick = max(detrac[::400], key=lambda p: Path(p.replace("/images/", "/labels/")).with_suffix(".txt").read_text().count("\n2 "))
    lab = lambda p: Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt")  # noqa: E731
    save("data_traffic.jpg", boxes(cv2.imread(pick), lab(pick), width=3))
    save("data_photo.jpg", boxes(cv2.imread(photos[25]), lab(photos[25]), width=4))
    d = ROOT / "data/processed/plate_det_v1/images/train"
    near = sorted(d.glob("*__near.jpg"))[40]
    far = Path(str(near).replace("__near.jpg", "__far.jpg"))
    save("crop_near.jpg", boxes(cv2.imread(str(near)), lab(near), color_by_class=False, width=4))
    far_img = boxes(cv2.imread(str(far)), lab(far), color_by_class=False, width=1)
    save("crop_far.png", cv2.resize(far_img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    prof = RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/train"
    save("dup_a.jpg", cv2.imread(str(prof / "143.jpg"))); save("dup_b.jpg", cv2.imread(str(prof / "617.jpg")))
    root = RAW / "yusufberksardoan_traffic-detection-project"
    imgs = sorted(root.glob("train/images/*.jpg"))
    if imgs:
        random.seed(3)
        bad = random.sample([str(i) for i in imgs], 12)[1]
        save("rejected.jpg", boxes(cv2.imread(bad), lab(bad), color_by_class=False, width=3))

    # same plate photographed many times, and synthetic plates (each its own file)
    real = RAW / "bechirbrahem_tunisian-licence-plates"
    rows = []
    for sub in ("en_train_filtered", "en_val"):
        for ln in (real / sub / "labels.csv").read_text().splitlines()[1:]:
            if "," in ln:
                rows.append((real / sub / ln.split(",")[0], ln.split(",")[1].strip()))
    from collections import Counter

    top, n = Counter(t for _, t in rows).most_common(1)[0]
    same = [p for p, t in rows if t == top][:4]
    for i, p in enumerate(same):
        save(f"same_plate_{i + 1}.png", cv2.resize(cv2.imread(str(p)), (480, 120), interpolation=cv2.INTER_CUBIC))
    print("     same plate:", top, n, "photos")
    from alpr.plate.synth import TunisianPlateSynth

    s = TunisianPlateSynth(seed=11)
    for i in range(4):
        label = s.random_label()
        clean = s.render_clean(label)
        save(f"synth_{i + 1}.png", cv2.resize(s.degrade(clean), (480, 120), interpolation=cv2.INTER_CUBIC))
        print("     synth", i + 1, label)

    # 7. tracking: two frames of the same test video, same ids
    cap = cv2.VideoCapture(str(ROOT / "runs/demo/traffic_MVI_40864.mp4"))
    tracker = system.new_tracker(Settings(vehicle_model="v2"))
    for i in range(31):
        ok, fr = cap.read()
        result, _ = system.run(fr, Settings(vehicle_model="v2"), tracker=tracker, frame_index=i)
        if i in (0, 30):
            save(f"track_{i:02d}.jpg", draw_result(fr, FrameResult(vehicles=result.vehicles, plates=[])))
    cap.release()


if __name__ == "__main__":
    main()
