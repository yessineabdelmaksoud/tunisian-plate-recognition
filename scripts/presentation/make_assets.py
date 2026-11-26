"""Images for the slides, made from our real models and data (nothing illustrative is invented).

Writes PNG/JPG files to ``runs/presentation/images/`` (not committed) and copies the result charts to
``runs/presentation/charts/``. Each image is listed with its slide in ``docs/presentation_slides.md``.

Usage:  python scripts/presentation/make_assets.py
"""

from __future__ import annotations

import collections
import glob
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from alpr.contracts import BBox, FrameResult, VehicleClass, VehicleROI
from alpr.plate.enhancement import enhance_plate
from alpr.plate.ocr import CRNNPlateReader, preprocess
from alpr.plate.rectification import MAX_SKEW_DEG, deskew, estimate_skew
from alpr.plate.validator import validate
from alpr.system import ALPRSystem, Settings
from alpr.vehicle.preprocessing import enhance_frame
from alpr.visualize import draw_result

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "runs" / "presentation" / "images"
CHARTS = ROOT / "runs" / "presentation" / "charts"

# palette (RGB) — same as the app
PAPER, INK, INK2 = (243, 244, 240), (38, 43, 47), (94, 101, 106)
LANE, SIGN, OK, BAD = (232, 185, 13), (30, 79, 140), (47, 122, 74), (179, 38, 30)
CLASS_COLORS = {0: LANE, 1: (235, 104, 52), 2: SIGN, 3: (27, 175, 122)}  # car, truck, bus, motorcycle


def font(size: int, bold: bool = False, arabic: bool = False) -> ImageFont.FreeTypeFont:
    names = (["NotoKufiArabic-Bold.ttf"] if arabic else
             ["DejaVuSansCondensed-Bold.ttf" if bold else "DejaVuSansCondensed.ttf", "DejaVuSans.ttf"])
    for name in names:
        hits = glob.glob(f"/usr/share/fonts/**/{name}", recursive=True)
        if hits:
            return ImageFont.truetype(hits[0], size)
    return ImageFont.load_default()


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fit(img: Image.Image, w: int, h: int) -> Image.Image:
    img = img.copy()
    img.thumbnail((w, h), Image.LANCZOS if min(img.size) > 40 else Image.NEAREST)
    return img


def panels(items: list[tuple[Image.Image, str]], cell=(520, 360), title: str | None = None, cols: int | None = None,
           caption_size: int = 22) -> Image.Image:
    """Grid of images with a caption under each, on the paper background."""
    cols = cols or len(items)
    rows = (len(items) + cols - 1) // cols
    pad, cap_h = 24, caption_size + 22
    top = 0 if title is None else caption_size + 34
    W = cols * cell[0] + (cols + 1) * pad
    H = top + rows * (cell[1] + cap_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(canvas)
    if title:
        d.text((pad, pad), title, fill=INK, font=font(caption_size + 6, bold=True))
    for i, (img, cap) in enumerate(items):
        r, c = divmod(i, cols)
        x = pad + c * (cell[0] + pad)
        y = top + pad + r * (cell[1] + cap_h + pad)
        im = fit(img, *cell)
        canvas.paste(im, (x + (cell[0] - im.width) // 2, y + (cell[1] - im.height) // 2))
        d.text((x, y + cell[1] + 8), cap, fill=INK2, font=font(caption_size))
    return canvas


def plate_badge(text: str, height: int = 120) -> Image.Image:
    """Draw a reading the way the app does: black plate, white characters, silver rim."""
    bits = text.split(" ")
    parts = [(bits[0], False), ("تونس", True), (bits[2], False)] if len(bits) == 3 and bits[1] == "TUN" else \
            [(bits[0], False), ("ن ت", True)] if len(bits) == 2 and bits[1] == "NT" else [(text, False)]
    f_num, f_ar = font(int(height * 0.62), bold=True), font(int(height * 0.36), arabic=True)
    widths = [(f_ar if ar else f_num).getbbox(t, **({"direction": "rtl"} if ar else {}))[2] for t, ar in parts]
    gap, pad = int(height * 0.18), int(height * 0.3)
    W = sum(widths) + gap * (len(parts) - 1) + 2 * pad
    img = Image.new("RGB", (W, height), (10, 10, 10))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([3, 3, W - 4, height - 4], radius=10, outline=(185, 188, 192), width=4)
    x = pad
    for (t, ar), w in zip(parts, widths):
        f = f_ar if ar else f_num
        kw = {"direction": "rtl"} if ar else {}
        box = f.getbbox(t, **kw)
        d.text((x - box[0], (height - (box[3] - box[1])) // 2 - box[1]), t, fill=(244, 244, 242), font=f, **kw)
        x += w + gap
    return img


def save(img: Image.Image, name: str, max_side: int = 2000) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    img.save(OUT / name, quality=92)
    print("  ", name, img.size)


def degrade(img: np.ndarray, seed: int) -> np.ndarray:
    """Same dark-and-noisy condition as scripts/evaluate_enhancement_ablation.py."""
    noise = np.random.default_rng(seed).normal(0, 10, img.shape)
    return np.clip(img.astype(np.float32) * 0.3 + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------------


def walkthrough(system: ALPRSystem) -> None:
    """One held-out photo through every stage (professor's set, photo 101, test split of plate_det_v1)."""
    path = next(p for p in (RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/test/101.jpg",
                            RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/train/101.jpg") if p.exists())
    frame = cv2.imread(str(path))
    result, _ = system.run(frame, Settings())
    plate = max(result.plates, key=lambda p: p.detection_confidence)
    vehicle = result.vehicle(plate.vehicle_id)

    vis = frame.copy()
    lw = max(4, frame.shape[1] // 300)
    for v in result.vehicles:
        b = v.bbox
        cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), LANE[::-1], lw)
        cv2.putText(vis, f"{v.vehicle_class.value} {v.confidence:.2f}", (b.x1 + 8, b.y1 + 22 * lw // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, lw / 3, LANE[::-1], lw // 2 + 1)
    crop = vehicle.crop.copy()
    pb = plate.bbox
    clw = max(3, crop.shape[1] // 200)
    cv2.rectangle(crop, (pb.x1, pb.y1), (pb.x2, pb.y2), OK[::-1], clw)
    ocr_in = (preprocess(plate.ocr_input)[0] * 0.5 + 0.5) * 255
    ocr_big = cv2.resize(ocr_in.astype(np.uint8), (128 * 5, 32 * 5), interpolation=cv2.INTER_NEAREST)

    save(to_pil(frame), "walk_1_photo.jpg")
    save(to_pil(vis), "walk_2_vehicles.jpg")
    save(to_pil(vehicle.crop), "walk_3_vehicle_crop.jpg")
    save(to_pil(crop), "walk_4_plate_in_crop.jpg")
    save(to_pil(cv2.resize(plate.plate_crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)), "walk_5_plate_crop.png")
    save(Image.fromarray(ocr_big), "walk_6_reader_input_32x128.png")
    save(plate_badge(plate.text), "walk_7_reading.png")
    strip = panels([
        (to_pil(vis), "1. photo: vehicles found"),
        (to_pil(crop), f"2. vehicle crop: plate found ({plate.detection_confidence:.2f})"),
        (to_pil(plate.plate_crop), "3. plate crop"),
        (Image.fromarray(ocr_big), "4. reader input, 32 x 128 gray"),
        (plate_badge(plate.text), f"5. {plate.raw_text} -> {plate.text}"),
    ], cell=(420, 300), caption_size=20)
    save(strip, "walk_strip.png")

    # crop -> frame coordinates, with the real numbers of this example
    vb, fb = vehicle.bbox, result.plate_bbox_in_frame(plate)
    left = crop.copy()
    cv2.putText(left, f"plate in crop: ({pb.x1}, {pb.y1}, {pb.x2}, {pb.y2})", (10, crop.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, clw / 3, OK[::-1], max(2, clw // 2))
    right = frame.copy()
    cv2.rectangle(right, (vb.x1, vb.y1), (vb.x2, vb.y2), LANE[::-1], lw)
    cv2.rectangle(right, (fb.x1, fb.y1), (fb.x2, fb.y2), OK[::-1], lw)
    img = panels([(to_pil(left), "vehicle crop: the plate detector's own coordinates"),
                  (to_pil(right), f"photo: vehicle starts at ({vb.x1}, {vb.y1}) -> plate at ({fb.x1}, {fb.y1}, {fb.x2}, {fb.y2})")],
                 cell=(640, 460), caption_size=20)
    save(img, "coordinates_crop_to_frame.png")
    print("   walkthrough reading:", plate.raw_text, plate.text, f"det {plate.detection_confidence:.3f}",
          f"ocr {plate.ocr_confidence:.3f}", "vehicle bbox", vb, "plate in crop", pb, "in frame", fb)


def enhancement_demo(system: ALPRSystem, reader: CRNNPlateReader) -> None:
    """Dark-and-noisy copy, cleaned up: vehicles found by Model 1 v1 on one UA-DETRAC test frame."""
    from ultralytics import YOLO

    test_list = (ROOT / "data/processed/vehicle_det_v1/test_ua_detrac.txt").read_text().split()
    model = YOLO(str(ROOT / "weights" / "vehicle_yolo11n_v1.pt"))
    count = lambda img: len(model.predict(img, conf=0.35, verbose=False)[0].boxes)  # noqa: E731
    # one illustrative frame where the clean-up changes the count (the average effect is in the ablation)
    best, path = -1, test_list[0]
    for k, cand in enumerate(test_list[::40]):
        f0 = cv2.imread(cand)
        d0 = degrade(f0, k)
        gain = count(enhance_frame(d0)) - count(d0)
        if gain > best:
            best, path, seed = gain, cand, k
    frame = cv2.imread(path)
    dark = degrade(frame, seed)
    clean = enhance_frame(dark)
    shots = []
    for img, label in ((frame, "as recorded"), (dark, "dark and noisy"), (clean, "dark and noisy, cleaned up")):
        r = model.predict(img, conf=0.35, verbose=False)[0]
        vis = img.copy()
        for x1, y1, x2, y2 in r.boxes.xyxy.int().tolist():
            cv2.rectangle(vis, (x1, y1), (x2, y2), LANE[::-1], 2)
        shots.append((to_pil(vis), f"{label}: {len(r.boxes)} vehicles found"))
    save(panels(shots, cell=(560, 320), caption_size=20,
                title="One test frame (Model 1 v1). Over 600 frames: AP 62.3 % dark -> 68.4 % cleaned up"),
         "enhance_frame_example.png")

    # plate enhancement on a dark test plate, with the real reader's output
    sys.path.insert(0, str(ROOT / "scripts" / "plate"))
    from train_ocr import load_real_splits

    test = load_real_splits(seed=42)["test"]
    for k, (p, truth) in enumerate(test):
        img = cv2.imread(str(p))
        d = degrade(img, k)
        e = enhance_plate(d)
        rd, re_ = reader.read(d)[0], reader.read(e)[0]
        if rd != truth and re_ == truth:  # an example where enhancement fixes the read
            break
    up = lambda x: to_pil(cv2.resize(x, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))  # noqa: E731
    save(panels([(up(img), f"as recorded (truth {truth})"), (up(d), f"dark and noisy: read {rd}"),
                 (up(e), f"enhanced: read {re_}")], cell=(420, 150), caption_size=20), "enhance_plate_example.png")


def clahe_demo() -> None:
    """Global histogram equalization vs CLAHE on the walkthrough vehicle, darkened."""
    path = next(p for p in (RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/test/101.jpg",
                            RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/train/101.jpg") if p.exists())
    img = cv2.imread(str(path))
    img = cv2.resize(img, None, fx=900 / img.shape[1], fy=900 / img.shape[1], interpolation=cv2.INTER_AREA)
    gray = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) * 0.45).astype(np.uint8)
    glob_eq = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    g = lambda x: Image.fromarray(x)  # noqa: E731
    save(panels([(g(gray), "dark original"), (g(glob_eq), "global equalization: one curve for all"),
                 (g(clahe), "CLAHE: per-tile, contrast limited")], cell=(420, 560), caption_size=20), "clahe_vs_global.png")


def deskew_demo() -> None:
    sys.path.insert(0, str(ROOT / "scripts" / "plate"))
    from train_ocr import load_real_splits

    p, truth = load_real_splits(seed=42)["test"][3]
    plate = cv2.imread(str(p))
    plate = cv2.copyMakeBorder(plate, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
    h, w = plate.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 12, 1.0)
    tilted = cv2.warpAffine(plate, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    angle = estimate_skew(tilted)
    gray = cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=max(10, w // 6), minLineLength=w // 3, maxLineGap=max(2, w // 20))
    with_lines = tilted.copy()
    for x1, y1, x2, y2 in (lines.reshape(-1, 4) if lines is not None else []):
        if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) <= MAX_SKEW_DEG:
            cv2.line(with_lines, (x1, y1), (x2, y2), (0, 0, 255), 2)
    up = lambda x: to_pil(cv2.resize(x, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))  # noqa: E731
    original = estimate_skew(plate)
    save(panels([(up(tilted), f"photo tilted {original:+.1f} deg, then +12 deg"),
                 (to_pil(cv2.resize(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), None, fx=3, fy=3)), "Canny edges"),
                 (up(with_lines), f"Hough lines: tilt {angle:.1f} deg"),
                 (up(deskew(tilted, angle)), "rotated back: level")], cell=(380, 200), caption_size=20, cols=4,
                title=f"Deskew: expected {original - 12:.1f} deg, estimated {angle:.1f} deg"),
         "deskew_steps.png")


def ctc_demo(reader: CRNNPlateReader) -> None:
    """What the CRNN outputs for each of its 32 columns on a real test plate, and how CTC decodes it."""
    sys.path.insert(0, str(ROOT / "scripts" / "plate"))
    from train_ocr import load_real_splits

    for p, truth in load_real_splits(seed=42)["test"]:
        img = cv2.imread(str(p))
        if reader.read(img)[0] == truth and len(truth) == 8:
            break
    x = torch.from_numpy(preprocess(img)[None]).to(reader.device)
    with torch.inference_mode():
        lp = reader.model(x)[:, 0, :].cpu()  # (32, 13)
    best = lp.argmax(1).tolist()
    alphabet = reader.codec.alphabet
    raw = ["-" if k == 0 else alphabet[k - 1] for k in best]
    merged = [c for i, c in enumerate(raw) if i == 0 or c != raw[i - 1]]
    final = "".join(c for c in merged if c != "-")

    scale = 7
    gray = ((preprocess(img)[0] * 0.5 + 0.5) * 255).astype(np.uint8)
    big = Image.fromarray(cv2.resize(gray, (128 * scale, 32 * scale), interpolation=cv2.INTER_NEAREST)).convert("RGB")
    col_w = 128 * scale // 32
    W, H = big.width + 80, big.height + 330
    canvas = Image.new("RGB", (W, H), PAPER)
    canvas.paste(big, (40, 40))
    d = ImageDraw.Draw(canvas)
    f, fb = font(20), font(26, bold=True)
    for t in range(33):
        d.line([(40 + t * col_w, 40), (40 + t * col_w, 40 + big.height)], fill=(120, 120, 120), width=1)
    for t, c in enumerate(raw):
        d.text((40 + t * col_w + col_w // 2 - 6, 50 + big.height), c, fill=INK if c != "-" else INK2, font=fb)
    y = 110 + big.height
    d.text((40, y), "1. best symbol per column (32 columns, '-' = blank):  " + "".join(raw), fill=INK, font=f)
    d.text((40, y + 50), "2. merge repeated symbols:  " + "".join(merged), fill=INK, font=f)
    d.text((40, y + 100), f"3. remove blanks:  {final}   ->  validator: {validate(final).text}", fill=INK, font=fb)
    d.text((40, y + 160), f"real test plate, label {truth}; output of ocr_crnn_mixed_v1.pt", fill=INK2, font=f)
    save(canvas, "ctc_decoding_real.png")


def synth_and_ocr_data() -> None:
    from alpr.plate.synth import TunisianPlateSynth

    s = TunisianPlateSynth(seed=11)
    items = []
    for _ in range(4):
        label = s.random_label()
        clean = s.render_clean(label)
        items += [(to_pil(clean), f"rendered: {label}"), (to_pil(s.degrade(clean)), "after perspective, blur, noise, light")]
    save(panels(items, cell=(400, 110), caption_size=18, cols=4), "synthetic_plates.png")

    real = RAW / "bechirbrahem_tunisian-licence-plates"
    rows = []
    for sub in ("en_train_filtered", "en_val"):
        lines = (real / sub / "labels.csv").read_text().splitlines()[1:]
        rows += [(real / sub / ln.split(",")[0], ln.split(",")[1].strip()) for ln in lines if "," in ln]
    random.seed(4)
    sample = random.sample(rows, 12)
    save(panels([(to_pil(cv2.imread(str(p))), t) for p, t in sample], cell=(260, 80), caption_size=18, cols=4),
         "real_plates_with_labels.png")
    counts = collections.Counter(t for _, t in rows)
    top, n = counts.most_common(1)[0]
    same = [(to_pil(cv2.imread(str(p))), f"photo {i + 1}") for i, (p, t) in enumerate(r for r in rows if r[1] == top)][:6]
    save(panels(same, cell=(240, 80), caption_size=18, cols=6, title=f"One plate, {n} photos: {top}  ->  split by plate text"),
         "same_plate_many_photos.png")


def dataset_examples() -> None:
    prof = RAW / "achrafkhazri_labeled-licence-plates-dataset/dataset/train"
    a, b = cv2.imread(str(prof / "143.jpg")), cv2.imread(str(prof / "617.jpg"))
    save(panels([(to_pil(a), f"train/143.jpg  {a.shape[1]} x {a.shape[0]}"), (to_pil(b), f"train/617.jpg  {b.shape[1]} x {b.shape[0]}")],
                cell=(520, 400), caption_size=20, title="Same shot twice: kept on the same side of the split"), "duplicate_photos.png")

    # Model 1 data: a UA-DETRAC frame with teacher classes, and an Open Images photo
    def boxes(img_path: str) -> Image.Image:
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        lab = Path(img_path.replace("/images/", "/labels/")).with_suffix(".txt")
        for line in lab.read_text().splitlines():
            c, cx, cy, bw, bh = map(float, line.split()[:5])
            col = CLASS_COLORS[int(c)][::-1]
            cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), col, 2)
        return to_pil(img)

    train = (ROOT / "data/processed/vehicle_det_v1/train.txt").read_text().split()
    detrac = [p for p in train if "/ua_detrac__" in p]
    photos = sorted({p for p in train if "/open_images__" in p})
    pick = max(detrac[::400], key=lambda p: Path(p.replace("/images/", "/labels/")).with_suffix(".txt").read_text().count("\n2 "))
    save(panels([(boxes(pick), "traffic camera (UA-DETRAC): small, far; black = ignored region"),
                 (boxes(photos[25]), "photo (Open Images): near")], cell=(620, 380), caption_size=20,
                title="Model 1 data. Box colour = class: yellow car, orange truck, blue bus, green motorcycle"),
         "model1_data_near_far.png")

    # Model 2 data: a near crop and its far copy
    d = ROOT / "data/processed/plate_det_v1/images/train"
    near = sorted(d.glob("*__near.jpg"))[40]
    far = Path(str(near).replace("__near.jpg", "__far.jpg"))

    def plate_boxes(p: Path) -> Image.Image:
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        for line in Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt").read_text().splitlines():
            _, cx, cy, bw, bh = map(float, line.split())
            cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), OK[::-1], max(1, w // 200))
        return to_pil(img)

    n_img, f_img = cv2.imread(str(near)), cv2.imread(str(far))
    save(panels([(plate_boxes(near), f"near crop {n_img.shape[1]} x {n_img.shape[0]} px"),
                 (plate_boxes(far).resize((f_img.shape[1] * 3, f_img.shape[0] * 3), Image.NEAREST), f"far copy {f_img.shape[1]} x {f_img.shape[0]} px (shown x3)")],
                cell=(560, 400), caption_size=20, title="Model 2 trains on vehicle crops, near and far"), "model2_data_near_far.png")

    # rejected dataset: labels missing on visible vehicles (same sampling as our inspection)
    root = RAW / "yusufberksardoan_traffic-detection-project"
    imgs = sorted(glob.glob(f"{root}/train/images/*.jpg"))
    if imgs:
        random.seed(3)
        pick = random.sample(imgs, 12)[1]
        img = cv2.imread(pick)
        h, w = img.shape[:2]
        for line in Path(pick.replace("/images/", "/labels/")).with_suffix(".txt").read_text().splitlines():
            c, cx, cy, bw, bh = map(float, line.split()[:5])
            cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), LANE[::-1], 2)
        save(panels([(to_pil(img), "rejected set: the lorry and most parked cars have no box")], cell=(760, 560), caption_size=20),
             "rejected_dataset_example.png")


def tracking_frames(system: ALPRSystem) -> None:
    video = ROOT / "runs/demo/traffic_MVI_40864.mp4"
    cap = cv2.VideoCapture(str(video))
    tracker = system.new_tracker(Settings(vehicle_model="v2"))
    shots = []
    for i in range(46):
        ok, frame = cap.read()
        if not ok:
            break
        result, _ = system.run(frame, Settings(vehicle_model="v2"), tracker=tracker, frame_index=i)
        if i in (0, 15, 30, 45):
            shots.append((to_pil(draw_result(frame, FrameResult(vehicles=result.vehicles, plates=[]))), f"frame {i}"))
    cap.release()
    save(panels(shots, cell=(640, 360), caption_size=20, cols=2,
                title="ByteTrack keeps the same id on each vehicle across frames (UA-DETRAC test video)"), "tracking_ids.png")


def copy_charts() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    for rel in ("figures/vehicle_detector_sizes.png", "figures/plate_detector_near_far.png",
                "figures/ocr_training_curves.png", "figures/ocr_enhancement_ablation.png",
                "figures/enhancement_ablation.png", "figures/ocr_examples.png"):
        src = ROOT / "runs" / rel
        if src.exists():
            shutil.copy(src, CHARTS / Path(rel).name)
    for run, name in (("vehicle_det/vehicle_yolo11n_v1", "model1_v1"), ("vehicle_det/vehicle_yolo11n_v2", "model1_v2"),
                      ("plate_det/plate_yolo11n_v1", "model2")):
        for f in ("results.png", "BoxPR_curve.png", "confusion_matrix_normalized.png"):
            src = ROOT / "runs" / run / f
            if src.exists():
                shutil.copy(src, CHARTS / f"{name}_{f}")
    print("   charts:", sorted(p.name for p in CHARTS.glob("*.png")))


def main() -> None:
    system = ALPRSystem()
    reader = system.plates.reader
    for step in (lambda: walkthrough(system), lambda: enhancement_demo(system, reader), clahe_demo, deskew_demo,
                 lambda: ctc_demo(reader), synth_and_ocr_data, dataset_examples, lambda: tracking_frames(system), copy_charts):
        step()
    print("images in", OUT)


if __name__ == "__main__":
    main()
