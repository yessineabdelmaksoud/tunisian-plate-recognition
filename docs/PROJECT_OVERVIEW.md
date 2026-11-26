# Tunisian plate reader: the whole project in one document

Read this to understand what the system is, how each part works, what data and models we used, what
we measured, and what is still open. Every number here comes from a file in `experiments/` or from a
build log; the file is named next to it. Deeper details: `docs/vehicle_side.md`, `docs/plate_side.md`,
`docs/enhancement.md`, `docs/app.md`.

---

## 1. In one minute

**The task (from the professor's brief):** given a photo or a video, find every vehicle, find the
licence plate on each vehicle, read it, and check that the text follows the Tunisian plate format.
The brief names five steps: improve the image, detect vehicles, detect the plate, prepare the plate,
read the characters (OCR), then validate with Tunisian rules.

**What we built:** a cascade of **three separately trained models** plus image-processing steps,
wrapped in a **web app**:

1. **Model 1, vehicle detector:** YOLO11n. Finds cars, trucks, buses, motorcycles.
2. **Model 2, plate detector:** YOLO11n, trained on *vehicle crops*. Finds the plate inside one vehicle.
3. **Model 3, plate reader:** a CRNN (CNN + BiLSTM) trained with CTC loss. Reads the whole plate line.
4. **Tunisian validator:** turns `117T3989` into `117 TUN 3989` and checks the format.
5. **Optional enhancement steps** (OpenCV): clean up the photo, enhance each vehicle, straighten
   plates, enhance plates. Each is a switch, and each was measured with and without.
6. **Video:** vehicles are tracked across frames, and one plate reading per vehicle is chosen by vote.
7. **Web app:** upload a photo or video (or use the webcam), watch every stage, switch steps on/off,
   compare with every step off, and see all measured results.

**Headline results (held-out test data):**

| Model | Measure | Result |
|---|---|---|
| Model 1 (fine-tuned) | vehicles found on traffic cameras, AP@0.5 | 0.86 (COCO-pretrained: 0.78) |
| Model 1 (fine-tuned) | small, far vehicles on traffic cameras, AP@0.5 | 0.47 (COCO-pretrained: 0.17) |
| Model 2 | plates found on near / far vehicles, mAP@0.5 | 0.995 / 0.969 |
| Model 3 | plates read completely right | 88.3 % of 120 plates (character error rate 3.4 %) |

---

## 2. The architecture

### 2.1 The pipeline

```
 photo / video frame / webcam frame
        │
        ▼
 [optional] Clean up the photo ............ OpenCV: denoise, auto-gamma, CLAHE
        │
        ▼
 MODEL 1  vehicle detector (YOLO11n) ...... boxes + class (car/truck/bus/motorcycle)
        │      └── video: ByteTrack gives each vehicle an id across frames
        ▼
 one crop per vehicle  ──►  [optional] Enhance each vehicle ... denoise, CLAHE, sharpen
        │
        ▼
 MODEL 2  plate detector (YOLO11n) ........ plate box inside the vehicle crop
        │
        ▼
 plate crop ──► [optional] Straighten (deskew) ──► [optional] Enhance plate (denoise, CLAHE, sharpen)
        │
        ▼
 MODEL 3  plate reader (CRNN + CTC) ....... text like 117T3989 + confidence
        │
        ▼
 Tunisian validator ....................... "117 TUN 3989", valid / invalid format / nothing readable
        │
        ▼
 video only: vote per tracked vehicle ..... one confirmed plate per vehicle
        │
        ▼
 result: boxes, classes, crops, readings, confidences, timings  ──► web app
```

The same diagram as Mermaid (paste into any Mermaid viewer, or redraw in Canva):

```mermaid
flowchart TD
    A[Photo / video frame / webcam] --> B{Clean up the photo?}
    B -->|on| B1[OpenCV: denoise, auto-gamma, CLAHE]
    B -->|off| C
    B1 --> C[Model 1: YOLO11n vehicle detector]
    C --> T[Video: ByteTrack ids]
    C --> D[Crop each vehicle]
    D --> E{Enhance each vehicle?}
    E -->|on| E1[Denoise, CLAHE, sharpen]
    E -->|off| F
    E1 --> F[Model 2: YOLO11n plate detector]
    F --> G[Plate crop]
    G --> H{Straighten / enhance plate?}
    H --> I[Model 3: CRNN + CTC reader]
    I --> J[Tunisian validator]
    J --> K[Result + web app]
    T --> V[Vote per vehicle]
    J --> V
    V --> K
```

### 2.2 Why a cascade of three models

* **Each stage is measurable on its own** (the brief asks for this): we report vehicle AP, plate AP
  and reading accuracy separately.
* **Searching for the plate inside a vehicle** is easier and has fewer false alarms than searching the
  whole photo (a plate is tiny in a street scene, large in a vehicle crop).
* **Each model can be replaced** without touching the others, because they talk through a fixed
  interface (next section).

### 2.3 The interface between the stages (`src/alpr/contracts.py`)

Two data types connect the vehicle side and the plate side:

| Type | Made by | Contains |
|---|---|---|
| `VehicleROI` | Model 1 | vehicle id, box **in frame pixels**, class, confidence, the original crop, the enhanced crop (if that step is on), track id (video) |
| `PlateResult` | plate side | plate box **relative to the vehicle crop**, detection confidence, plate crop, the exact image given to the reader, raw text, final text, status, reading confidence, format name |
| `FrameResult` | the system | all vehicles and plates of one frame, timings; converts plate boxes back to frame pixels |

Conventions: images are NumPy arrays in OpenCV BGR order; boxes are integer `(x1, y1, x2, y2)`;
**original pixels are never overwritten**, enhanced images are kept next to them so with/without
comparisons are always possible.

---

## 3. Every stage, what it does and how

### 3.1 Image enhancement (brief step 1) — `src/alpr/vehicle/preprocessing.py`

| Switch in the app | Where | What it does |
|---|---|---|
| Clean up the photo | whole frame, before Model 1 | bilateral filter (removes noise, keeps edges), automatic gamma (brightens dark photos, darkens washed-out ones), CLAHE on the lightness channel (local contrast without changing colours) |
| Enhance each vehicle | vehicle crop, before Model 2 | bilateral filter, CLAHE, unsharp-mask sharpening |

Model 1 can *look* at the cleaned-up frame while the vehicle crops are still cut from the original.

### 3.2 Model 1: vehicle detection and classification (brief step 2) — `src/alpr/vehicle/detector.py`

* **Model:** YOLO11n (Ultralytics), a one-stage detector: one pass over the image gives boxes, classes
  and confidences. "n" = nano, the smallest version (fast enough for live video).
* **Classes:** car, truck, bus, motorcycle.
* **Output:** one `VehicleROI` per vehicle, box enlarged by 4 % so the plate is never cut off.
* **Video:** `track()` uses ByteTrack (keeps ids by matching boxes between frames).
* **Three versions available** (menu in the app): COCO-pretrained (no training, the baseline),
  fine-tuned v1 and fine-tuned v2 (section 5.1).

### 3.3 Model 2: plate detection (brief step 3) — `src/alpr/plate/detector.py`

* **Model:** YOLO11n fine-tuned with one class, `license_plate`, input 416 px.
* **Key idea:** trained on **vehicle crops**, the same kind of image it receives at runtime, not on
  whole photos.

### 3.4 Plate preprocessing (brief step 4) — `src/alpr/plate/rectification.py`, `enhancement.py`

| Step | How |
|---|---|
| Straighten (deskew) | Canny edges + Hough lines find the plate's main angle; rotate it back to level (only angles up to ±20°) |
| Resize | to a fixed height of 64 px; the reader then always uses 32 × 128 px grayscale |
| Enhance | bilateral denoise, CLAHE contrast, unsharp sharpening |
| Binarize | Otsu threshold: implemented, off (it erases thin strokes on small plates) |

### 3.5 Model 3: reading the plate (brief step 5) — `src/alpr/plate/ocr.py`

* **Model:** CRNN = a CNN (7 convolution layers) that turns the 32 × 128 plate image into 32 columns
  of features, a 2-layer bidirectional LSTM that reads those columns left to right and right to left,
  and a layer that gives, for each column, the probability of each character. 2.05 M parameters.
* **Alphabet:** digits `0–9`, `T` for the word تونس, `N` for the mark ن ت, plus a "blank".
* **CTC loss:** lets the model learn from (image, text) pairs without knowing where each character is
  in the image. Decoding: take the best character per column, merge repeats, drop blanks.
* **Why not cut the plate into characters?** Touching, dirty or tilted characters make segmentation
  fail; a CRNN reads the whole line and only needs the plate text as a label.
* **Confidence:** geometric mean of the probabilities of the kept characters.

### 3.6 Tunisian validation (brief step 5, end) — `src/alpr/plate/validator.py`

| Format | On the plate (left to right) | Model output | Final text |
|---|---|---|---|
| Ordinary | series (1–3 digits), the word تونس, serial (1–4 digits) | `117T3989` | `117 TUN 3989` |
| RS (temporary / special regime) | 5–6 digits, then ن ت | `103679N` | `103679 NT` |

Rules: Arabic-Indic digits become 0–9, clear look-alikes are fixed (`O`→`0`, `B`→`8`), **digits are
never added or removed** to force a valid plate. Anything else is returned as "format not
recognised", with the text kept for display. The RS rule was tightened to 5–6 digits after a blurred
crop was read as `5948N`.

### 3.7 Video: one trusted plate per vehicle — `src/alpr/vehicle/tracker.py`

Each frame gives a reading per tracked vehicle. Readings flicker (a blurred frame drops a digit), so
each vehicle collects votes:

* weight of a read = detection confidence × reading confidence, ×2 if the format is valid;
* reads with reading confidence below 0.5 do not vote;
* the vehicle's plate is the text with the most weight (always a text that was really read);
* the app lists a plate once it is **confirmed**: the text was read exactly 3 times or more and holds
  70 % of the vote or more over the frames where it was seen; reads one character off (`9007` for
  `9001`) count for it.

On a Chinese traffic video this gives no false Tunisian plates; on a Tunisian test clip it gives one
confirmed plate from 29 reads, 100 % in agreement (`docs/app.md`).

---

## 4. Data

### 4.1 What we used

| Used for | Dataset (folder in `data/raw/`) | What it is | Licence |
|---|---|---|---|
| Model 1 | UA-DETRAC, YOLO copy (`nguynttthanh_ua-detrac-yolo`) | traffic-camera videos (China), every 4th frame, every vehicle boxed, ignore regions blacked out, **one class "vehicle"** | research use |
| Model 1 | Open Images "Cars Detection" (`abdallahwagih_cars-detection`) | 1,254 photos, mostly near vehicles; Ambulance, Bus, Car, Motorcycle, Truck | Apache 2.0 |
| Model 2 | the professor's Kaggle set (`achrafkhazri_labeled-licence-plates-dataset`) | 709 Tunisian car photos, one plate box each | ODbL |
| Model 2 | `mohamedalitrabelsi_tunisiania-license-plate-detection` | 28 more labelled Tunisian photos | not stated |
| Model 3 | Zindi "AI Hack Tunisia 2" recognition set (`bechirbrahem_tunisian-licence-plates`) | 900 Tunisian plate crops with their text | competition data |
| Model 3 | synthetic plates (`src/alpr/plate/synth.py`) | generated Tunisian plates with real fonts, perspective, blur, noise, lighting | ours |

Rejected after inspection: a Kaggle "traffic detection" set (trucks labelled as cars, many vehicles
without boxes, noise baked into the images) and a 5,000-image Roboflow set (about 1,180 of its images
are copies of the professor's photos, so it would leak test images into training).

### 4.2 How each training set was built

**Model 1** (`scripts/vehicle/build_vehicle_det_dataset.py`)
* UA-DETRAC has only "vehicle". The boxes drawn by people are kept; the class of each box comes from a
  larger COCO model used as a **teacher** (YOLO11m): the teacher box overlapping it (IoU ≥ 0.5) gives
  car / truck / bus / motorcycle, else "car". It matched 66,967 of 78,244 boxes (86 %)
  (`data/processed/vehicle_det_v1/teacher_stats.json`).
* Open Images classes are mapped by name (ambulance → car).
* **Near/far mix:** UA-DETRAC brings small, far vehicles; Open Images brings near ones and almost all
  motorcycles; photos are repeated 3× in training to balance.
* **Split by video:** the 40 test videos are never seen in training (consecutive frames are almost
  identical, so splitting by frame would leak).
* Result: 8,530 training images, 1,211 validation, 2,480 test (2,354 traffic frames + 126 photos).

**Model 2** (`scripts/plate/build_plate_det_dataset.py`)
* A COCO YOLO finds the vehicles in each photo; each labelled plate is given to the vehicle box that
  contains it; that vehicle is cropped and the plate box moved into crop coordinates.
* Other vehicles in the photo are **not** used as "no plate" examples, because their plates are not
  labelled.
* **Far copies:** every crop is also saved shrunk to 64–224 px, to imitate far vehicles; in the test
  split they form a separate "far" test.
* **Duplicates:** 19 pairs of near-identical photos were found with a perceptual hash; each pair stays
  on one side of the split.
* Result: 1,474 images: train 1,018, validation 190, test 133 near + 133 far.

**Model 3** (`scripts/plate/train_ocr.py`)
* 900 crops but only **596 different plates** (one plate photographed up to 10 times). The split is
  made **by plate text**: 665 train, 115 validation, 120 test crops; no plate is in two splits.
* Synthetic plates are added during training only; validation and test use real plates only.

---

## 5. Training and results

All training ran on a laptop RTX 4050 (6 GB), PyTorch 2.15 with CUDA 13.2, seed 42.

| Model | Starts from | Settings | Training time |
|---|---|---|---|
| Model 1 v1 | COCO YOLO11n | 640 px, batch 32, 30 epochs | 1,824 s |
| Model 1 v2 | COCO YOLO11n | same, half the traffic frames, photos × 6 | 1,758 s |
| Model 2 | COCO YOLO11n | 416 px, batch 32, up to 100 epochs, stopped at 70 (no gain for 25) | 524 s |
| Model 3 | random weights | 32 × 128, AdamW + one-cycle LR (max 0.001), batch 128, 40 epochs | 129 s real only, 561 s real + synthetic, 622 s synthetic only |

Training curves: `runs/vehicle_det/vehicle_yolo11n_v{1,2}/results.png`,
`runs/plate_det/plate_yolo11n_v1/results.png`, `runs/figures/ocr_training_curves.png`.

### 5.1 Model 1 (`experiments/vehicle_det/comparison_v1.json`)

Vehicles found, AP@0.5 with the class ignored ("any vehicle"), same test images for all three:

| | Traffic cameras: small | Traffic cameras: all | Close-up photos: all |
|---|---|---|---|
| COCO-pretrained | 0.173 | 0.778 | **0.742** |
| Fine-tuned v1 | **0.468** | 0.860 | 0.662 |
| Fine-tuned v2 | 0.454 | **0.866** | 0.633 |

* Fine-tuning almost **triples** detection of small, far vehicles on traffic cameras (recall on small
  vehicles 16.7 % → 36.0 %).
* On close-up photos the COCO-pretrained model is better: the fine-tuned models saw only 878 different
  photos. v2 repeated them more and did not fix it.
* **Decision:** the app uses COCO-pretrained by default (Tunisian footage is mostly close-up or street
  level) and offers v1 / v2 in a menu for traffic-camera video.
* "Any vehicle" is the fair score on UA-DETRAC because its classes come from the teacher model.

Figure: `runs/figures/vehicle_detector_sizes.png`.

### 5.2 Model 2 (`experiments/plate_det/plate_yolo11n_v1.json`)

| Test set | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| near vehicles (133) | 1.000 | 0.991 | 0.995 | 0.775 |
| far, small vehicles (133) | 0.999 | 0.940 | 0.969 | 0.703 |

Far vehicles mostly cost recall: some far plates are only a few pixels high. The test crops come from
the same photo collection as training (different photos), so a new camera may score lower.

### 5.3 Model 3 (`experiments/ocr/crnn_*_v1.json`)

Plates read completely right, out of 120 real test plates (character error rate in brackets):

| Trained on | Result |
|---|---|
| real plates only | 85.8 % (3.6 %) |
| synthetic plates only | 55.0 % (24.4 %) |
| **real + synthetic** | **88.3 % (3.4 %)** |

* Synthetic plates alone do not transfer to real photos (domain gap); added to real ones they help a
  little.
* One plate = 0.83 points, so differences of 1–3 points are within noise.
* Typical errors: one digit confused with a similar one (8/0, 4/6, 2/7), an edge digit lost on cut or
  blurred plates.

### 5.4 With vs without enhancement (`experiments/ablation/enhancement_v1.json`, `docs/enhancement.md`)

Weights and test images fixed; each step measured where it should help; each test run on the images as
recorded and on a **dark and noisy** copy (30 % brightness + noise):

| Step | Measured with | As recorded: off → on | Dark and noisy: off → on |
|---|---|---|---|
| Clean up the photo | Model 1, vehicles found | 87.2 % → 87.0 % | **62.3 % → 68.4 %** |
| Enhance each vehicle | Model 2, far plates, mAP@0.5 | 97.0 % → 96.5 % | **63.8 % → 77.2 %** |
| Enhance plates | Model 3, plates read fully right | 88.3 % → 85.8 % | **75.0 % → 82.5 %** |
| Straighten plates | Model 3, plates read fully right | 88.3 % → 87.5 % | 75.0 % → 75.8 % |

**Conclusion:** on clean images enhancement changes little or costs a little (the models were trained on
ordinary images); in bad conditions it recovers a large part of the loss. So every step is a switch,
off by default. Figure: `runs/figures/enhancement_ablation.png`.

---

## 6. The web app (`src/alpr/ui/`, `docs/app.md`)

```
 browser (index.html + app.js + app.css)  ◄──►  FastAPI server (server.py)  ──►  ALPRSystem (system.py)
   Image / Video / Camera / Results tabs          POST /api/image                   Model 1, 2, 3 loaded once
   switches, sliders, detector menu               POST /api/video + MJPEG stream    one lock: one frame at a time
   5-step strip per vehicle                       WS   /api/camera                  on the GPU
   compare with every step off                    GET  /api/results
```

| Tab | You do | You see |
|---|---|---|
| Image | drop a photo or pick a sample | annotated photo, one plate per vehicle, and for the chosen vehicle the 5 steps: photo, vehicle, plate, what the reader sees, reading |
| Video | drop an MP4/AVI/MOV | annotated frames live, progress, frames per second, confirmed plates, download of the annotated video |
| Camera | start the webcam | live boxes and readings over the camera image |
| Results | – | every measured table and figure of this document |

Speed on the RTX 4050: a busy traffic video (about 29 vehicles per frame) at 11 frames per second, one
car at 33 frames per second, a 1000 × 747 photo in about 12 ms once the models are loaded.

Design: colours of the road (concrete grey, asphalt text, lane-marking yellow for vehicles, road-sign
blue for controls), the Barlow typeface (derived from highway signs), and each reading drawn as a real
Tunisian plate.

---

## 7. Where everything is (code map)

```
src/alpr/
  contracts.py            the interface: VehicleROI, PlateResult, FrameResult, box conventions
  pipeline.py             minimal orchestrator used by the contract tests
  system.py               the full system: 3 models + switches + tracking (used by the app and scripts)
  visualize.py            draws boxes and readings on frames
  vehicle/
    detector.py           Model 1 (YOLO), detect() for photos, track() for video
    preprocessing.py      Clean up the photo, Enhance each vehicle
    tracker.py            the vote: one plate per tracked vehicle
  plate/
    detector.py           Model 2 (YOLO)
    rectification.py      deskew + resize
    enhancement.py        plate denoise, CLAHE, sharpen, (binarize)
    ocr.py                Model 3: CRNN, CTC decoding, loading weights
    validator.py          Tunisian formats
    recognizer.py         plate side end to end: VehicleROI -> PlateResult list
    synth.py              synthetic Tunisian plates
    datasets.py           dataset readers, duplicate grouping, deterministic splits
  evaluation/
    detection_metrics.py  AP@0.5 per class and per object size
    text_metrics.py       CER, exact plate accuracy
  ui/
    server.py             FastAPI endpoints
    static/               index.html, app.css, app.js, bundled fonts
scripts/
  download_data.py                      all datasets, no Kaggle account needed
  vehicle/build_vehicle_det_dataset.py  Model 1 data (teacher classes, near/far mix, split by video)
  vehicle/train_vehicle_detector.py     train Model 1
  vehicle/evaluate_vehicle_detector.py  pretrained vs v1 vs v2, by size
  plate/build_plate_det_dataset.py      Model 2 data (vehicle crops, far copies, duplicate groups)
  plate/train_plate_detector.py         train + test Model 2
  plate/train_ocr.py                    train + test Model 3 (real / synth / mixed)
  plate/evaluate_plate_side.py          end-to-end check sheet and evaluation
  plate/make_figures.py                 Model 2/3 figures
  evaluate_enhancement_ablation.py      with vs without enhancement, clean and dark
experiments/   measured results (small JSON files, in Git)
runs/          training runs, figures, demo videos (not in Git)
data/          datasets (not in Git)
weights/       trained models (not in Git; see weights/README.md)
tests/         54 tests: contract, validator, plate side, vehicle side, web API
docs/          this file, app.md, vehicle_side.md, plate_side.md, enhancement.md, presentation_slides.md
  presentation/diagrams/  Mermaid sources of every slide diagram
scripts/presentation/make_assets.py   slide images from real models and data -> runs/presentation/
```

---

## 8. How to run it

```bash
cd ~/GIT/identification-de-matricule
source .venv/bin/activate
python -m alpr.ui                    # the app: http://127.0.0.1:8000  (add --device cpu without a GPU)
pytest -q                            # 54 tests
```

Rebuild everything from scratch (long; downloads about 4.3 GB, mostly UA-DETRAC):

```bash
python scripts/download_data.py
python scripts/plate/build_plate_det_dataset.py && python scripts/plate/train_plate_detector.py
python scripts/plate/train_ocr.py --mode mixed
python scripts/vehicle/build_vehicle_det_dataset.py && python scripts/vehicle/train_vehicle_detector.py
python scripts/vehicle/train_vehicle_detector.py --data data/processed/vehicle_det_v1/data_v2.yaml --name vehicle_yolo11n_v2
python scripts/vehicle/evaluate_vehicle_detector.py
python scripts/evaluate_enhancement_ablation.py
```

---

## 9. What is done, what is not

**Done:** all five steps of the brief; three trained models with training curves and held-out
metrics; near/far data mix with results by size; with/without enhancement measured at every stage,
on clean and dark images; video tracking with a vote; web app for photo, video and webcam; 54 tests;
documentation and a presentation plan.

**Not done yet / limitations**

* **End-to-end accuracy on full photos** needs the 133-row sheet `experiments/plate_side/plate_text_test.csv`
  to be checked by hand; until then each stage is measured separately.
* UA-DETRAC is Chinese traffic: it trains and tests vehicle detection, but its plates are not Tunisian.
  A real Tunisian traffic video would be the best demo and test.
* Model 1 classes on traffic video come from a teacher model, not from people; the test has a single
  motorcycle, so per-class scores there are weak.
* Deskew fixes rotation only, not full perspective (would need the plate's 4 corners).
* Only ordinary and RS plates are validated; government, diplomatic and military plates are reported as
  "format not recognised".
* Small test sets on the plate side (120 plates, 133 crops): read differences of a few points carefully.
* Git: the plate side is pushed (commits `d189733`, `6bd2db7`); Model 1, the system, the app and the
  new docs are not committed yet.

---

## 10. Questions the professor may ask

**Why three models and not one end-to-end model?** Each stage can be trained on the data that suits it
and measured on its own, and the plate is searched only inside vehicles, which removes false plates on
signs and walls.

**Why YOLO11n?** It is one of the most accurate small detectors, fast enough for live video on a laptop
GPU (about 6.5 ms per image here), and easy to fine-tune.

**Why train Model 2 on vehicle crops?** At runtime it only sees vehicle crops; training on whole photos
would teach it a different scale and context.

**Why a CRNN with CTC?** It reads the whole line, needs only the plate text as label, and copes with
touching or tilted characters; no character boxes are needed.

**How did you avoid leakage?** Model 1 split by video, Model 2 by groups of duplicate photos, Model 3
by plate text; synthetic data in training only.

**Why did enhancement not help on clean images?** The models learned from ordinary images; enhancement
moves the pixels away from that. On dark and noisy images it helped every stage (section 5.4).

**Why is the fine-tuned vehicle model not the default?** It is better on traffic cameras but worse on
close-up photos; the app uses each where it measured best, and the menu lets you switch live.

**How do you handle wrong reads in video?** A vote over frames, ignoring doubtful reads, and a plate is
shown only once it was read 3 times and holds 70 % of the vote over the frames where it was seen
(reads one character off count for it).

**What does mAP@0.5 mean?** See the glossary.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| IoU | overlap of two boxes: shared area / combined area. 1 = identical |
| Precision | of the boxes the model gives, the share that are right |
| Recall | of the real objects, the share the model finds |
| AP@0.5 | area under the precision–recall curve, counting a box right when IoU ≥ 0.5 |
| mAP@0.5 | AP averaged over the classes |
| mAP@0.5:0.95 | AP averaged over IoU thresholds 0.5 to 0.95: also rewards precise box edges |
| "Any vehicle" AP | AP when the class is ignored: did the model find the vehicle at all |
| Small / medium / large | box area under 32 × 32 px / up to 96 × 96 px / above (COCO rule) |
| CER | character error rate: edits needed to fix the text / number of true characters |
| Exact accuracy | share of plates read completely right |
| CLAHE | contrast-limited adaptive histogram equalization: local contrast boost without blowing up noise |
| Bilateral filter | smoothing that keeps edges sharp |
| Deskew | rotating a tilted plate back to level |
| CTC | Connectionist Temporal Classification: training a sequence reader without character positions |
| ByteTrack | tracker that links detections between frames to keep vehicle ids |
| Teacher model | a larger model whose predictions are used as labels for missing information |
| Held-out test | data never used for training or for choosing the model |
| Data leakage | test data (or copies of it) seen during training, which makes results look too good |
