# Vehicle side: Model 1 (vehicle detection and classification), enhancement, tracking

## 1. What it does

`YoloVehicleDetector` (`src/alpr/vehicle/detector.py`) finds cars, trucks, buses and motorcycles in a
frame and returns one contract `VehicleROI` per vehicle: the box in frame pixels (with a 4 % margin),
the class, the confidence, the original crop, and, when "Enhance each vehicle" is on, an enhanced copy
of the crop for the plate detector. For video, `track()` keeps identities across frames with ByteTrack.

| Module | Role |
|---|---|
| `src/alpr/vehicle/detector.py` | YOLO wrapper; works with COCO weights (class ids mapped) or our 4-class weights |
| `src/alpr/vehicle/preprocessing.py` | `enhance_frame` (denoise, automatic gamma, CLAHE) and `enhance_vehicle` (denoise, CLAHE, sharpen) |
| `src/alpr/vehicle/tracker.py` | `PlateVoter`: one stable reading per tracked vehicle |
| `src/alpr/system.py` | runs the whole chain with the on/off settings |
| `src/alpr/evaluation/detection_metrics.py` | AP@0.5 per class and per object size (COCO size rules) |

## 2. Data: near and far vehicles

The brief asks for different vehicle types and for both large/near and small/far vehicles. Two
sources cover the two ends, merged by `scripts/vehicle/build_vehicle_det_dataset.py` into
`data/processed/vehicle_det_v1` (YOLO format, images symlinked):

| Source | What it brings | Labels | Split |
|---|---|---|---|
| UA-DETRAC (YOLO copy, every 4th frame; we keep 1 in 3 for train/val, 1 in 6 for test) | traffic cameras, dense traffic, many small and far vehicles, night and rain | one class "vehicle", every vehicle boxed, ignore regions blacked out | by video: 50 videos train, separate val videos, 40 test videos |
| Open Images "Cars Detection" | photos with mostly near vehicles; the only source of motorcycles and most trucks | Ambulance, Bus, Car, Motorcycle, Truck (by people) | train / valid / test as given; train repeated 3× to balance |

**Class harmonization.** Our classes are car, truck, bus, motorcycle (the order of `VehicleClass`).
Open Images labels are mapped by name (ambulance → car). The UA-DETRAC copy has a single class, so the
boxes drawn by people are kept and only their class comes from a larger COCO model used as a teacher
(YOLO11m): the teacher box with IoU ≥ 0.5 gives the class, otherwise "car". The teacher matched
66,967 of 78,244 boxes (86 %); resulting counts: car 70,596, bus 5,214, truck 2,430, motorcycle 4
(`data/processed/vehicle_det_v1/teacher_stats.json`).

Because those classes come from a model, the honest score on UA-DETRAC is the **"any vehicle"** AP
(class ignored, boxes from people); per-class scores are reliable on Open Images, whose classes come
from people.

**Rejected:** the Kaggle "traffic detection project" set. A visual check of labelled samples showed
trucks and vans labelled as car, many vehicles without any box, and salt-and-pepper noise baked into
the images; training on it would teach the model to ignore real vehicles.

**Result:** train 8,530 images (5,896 UA-DETRAC frames + 878 photos × 3), validation 1,211,
test 2,480 (2,354 frames from 40 unseen videos + 126 photos).

## 3. Training

`scripts/vehicle/train_vehicle_detector.py`: YOLO11n from COCO weights, 640 px, batch 32, up to 30
epochs with early stopping (10 epochs without improvement), seed 42, on the laptop RTX 4050.
Curves: `runs/vehicle_det/vehicle_yolo11n_v1/results.png`.

## 4. Evaluation

`scripts/vehicle/evaluate_vehicle_detector.py` runs the COCO-pretrained YOLO11n (no training, its
car/truck/bus/motorcycle classes mapped to ours) and our fine-tuned model on the **same** test images,
and reports per source: mAP@0.5 over the 4 classes, "any vehicle" AP@0.5, and AP / recall by size
(small < 32 × 32 px, medium, large > 96 × 96 px). Output: `experiments/vehicle_det/comparison_v1.json`,
`runs/figures/vehicle_detector_sizes.png`.

Results: section 6, filled in from those files once measured.

## 5. Video: tracking and one reading per vehicle

ByteTrack gives each vehicle an id across frames. Every plate read votes for its text with weight
detection confidence × reading confidence, doubled for valid Tunisian formats; the vehicle shows the
text with the most weight and the share of the vote that agrees (`PlateVoter`). The winning text is
always one that was actually read.

## 6. Results (measured 2026-11-19)

Same held-out images for every model; source `experiments/vehicle_det/comparison_v1.json`, figure
`runs/figures/vehicle_detector_sizes.png`, training curves `runs/vehicle_det/vehicle_yolo11n_v{1,2}/results.png`.
"Any vehicle" ignores the class (did the model find the vehicle?); size columns use it. v2 is the same
recipe with half the traffic frames and the photos repeated 6 times instead of 3.

**Traffic cameras: 2,354 frames from 40 UA-DETRAC test videos, 28,272 vehicles**

| Model | Any vehicle AP@0.5 | small | medium | large | small recall | 4-class mAP@0.5 |
|---|---|---|---|---|---|---|
| COCO-pretrained YOLO11n | 0.778 | 0.173 | 0.781 | 0.918 | 16.7 % | 0.493 |
| Fine-tuned v1, traffic cameras | 0.860 | 0.468 | 0.858 | 0.949 | 36.0 % | 0.458 |
| Fine-tuned v2, balanced | 0.866 | 0.454 | 0.867 | 0.952 | 36.5 % | 0.436 |

**Close-up photos: 126 Open Images test photos, 258 vehicles**

| Model | Any vehicle AP@0.5 | small | medium | large | small recall | 4-class mAP@0.5 |
|---|---|---|---|---|---|---|
| COCO-pretrained YOLO11n | 0.742 | 0.337 | 0.586 | 0.912 | 46.2 % | 0.677 |
| Fine-tuned v1, traffic cameras | 0.662 | 0.223 | 0.528 | 0.816 | 7.7 % | 0.619 |
| Fine-tuned v2, balanced | 0.633 | 0.202 | 0.455 | 0.823 | 15.4 % | 0.554 |

Speed on the RTX 4050 at 640 px: COCO-pretrained YOLO11n 6.7 ms, Fine-tuned v1, traffic cameras 6.5 ms, Fine-tuned v2, balanced 6.5 ms per image (median).

**Reading it**

* On traffic cameras, fine-tuning almost triples AP on small, far vehicles (0.173 → 0.468 for v1) and
  doubles their recall (16.7 % → 36.0 %); any-vehicle AP goes from 0.778 to 0.860–0.866.
* On close-up photos, the COCO-pretrained model is better at every size (any vehicle 0.742 vs
  0.662 / 0.633). The fine-tuned models saw only 878 different photos, and repeating them more (v2)
  did not bring the general appearance back. The photo test is small (26 small vehicles), so the small
  column there is noisy.
* The 4-class score is low for every model on traffic cameras because those classes come from the
  teacher and the test has a single motorcycle (AP 0 for everyone); on photos, where people labelled the
  classes, fine-tuning improves cars (0.553 → 0.670) and trucks (0.584 → 0.701) but loses on motorcycles.

**Decision.** The app uses the COCO-pretrained detector by default (most Tunisian footage is close-up or
street level) and offers v1 / v2 in a "Vehicle detector" menu for traffic-camera video.
