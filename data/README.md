# Datasets (not stored in Git)

Everything in this folder except this file is ignored by Git.
Each person downloads the datasets they need, locally or in Colab (Google Drive is the
easiest place to keep them between Colab sessions).

Suggested layout:

```
data/
  raw/<dataset-name>/        exactly as downloaded, never modified
  processed/<dataset-name>/  converted/cropped versions (e.g. YOLO format)
  splits/                    train/val/test file lists (small text files; may be committed later)
```

Candidate datasets from the assignment:

| Use | Dataset | Notes |
|---|---|---|
| Vehicles | UA-DETRAC, KITTI | Stanford Cars has no detection boxes: classification only |
| Plates (Tunisian) | Tunisian Licensed Plates Dataset (Kaggle, 709 images) | Plate boxes only, **no plate text**: OCR evaluation needs transcriptions |
| Plates (other) | OpenALPR benchmark, SSIG SegPlate, AOLP, CCPD | Non-Tunisian formats |
| OCR | SSIG, CCPD, synthetic plates (deep-anpr generator), EMNIST | Synthetic plates would need a Tunisian layout |

When a dataset is chosen, add a row here with: source URL, download date, licence,
how it was split, and any label conversion applied.

## Chosen datasets

| Folder in `data/raw/` | Source | Downloaded | Licence | Split | Conversion | Used by |
|---|---|---|---|---|---|---|
| `achrafkhazri_labeled-licence-plates-dataset` | https://www.kaggle.com/datasets/achrafkhazri/labeled-licence-plates-dataset (v1, 709 photos) | 2026-11-17 | ODbL, contents © authors | 70/15/15 by near-duplicate group, seed 42 | VOC → vehicle crops → YOLO (`scripts/plate/build_plate_det_dataset.py`) | Model 2 |
| `mohamedalitrabelsi_tunisiania-license-plate-detection` | https://www.kaggle.com/datasets/mohamedalitrabelsi/tunisiania-license-plate-detection (v1, 28 labelled photos) | 2026-11-17 | not stated | same as above | CVAT → vehicle crops → YOLO | Model 2 |
| `bechirbrahem_tunisian-licence-plates` | https://www.kaggle.com/datasets/bechirbrahem/tunisian-licence-plates (v1): mirror of the Zindi *AI Hack Tunisia 2* recognition set, 900 plate crops + text | 2026-11-17 | not stated (competition data) | 70/15/15 **by plate text** (596 distinct plates), seed 42 | none; labels `117T3989` | Model 3 |
| `nguynttthanh_ua-detrac-yolo` | https://www.kaggle.com/datasets/nguynttthanh/ua-detrac-yolo (v1): UA-DETRAC in YOLO format, every 4th frame, one class "vehicle", ignore regions blacked out | 2026-11-18 | UA-DETRAC: research use (see the official site); Kaggle copy "Other" | train/val/test as given, **by video sequence** (50/–/40 videos); further subsampled 1/3 (train, val) and 1/6 (test) | boxes kept; class car/truck/bus/motorcycle from a COCO YOLO11m teacher (IoU ≥ 0.5, 86 % matched, else car) | Model 1 |
| `abdallahwagih_cars-detection` | https://www.kaggle.com/datasets/abdallahwagih/cars-detection (v1): Open Images photos, 1,254 images | 2026-11-18 | Apache 2.0 | train/valid/test as given | Ambulance→car, Bus, Car, Motorcycle, Truck; train images repeated 3× | Model 1 |
| `yusufberksardoan_traffic-detection-project` | https://www.kaggle.com/datasets/yusufberksardoan/traffic-detection-project (v1) | 2026-11-18 | CC BY-NC-SA 4.0 | **not used** | trucks labelled as car, many vehicles unlabelled, noise baked into images | – |

Download them all with `python scripts/download_data.py` (no Kaggle account needed).
Details and the reasons behind each choice: [docs/plate_side.md](../docs/plate_side.md).
