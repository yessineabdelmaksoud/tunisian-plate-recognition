> **Replaced by [presentation_slides.md](presentation_slides.md)** (40 slides, generated images and rendered diagrams). Kept for reference.

# Presentation plan: Tunisian license plate recognition

Course *Vision par ordinateur et application*, Faculté des Sciences de Sfax, I3, 2026–2027.
This file is the plan for the slide deck (built in Canva) and the live demo.

How to read it:

- `[[...]]` marks a placeholder. Fill it from the file named inside it. Never replace it with a guess.
- Every number below names the file it comes from. Measured results come only from `experiments/**/*.json`.
- Target: 15 slides plus a closing card, about 13 minutes, then a live demo of about 4 minutes.

---

## 1. What we built (plain language)

The system takes a photo, a video or the webcam picture and returns, for each vehicle, its plate
text in Tunisian format, for example `117 TUN 3989` or `103679 NT` (formats: `docs/plate_side.md` § 2).

It works as a chain of three trained models, each measured on its own:

1. **Model 1, vehicle detector** (YOLO11n): finds cars, trucks, buses and motorcycles in the frame.
   In a video, ByteTrack keeps the same id for the same vehicle across frames.
2. **Model 2, plate detector** (YOLO11n): looks for the plate only inside each vehicle crop.
3. **Model 3, plate reader** (CRNN + CTC): reads the whole plate line at once. Its alphabet is
   `0-9`, `T` for تونس and `N` for ن ت.

Around the models:

- **Four enhancement steps you can switch on and off**: clean up the photo, enhance each vehicle,
  straighten plates, enhance plates. All are off by default (`src/alpr/system.py`, `Settings`).
- **Tunisian format check**: accepts the ordinary format and the RS format, fixes only clear look-alikes
  (`O`→`0`, `B`→`8`), never adds or drops digits.
- **Video vote**: every read of a tracked vehicle votes for its text; the vehicle shows one stable reading.
- **One fixed interface** between the vehicle side and the plate side (`src/alpr/contracts.py`):
  `VehicleROI` goes in, `PlateResult` comes out.
- **Web app** (FastAPI server + one hand-written page): Image, Video, Camera and Results tabs, the four
  switches, "Compare with every step off", and a 5-step strip per vehicle
  (photo → vehicle → plate → what the reader sees → reading).
- **Tests** for the interface, the validator, the plate side and the app API (`tests/`).

### Status of the numbers

| Result | Status | File |
|---|---|---|
| Model 2: precision, recall, mAP, near and far vehicles | measured | `experiments/plate_det/plate_yolo11n_v1.json` |
| Model 3: exact plate accuracy and CER, 3 training modes × 4 preprocessing variants | measured | `experiments/ocr/crnn_real_v1.json`, `crnn_synth_v1.json`, `crnn_mixed_v1.json` |
| Model 1: COCO-pretrained vs fine-tuned, by vehicle size | being measured | `experiments/vehicle_det/comparison_v1.json` |
| Enhancement, stage by stage | being measured (plate steps already in the OCR files) | `experiments/ablation/enhancement_v1.json` |
| Plate side end to end on 133 vehicle crops | needs the hand-checked sheet | `experiments/plate_side/plate_text_test.csv` → `experiments/plate_side/plate_side_v1.json` |
| Full photo end to end (Model 1 → 2 → 3) | not measured | – |

---

## 2. The deck at a glance

| # | Title | Layout | Time |
|---|---|---|---|
| 1 | Reading Tunisian plates from photos and video | A | 0:15 |
| 2 | Team and roles | B | 0:20 |
| 3 | The problem and the five steps | B | 1:00 |
| 4 | Our pipeline | B | 1:15 |
| 5 | One interface between the two halves | C | 0:40 |
| 6 | Model 1 data: near and far vehicles | C | 1:00 |
| 7 | Model 1: training and results | C | 1:00 |
| 8 | Model 2 data: plates on vehicle crops | C | 0:50 |
| 9 | Model 2: training and results | C | 0:50 |
| 10 | Model 3: a CRNN reads the whole plate | C | 1:10 |
| 11 | Model 3 results: real and synthetic plates | D | 1:00 |
| 12 | With and without enhancement | C | 1:10 |
| 13 | From single reads to one trusted plate | C | 0:50 |
| 14 | The web app (then live demo) | B | 0:30 + 4:00 demo |
| 15 | Limitations and next steps | C | 1:00 |
| – | Closing card: Questions | A | – |
| B1–B5 | Backup slides, shown only if asked | B | – |

Slides total about 12:50, demo about 4:00. Layouts A–D are drawn in section 5.

---

## 3. Slide by slide

### Slide 1: Reading Tunisian plates from photos and video

- **Message:** We built a system that finds each vehicle, finds its plate and reads it.
- **On slide:**
  - Title: "Reading Tunisian license plates from photos and video"
  - Small line: "Vision par ordinateur et application · FSS · I3 · 2026–2027"
  - `[[team member names]]` · `[[presentation date]]`
- **Visual:** the plate motif, large, centred: series `117`, the word تونس, serial `3989` (see section 5).
- **Speaker notes:**
  - Say the goal in one sentence: photo or video in, plate text out, checked against Tunisian formats.
  - Say there will be a live demo near the end.

### Slide 2: Team and roles

- **Message:** Who did what. *(Placeholder: fill this slide yourselves.)*
- **On slide:**

  | Name | Role |
  |---|---|
  | `[[name]]` | `[[role]]` |
  | `[[name]]` | `[[role]]` |

- **Visual:** none, or two small photos.
- **Speaker notes:**
  - `[[your own notes]]`

### Slide 3: The problem and the five steps

- **Message:** The brief asks for five steps, from image enhancement to reading, and we kept them as separate stages.
- **On slide:**

  | Brief step | Our part |
  |---|---|
  | 1 Image enhancement | Clean up photo · Enhance vehicle |
  | 2 Vehicle detection + type | Model 1 (YOLO11n) |
  | 3 Plate detection per vehicle | Model 2 (YOLO11n) |
  | 4 Plate preprocessing | Straighten · Enhance plate |
  | 5 OCR + Tunisian rules | Model 3 (CRNN) · format check |

- **Visual:** Diagram D2 (five steps row) next to the table, or the table alone. One real Tunisian plate photo as a thumbnail.
- **Speaker notes:**
  - The brief: detect, cut out and read plate numbers from images or video, then check the text with Tunisian syntax rules (`Projet.pdf`).
  - Each model is its own module with its own test set, so we can say which step fails.
  - Step 4 and part of step 1 are switches: we can measure each one with and without.

### Slide 4: Our pipeline

- **Message:** Three trained models in a chain, with four enhancement steps that can be switched on and off.
- **On slide:** only the diagram labels. One footer line: "Original pixels are never overwritten."
- **Visual:** Diagram D1 (overall pipeline).
- **Speaker notes:**
  - Model 1 finds vehicles and their type. Model 2 searches only inside each vehicle: smaller search area, fewer false plates (the reason given in the brief).
  - Model 3 reads the whole line; the format check never invents characters.
  - For video, ByteTrack follows each vehicle and its reads are voted (slide 13).
  - Enhanced images are made next to the originals, so on/off comparisons stay fair.

### Slide 5: One interface between the two halves

- **Message:** The vehicle side and the plate side exchange two fixed objects, so each half can be built and tested alone.
- **On slide:**
  - `VehicleROI` → plate side → `PlateResult`
  - Three rules: "boxes crop as `image[y1:y2, x1:x2]`" · "plate box is relative to the vehicle crop" · "originals are never overwritten"
- **Visual:** Diagram D3 (contract).
- **Speaker notes:**
  - Defined in `src/alpr/contracts.py`, checked by `tests/test_contracts.py`.
  - Because of this interface, Model 2 is trained on vehicle crops that look like what Model 1 hands over (slide 8).
  - `PlateResult.ocr_input` keeps the exact image the reader saw; the app shows it in the 5-step strip.

### Slide 6: Model 1 data: near and far vehicles

- **Message:** Model 1 learns from far vehicles in traffic video and near vehicles in photos, with one set of four classes.
- **On slide:**

  | Source | Brings | Images |
  |---|---|---|
  | UA-DETRAC traffic video | far, small vehicles; night, rain | 5,896 train frames, split by video |
  | Open Images photos | near vehicles; motorcycles, trucks | 878 train photos, repeated ×3 |

  - Footer: "Total: train 8,530 · val 1,211 · test 2,480 (`docs/vehicle_side.md`)"
  - Rejected line: "Kaggle traffic set: trucks labelled car, missing boxes, noise in images · Stanford Cars: no boxes"
- **Visual:** Diagram D4 (Model 1 data recipe). Optional: `runs/vehicle_det/vehicle_yolo11n_v1/train_batch0.jpg` as a small inset showing both kinds of images.
- **Speaker notes:**
  - Real cameras see both near and far vehicles, so we mixed both kinds. Far vehicles come from UA-DETRAC, near ones from Open Images; Open Images is repeated 3× to balance.
  - UA-DETRAC has only one class, "vehicle". A larger COCO model (YOLO11m) gave the class of each human-drawn box: it matched 66,967 of 78,244 boxes (`data/processed/vehicle_det_v1/teacher_stats.json`); unmatched boxes stay "car".
  - Video frames next to each other are almost identical, so the split is by video: 50 / 10 / 40 videos (`data/processed/vehicle_det_v1/manifest.csv`).
  - UA-DETRAC is Chinese traffic: it teaches vehicles only. Its plates are not Tunisian.

### Slide 7: Model 1: training and results

- **Message:** Fine-tuning almost triples how many small, far vehicles we find on traffic cameras, but the COCO-pretrained model stays better on close-up photos.
- **On slide:**
  - Settings line: "YOLO11n from COCO weights, 640 px, 30 epochs; v2 = same data, more photos" (`runs/vehicle_det/vehicle_yolo11n_v1/args.yaml`)

  | Vehicles found (AP@0.5, any vehicle) | Traffic cameras: small | Traffic cameras: all | Close-up photos: all |
  |---|---|---|---|
  | COCO-pretrained | 0.173 | 0.778 | **0.742** |
  | Fine-tuned v1 | **0.468** | 0.860 | 0.662 |
  | Fine-tuned v2 | 0.454 | **0.866** | 0.633 |

  Source: `experiments/vehicle_det/comparison_v1.json`, `sources.<ua_detrac|open_images>.models.<name>.any_vehicle` (`mAP50` and `per_size.small.mAP50`).
- **Visual:** right: `runs/figures/vehicle_detector_sizes.png` (two panels: traffic cameras and close-up photos, by size); left, small: `runs/vehicle_det/vehicle_yolo11n_v1/results.png` (training curves).
- **Speaker notes:**
  - Same test images for all three models: 2,354 frames from 40 unseen UA-DETRAC videos (28,272 vehicles) and 126 Open Images photos (258 vehicles).
  - "Any vehicle" ignores the class: on UA-DETRAC the classes come from the teacher model, so this is the fair score there.
  - On traffic cameras, recall on small vehicles goes from 16.7 % to 36.0 % (v1) and 36.5 % (v2).
  - v2 tried to fix the photo gap by repeating the photos more; it did not, because 878 photos repeated are still 878 photos. Decision: the app uses the COCO-pretrained model by default and offers v1/v2 for traffic-camera video. All three take 6.5–6.7 ms per image on the RTX 4050.

### Slide 8: Model 2 data: plates on vehicle crops

- **Message:** Model 2 is trained on vehicle crops, the same kind of image Model 1 hands over, plus a shrunken far copy of each.
- **On slide:**
  - "737 Tunisian photos → 737 crops → near + far = 1,474 images"
  - "Split by near-duplicate group: train 1,018 · val 190 · test 133 near + 133 far" (`docs/plate_side.md` § 4)
  - Rejected line: "Crops of other cars are not used as 'no plate' examples: their plates were never labelled"
- **Visual:** Diagram D5 (Model 2 data recipe). Inset: `runs/plate_det/plate_yolo11n_v1/val_batch0_labels.jpg` (vehicle crops with plate boxes).
- **Speaker notes:**
  - Sources: the 709-photo dataset from the brief plus 28 labelled photos from a second Kaggle set (`data/README.md`). Each photo labels one plate only.
  - A COCO YOLO11s cuts the vehicle around each labelled plate; very close shots with no vehicle box get a context crop.
  - The photos are mostly near (plate is 11–31 % of photo width, `docs/plate_side.md` § 3), so every crop also gets a far copy with a long side of 64–224 px.
  - The photos contain 19 near-duplicate pairs (the same shot at two sizes); each pair stays on one side of the split, otherwise the test would contain training images.

### Slide 9: Model 2: training and results

- **Message:** The plate detector finds almost every plate on near vehicles and loses some recall on far ones.
- **On slide:**

  | Test crops | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
  |---|---|---|---|---|
  | near | 1.000 | 0.991 | 0.995 | 0.775 |
  | far (64–224 px) | 0.999 | 0.940 | 0.969 | 0.703 |

  Source line: `experiments/plate_det/plate_yolo11n_v1.json`
  - Settings line: "YOLO11n from COCO weights · 416 px · flips off · up to 100 epochs, stop after 25 without gain" (`runs/plate_det/plate_yolo11n_v1/args.yaml`)
- **Visual:** left: `runs/plate_det/plate_yolo11n_v1/results.png` (training curves). Right: the table, or `runs/figures/plate_detector_near_far.png`.
- **Speaker notes:**
  - Horizontal flips are off because mirrored plates do not exist.
  - Far vehicles mostly cost recall (0.991 → 0.940): some far plates are only a few pixels high.
  - Inference: 7.87 ms per near crop, 2.39 ms per far crop (`experiments/plate_det/plate_yolo11n_v1.json`, `speed_ms.inference`), on the laptop GPU (`docs/plate_side.md` § 7).
  - Honest caveat: test crops come from the same photo collection as training (different photos, duplicates grouped). A new camera may score lower.

### Slide 10: Model 3: a CRNN reads the whole plate

- **Message:** Model 3 reads the plate line in one pass and learns from real plates plus generated ones.
- **On slide:**
  - "CRNN + CTC · 2.05 M parameters · alphabet 0–9, T = تونس, N = ن ت" (`docs/plate_side.md` § 5)
  - Data strip: "900 real crops, 596 different plates → split by plate text → 665 / 115 / 120" + "8,000 new synthetic plates per epoch" (`experiments/ocr/crnn_mixed_v1.json`)
  - Rejected line: "Digit-only sets (we read whole lines) · crops without text · boxes around تونس only"
- **Visual:** Diagram D7 (CRNN) as the main visual; Diagram D6 (Model 3 data recipe) as a thin strip below it. Optional: 3 real crops and 3 synthetic plates side by side (checklist items S12, S13).
- **Speaker notes:**
  - Why CRNN: no cutting into single characters, it only needs (image, text) pairs, and it copes with touching or dirty characters.
  - Why split by plate text: 217 plates appear several times, up to 10 (`docs/plate_side.md` § 3). A random split would put the same plate in train and test.
  - Synthetic plates vary font, tilt, blur, noise and lighting; a few are blue (rental cars). Validation and test use real plates only.
  - Training: 40 epochs, batch 128, real crops seen 8 times per epoch with augmentation (`experiments/ocr/crnn_mixed_v1.json`, `args`).

### Slide 11: Model 3 results: real and synthetic plates

- **Message:** Synthetic plates alone do not transfer to real photos; added to real plates they help a little.
- **On slide (three big numbers, exact plate accuracy, CER below):**

  | Real + synthetic | Real only | Synthetic only |
  |---|---|---|
  | **88.3 %** | **85.8 %** | **55.0 %** |
  | CER 3.4 % | CER 3.6 % | CER 24.4 % |

  Source line: `experiments/ocr/crnn_mixed_v1.json`, `crnn_real_v1.json`, `crnn_synth_v1.json` (`test.plain`).
  - Caveat line: "120 test plates: 1 plate = 0.83 points"
- **Visual:** `runs/figures/ocr_training_curves.png` (right panel: exact accuracy per epoch for the three modes).
- **Speaker notes:**
  - Exact accuracy counts a plate as right only if every character is right. CER is the share of wrong characters.
  - 88.3 % vs 85.8 % is 3 plates out of 120: a small gain, close to noise.
  - The curves: real + synthetic starts learning earlier than real only; synthetic only stays far below on real plates (domain gap). Best epochs out of 40: 28 (real + synthetic), 30 (real), 35 (synthetic), from `best_epoch` in each file.
  - Typical errors of the best model (`errors` in `experiments/ocr/crnn_mixed_v1.json`): `84T1104` read as `86T1104` (4/6), `155T5259` read as `155T5255` (last digit cut), `144T2081` read as `144T208` (dropped edge digit).

### Slide 12: With and without enhancement

- **Message:** On clean images enhancement changes little; on dark, noisy images it recovers a large part of the loss.
- **On slide:**

  | Step | Measured with | As recorded: off → on | Dark and noisy: off → on |
  |---|---|---|---|
  | Clean up the photo | Model 1: vehicles found, AP@0.5 | 87.2 % → 87.0 % | 62.3 % → 68.4 % |
  | Enhance each vehicle | Model 2: far plates, mAP@0.5 | 97.0 % → 96.5 % | 63.8 % → 77.2 % |
  | Enhance plates | Model 3: plates read fully right | 88.3 % → 85.8 % | 75.0 % → 82.5 % |

  Source: `experiments/ablation/enhancement_v1.json` (keys `frame_cleanup_vs_model1`, `vehicle_enhancement_vs_model2.<condition>.far`, `plate_steps_vs_model3.<condition>.nothing / .enhance`).
- **Visual:** `runs/figures/enhancement_ablation.png` (three small panels, off vs on, both conditions). Optional: a dark test image next to its cleaned-up version, taken from the app with "Clean up the photo" on.
- **Speaker notes:**
  - Weights and test images stay fixed; only the step changes (`scripts/evaluate_enhancement_ablation.py`). "Dark and noisy" = the same test images at 30 % brightness with added noise, to imitate night or a poor camera.
  - Model 1 test: 600 frames from the UA-DETRAC test videos; Model 2: 133 held-out far vehicle crops; Model 3: the 120 held-out real plates.
  - Our models were trained on ordinary, well-lit images, so on those images enhancement only moves pixels away from what the models know. Straightening plates did not help in either condition (88.3 % → 87.5 %, 75.0 % → 75.8 %).
  - Result: every step is a switch, off by default; turn them on for dark or noisy pictures. The app shows the comparison live ("Compare with every step off").

### Slide 13: From single reads to one trusted plate

- **Message:** Format rules and a vote over video frames turn single reads into one stable plate per vehicle.
- **On slide:**
  - Plate motif 1: series `117`, the word تونس, serial `3989`; output text "117 TUN 3989"
  - Plate motif 2: digits `103679`, then ن ت; output text "103679 NT"
  - "Fix only clear look-alikes (O→0, B→8). Never add or drop digits."
  - "Vote weight = detection confidence × reading confidence, ×2 if the format is valid"
  - "Confirmed after 3 reads with 60 % agreement"
- **Visual:** Diagram D8 (video vote), with the two plate motifs above it.
- **Speaker notes:**
  - Each reading gets a status: valid, invalid format, or no text. Invalid readings are kept and shown, not hidden.
  - RS plates need 5–6 digits; this rule was tightened after a motion-blurred crop was read with too few digits (`docs/plate_side.md` § 7).
  - In a video a single frame can drop a digit. The vote picks the text with the most weight, and that text is always one that was actually read.
  - A vehicle that loses its track and comes back with a new id is merged in the list when its reading is the same.
  - Reads the reader itself doubts (confidence below 0.5) do not vote. A plate is listed only when confirmed (3+ reads, 60 %+ agreement); plates that never match a Tunisian format are summarised in one line. On the Chinese traffic video this gives no false Tunisian plates (`src/alpr/vehicle/tracker.py`, `docs/app.md`).

### Slide 14: The web app (then live demo)

- **Message:** One web page shows every stage live, for a photo, a video or the webcam.
- **On slide:**
  - Tabs: "Image · Video · Camera · Results"
  - 5-step strip labels: "Photo → Vehicle → Plate → What the reader sees → Reading"
- **Visual:** screenshot S2 (Image tab with the 5-step strip). Small: Diagram D9 (web app flow).
- **Speaker notes:**
  - FastAPI server and one hand-written page, in one Python process; the three models load once.
  - We chose a custom page over Streamlit because we needed live video frames, a webcam overlay and a side-by-side comparison (`docs/app.md`).
  - The Results tab reads the same `experiments/*.json` files as these slides.
  - A "Vehicle detector" menu switches Model 1 live between COCO-pretrained (default) and the fine-tuned v1 / v2 (better on traffic cameras), so slide 7's trade-off can be shown on screen.
  - "Now the live demo." Switch to the browser (section 6).

### Slide 15: Limitations and next steps

- **Message:** The parts work and are measured one by one; the full chain still needs its own measurement on Tunisian data.
- **On slide (two columns, 4 lines each):**

  | Limits | Next |
  |---|---|
  | End-to-end accuracy not measured yet | Check the 133-row sheet, run the end-to-end test |
  | Small OCR test set: 120 plates (1 plate = 0.83 points) | Test on another Tunisian set, after removing near-copies |
  | Plate test crops from the same photo collection | Train the reader on straightened crops |
  | UA-DETRAC plates are not Tunisian | Perspective correction from plate corners |

- **Visual:** none; two columns on paper panels. A small grey plate motif reading "· · ·" as decoration is enough.
- **Speaker notes:**
  - Enhancement did not improve the reader on this data; it may help on dark or noisy cameras, which our test sets barely contain.
  - UA-DETRAC classes come from a teacher model (66,967 of 78,244 boxes matched, `data/processed/vehicle_det_v1/teacher_stats.json`).
  - Few RS plates in the reading data (5, `docs/plate_side.md` § 3); government, diplomatic and military plates are out of scope.
  - Plate side end to end: `[[fill from experiments/plate_side/plate_side_v1.json: runs.near_enhance_off.exact and runs.far_enhance_off.exact, n_checked]]`. If still empty on the day, say so plainly.

### Closing card: Questions

- **On slide:** "Questions" and the repo URL `[[repo URL, if you want to show it]]`.
- **Visual:** the plate motif, small.

### Backup slides (after the closing card, only if asked)

| # | Title | Content |
|---|---|---|
| B1 | All datasets we looked at | Table: used / rejected / not used yet, with the reason (from `data/README.md` and `docs/plate_side.md` § 3). Include: Kaggle traffic set (wrong and missing labels), Stanford Cars (no boxes), OpenALPR / SSIG / AOLP / CCPD (not Tunisian formats), crops without text, boxes around تونس only, digit-only sets, PGTLP (no public download found), a 4,994-image Tunisian export (about 1,180 near-copies of the brief's photos, must be de-duplicated first; `docs/plate_side.md` § 10). KITTI: `[[reason, if asked; not written in the repo]]` |
| B2 | Model 2 curves in detail | `runs/plate_det/plate_yolo11n_v1/BoxPR_curve.png`, `runs/plate_det/plate_yolo11n_v1_test_far_small/BoxPR_curve.png` |
| B3 | Where the reader fails | `runs/figures/ocr_examples.png` (rows marked WRONG) |
| B4 | End-to-end check sheet | `runs/labeling/sheet_00.png`: how the 133 crops are checked by hand |
| B5 | Demo fallback | Screenshots S1–S8 and the annotated videos (section 6) |

---

## 4. Diagrams

General Canva style for all diagrams (details in section 5):

- Rounded rectangles, corner radius 16, no shadows. Arrows: straight lines, 3 px, asphalt `#262B2F`, arrowhead at the end.
- Models: filled asphalt `#262B2F`, white text. Data and images: paper `#F3F4F0` with a 2 px asphalt border.
- Switches (optional steps): paper fill, 2 px **dashed** blue `#1E4F8C` border, blue text.
- Vehicle things: one yellow `#E8B90D` accent (a left bar or the border). Plate outputs: the plate motif.
- Rejected items: grey text `#262B2F` at 50 % opacity, struck through or with a small "×".

### D1: Overall pipeline (slide 4)

```mermaid
flowchart LR
  IN["Photo, video or webcam"]
  subgraph VS["Vehicle side"]
    FE["Clean up photo"] --> M1["Model 1<br/>vehicle detector<br/>YOLO11n, 4 classes"] --> VC["Vehicle crop"] --> VE["Enhance vehicle"]
  end
  subgraph PS["Plate side"]
    M2["Model 2<br/>plate detector<br/>YOLO11n"] --> PC["Plate crop"] --> ST["Straighten plate"] --> PE["Enhance plate"] --> M3["Model 3<br/>reader<br/>CRNN + CTC"] --> FC["Tunisian format check"]
  end
  IN --> FE
  VE -->|VehicleROI| M2
  FC --> OUT["117 TUN 3989"]
  M1 -.->|video| TR["Track + vote per vehicle"]
  FC -.->|video| TR
  classDef model fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef sw fill:#F3F4F0,color:#1E4F8C,stroke:#1E4F8C,stroke-dasharray:6 4
  classDef data fill:#F3F4F0,color:#262B2F,stroke:#262B2F
  classDef plate fill:#0A0A0A,color:#F4F4F2,stroke:#B9BCC0,stroke-width:3px
  class M1,M2,M3 model
  class FE,VE,ST,PE sw
  class IN,VC,PC,FC,TR data
  class OUT plate
  style VS fill:#E3E5E0,stroke:#E8B90D,stroke-width:2px
  style PS fill:#E3E5E0,stroke:#B9BCC0,stroke-width:2px
```

**Canva:** two rows. Top row "Vehicle side" (thin yellow line above it): input → clean up → Model 1 → vehicle crop → enhance. Bottom row "Plate side": Model 2 → plate crop → straighten → enhance → Model 3 → check → plate motif. One curved arrow from the end of row 1 to the start of row 2, labelled `VehicleROI` in blue. Put the video branch (track + vote) as a small dotted box under Model 1. For slide 12, duplicate this diagram and add a blue metric tag under each dashed box.

### D2: The brief's five steps (slide 3)

```mermaid
flowchart LR
  S1["1 Image enhancement"] --> S2["2 Vehicle detection"] --> S3["3 Plate detection"] --> S4["4 Plate preprocessing"] --> S5["5 OCR + Tunisian rules"]
  S1 -.- R1["Clean up photo<br/>Enhance vehicle"]
  S2 -.- R2["Model 1 + ByteTrack"]
  S3 -.- R3["Model 2"]
  S4 -.- R4["Straighten<br/>Enhance plate"]
  S5 -.- R5["Model 3<br/>format check"]
  classDef step fill:#F3F4F0,color:#262B2F,stroke:#262B2F
  classDef ours fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  class S1,S2,S3,S4,S5 step
  class R1,R2,R3,R4,R5 ours
```

**Canva:** five equal paper boxes in a row with big step numbers (Barlow Condensed, 72) in road-sign blue. Under each, a dark box with our part. Thin dotted connector between each pair.

### D3: The vehicle → plate interface (slide 5)

```mermaid
flowchart LR
  F["Frame<br/>H × W × 3, BGR, uint8"] --> VD["Vehicle side<br/>detect(frame)"]
  VD --> ROI["VehicleROI<br/>vehicle_id · bbox in frame pixels<br/>class · confidence<br/>crop · enhanced_crop · track_id"]
  ROI --> PR["Plate side<br/>recognize(vehicle)"]
  PR --> RES["PlateResult<br/>bbox in vehicle-crop pixels<br/>detection_confidence · plate_crop<br/>ocr_input · raw_text · text · status"]
  RES --> FR["FrameResult<br/>vehicles + plates + timings"]
  classDef side fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef card fill:#F3F4F0,color:#262B2F,stroke:#1E4F8C,stroke-width:2px
  class VD,PR side
  class F,ROI,RES,FR card
```

**Canva:** two dark boxes (vehicle side, plate side) with two "cards" between them that look like index cards: paper fill, blue border, field names in a monospace-like style (Barlow Condensed works). Keep only 4–5 fields per card on the slide; the full list is in the speaker notes.

### D4: Model 1 data recipe (slide 6)

```mermaid
flowchart LR
  U["UA-DETRAC traffic video<br/>far, small vehicles<br/>one class: vehicle"] --> U2["Keep 1 frame in 3<br/>test: 1 in 6"]
  U2 --> T["Teacher YOLO11m gives each box a class<br/>IoU at least 0.5, else car"]
  O["Open Images photos<br/>near vehicles<br/>5 labels by people"] --> O2["Map names<br/>ambulance to car"]
  O2 --> R["Train photos repeated 3 times"]
  T --> M["4 classes<br/>car · truck · bus · motorcycle"]
  R --> M
  M --> S["UA-DETRAC split by video, never by frame<br/>Open Images split as given<br/>train 8,530 · val 1,211 · test 2,480"]
  X["Rejected: Kaggle traffic set<br/>trucks labelled car, missing boxes, noise in images"]
  classDef far fill:#F3F4F0,color:#262B2F,stroke:#1E4F8C,stroke-width:2px
  classDef near fill:#F3F4F0,color:#262B2F,stroke:#E8B90D,stroke-width:3px
  classDef step fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef rej fill:#E3E5E0,color:#7A7F83,stroke:#B9BCC0,stroke-dasharray:4 4
  class U,U2,T far
  class O,O2,R near
  class M,S step
  class X rej
```

Numbers: `docs/vehicle_side.md` § 2 and `runs/logs/build_vehicle_det_v1.log`.

**Canva:** two lanes that merge. Upper lane "far" with a small UA-DETRAC frame thumbnail (S9) and blue borders; lower lane "near" with an Open Images photo thumbnail and yellow borders. Both arrows meet at a dark "4 classes" box, then one "split by video" box. Rejected set as a grey box in the corner with a "×".

### D5: Model 2 data recipe (slide 8)

```mermaid
flowchart LR
  P["737 Tunisian photos<br/>709 from the brief + 28<br/>one plate box each"] --> V["COCO YOLO11s<br/>finds vehicles"]
  V --> C["Plate goes to the smallest vehicle box<br/>holding at least 90 % of it<br/>+ 0 to 8 % margin"]
  V -.->|no vehicle box| CX["Context crop<br/>around the plate"]
  C --> N["Near crop"]
  CX --> N
  N --> FAR["Far copy<br/>long side 64 to 224 px"]
  N --> G["Group near-duplicate photos<br/>difference hash"]
  FAR --> G
  G --> S["Split 70 / 15 / 15 by group, seed 42<br/>train 1,018 · val 190<br/>test 133 near + 133 far"]
  classDef data fill:#F3F4F0,color:#262B2F,stroke:#262B2F
  classDef step fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef far fill:#F3F4F0,color:#1E4F8C,stroke:#1E4F8C,stroke-width:2px
  class P,N,CX data
  class V,C,G,S step
  class FAR far
```

Numbers: `docs/plate_side.md` § 4.

**Canva:** left a photo thumbnail, middle the same car cropped (yellow box around the vehicle), right two copies of the crop: one large ("near") and one tiny ("far") with the same plate box. Under them one dark box "split by duplicate group".

### D6: Model 3 data recipe (slide 10, thin strip)

```mermaid
flowchart LR
  Z["Real plate crops<br/>900 crops, 596 plates"] --> SP["Split by plate text<br/>70 / 15 / 15, seed 42"]
  SP --> TR["Train 665<br/>augmented, seen 8 times per epoch"]
  SP --> VA["Validation 115<br/>real only"]
  SP --> TE["Test 120<br/>real only"]
  SY["Synthetic Tunisian plates<br/>8,000 new per epoch<br/>fonts, tilt, blur, noise"] --> MIX["Training batches"]
  TR --> MIX
  MIX --> CR["Model 3 CRNN"]
  VA -.->|pick best epoch| CR
  TE -.->|final score only| SC["Exact accuracy, CER"]
  classDef real fill:#F3F4F0,color:#262B2F,stroke:#262B2F
  classDef synth fill:#F3F4F0,color:#1E4F8C,stroke:#1E4F8C,stroke-dasharray:6 4
  classDef model fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  class Z,SP,TR,VA,TE,SC real
  class SY synth
  class MIX,CR model
```

Numbers: `docs/plate_side.md` § 3 and `experiments/ocr/crnn_mixed_v1.json`.

**Canva:** a single row of small boxes at the bottom of slide 10. Use three real crop thumbnails for "real" and three synthetic plates for "synthetic" instead of text where possible.

### D7: CRNN architecture (slide 10)

```mermaid
flowchart LR
  I["Plate crop<br/>grey, 32 × 128"] --> C1["Conv 32 + pool<br/>16 × 64"]
  C1 --> C2["Conv 64 + pool<br/>8 × 32"]
  C2 --> C3["2 × Conv 128 + pool<br/>4 × 32"]
  C3 --> C4["2 × Conv 256 + pool<br/>2 × 32"]
  C4 --> C5["Conv 256<br/>1 × 32"]
  C5 --> SQ["32 columns = 32 time steps<br/>256 numbers each"]
  SQ --> L["BiLSTM, 2 layers<br/>128 per direction"]
  L --> FC["Linear: 13 classes<br/>0-9, T, N, blank"]
  FC --> D["CTC decoding<br/>merge repeats, drop blanks"]
  D --> OUT["117T3989"]
  classDef img fill:#F3F4F0,color:#262B2F,stroke:#262B2F
  classDef cnn fill:#1E4F8C,color:#F4F4F2,stroke:#1E4F8C
  classDef rnn fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef plate fill:#0A0A0A,color:#F4F4F2,stroke:#B9BCC0,stroke-width:3px
  class I,SQ img
  class C1,C2,C3,C4,C5 cnn
  class L,FC,D rnn
  class OUT plate
```

Layers from `src/alpr/plate/ocr.py` (`CRNN`); 2.05 M parameters from `docs/plate_side.md` § 5.

**Canva:** draw the CNN as five blue blocks that get shorter and thicker (height shrinks 32 → 1, the width stays 32 after the second block), like a funnel. Then a strip of 32 thin vertical bars (the time steps) above the plate image to show "one column = one step". Then one dark BiLSTM box, then a row of output letters with blanks shown as "–": `1 1 – 1 7 – T – 3 9 8 8 – 9` → `117T3989`. That last row is the clearest way to explain CTC.

### D8: Video vote (slide 13)

Illustration only; the reads below are an example of how the vote works, not measured data.

```mermaid
flowchart LR
  T["ByteTrack<br/>same vehicle, same id<br/>over many frames"] --> R1["Read: 117T3989<br/>valid"]
  T --> R2["Read: 117T3989<br/>valid"]
  T --> R3["Read: 11T3989<br/>blurred frame"]
  R1 --> W["Each read adds weight<br/>detection conf × reading conf<br/>× 2 if format is valid"]
  R2 --> W
  R3 --> W
  W --> B["One vote box per vehicle"]
  B --> OUT["117 TUN 3989<br/>+ number of reads + agreement"]
  classDef read fill:#F3F4F0,color:#262B2F,stroke:#262B2F
  classDef bad fill:#F3F4F0,color:#7A7F83,stroke:#B9BCC0,stroke-dasharray:4 4
  classDef step fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef plate fill:#0A0A0A,color:#F4F4F2,stroke:#B9BCC0,stroke-width:3px
  class R1,R2 read
  class R3 bad
  class T,W,B step
  class OUT plate
```

**Canva:** a filmstrip of 4–5 small frames (take them from the pan_test video, S7) with a yellow box on the car and a small read under each. Arrows from each read into one ballot-box shape (a simple rectangle with a slot). Out of it, one plate motif. Show the weaker read in grey.

### D9: Web app flow (slide 14, small)

```mermaid
flowchart LR
  U["Browser page<br/>Image · Video · Camera · Results"] -->|photo + switches| S["FastAPI server<br/>one Python process"]
  U -->|video upload, then live stream| S
  U -->|webcam over WebSocket| S
  S --> SYS["ALPRSystem.run<br/>3 models loaded once<br/>one GPU lock"]
  SYS --> FR["FrameResult<br/>+ image of every step"]
  FR --> U
  S -.->|compare with every step off| SYS
  U -->|Results tab| J["experiments JSON<br/>+ runs/figures"]
  classDef page fill:#F3F4F0,color:#262B2F,stroke:#1E4F8C,stroke-width:2px
  classDef server fill:#262B2F,color:#F4F4F2,stroke:#262B2F
  classDef files fill:#E3E5E0,color:#262B2F,stroke:#B9BCC0
  class U page
  class S,SYS,FR server
  class J files
```

Routes: `POST /api/image`, `POST /api/video` + `GET /api/video/{id}/stream`, `WS /api/camera`, `GET /api/results` (`docs/app.md`).

**Canva:** a browser-window shape on the left (paper rectangle with three small dots on top), a dark server box in the middle, a dark models box on the right. Three labelled arrows from browser to server, one return arrow. Keep it small on slide 14: the screenshot is the main visual.

---

## 5. Canva design guide

Match the web app, so the slides and the demo look like one project.

### Palette

| Name | Hex | Use |
|---|---|---|
| Concrete | `#E3E5E0` | slide background |
| Paper | `#F3F4F0` | panels, cards, figure backgrounds |
| Asphalt | `#262B2F` | all text, arrows, model boxes |
| Lane-marking yellow | `#E8B90D` | highlights and vehicles; at most one yellow thing per slide |
| Road-sign blue | `#1E4F8C` | accents, switches, links, table headers |
| Plate black | `#0A0A0A` | the plate motif only |
| Plate white | `#F4F4F2` | characters on the plate, text on dark boxes |
| Silver rim | `#B9BCC0` | plate border, thin dividers |

### Type

| Use | Font | Canva size (1920 × 1080) |
|---|---|---|
| Slide title | Barlow SemiBold | 60–64 |
| Message line under the title | Barlow Regular, asphalt at 70 % | 30–32 |
| Body, table text | Barlow Regular | 26–30, never under 24 |
| Big numbers, plate digits | Barlow Condensed SemiBold | 96–140 |
| تونس and ن ت | Noto Kufi Arabic SemiBold | about 55 % of the digit size |
| Source lines, captions | Barlow Regular, asphalt at 60 % | 18 |

If a font is missing in Canva, upload it to the Brand Kit (the files are free on Google Fonts), or use a screenshot of the plate from the app.

### Rules

- One idea per slide. The message sentence is the slide's only full sentence.
- Lots of empty space: at most one figure or diagram plus a few words or one small table.
- No gradients, no clip-art, no stock photos, no 3D, no drop shadows. Flat colours only.
- Every number on a slide has a source line at the bottom in 18 pt (file name).
- Tables: blue header row with white text, paper rows, no vertical lines.
- Figures from `runs/` keep their own colours (blue/orange/green). Put each one on a paper panel with 24 px padding. If there is time, redraw the simple bar charts with Canva's chart element in palette colours (blue = main series, yellow = comparison series), using the numbers in the tables above.
- Transitions: none, or a plain fade. No animations except, optionally, revealing the 5 steps on slide 3 one by one.

### The plate motif (visual signature)

A black Tunisian plate shape, reused on every slide:

- Rounded rectangle, ratio about 4.5 : 1 (e.g. 540 × 120), fill `#0A0A0A`, corner radius 12, border 6 px `#B9BCC0`.
- Three separate text boxes, left to right: series digits, تونس, serial digits. Separate boxes stop Canva from reordering Arabic and digits.
- Digits in Barlow Condensed SemiBold, `#F4F4F2`; تونس in Noto Kufi Arabic.
- Group it and save it as a reusable element.
- Uses: large on the title slide and closing card; the reading output in diagrams D1, D7, D8; and a small badge (180 × 40) in the top-right corner of every slide holding the slide number: slide number on the left, the word تونس in the middle, total slides on the right.

### Layout grid

Canvas 1920 × 1080. Margins: 120 px left and right, 96 px top, 72 px bottom. 12 columns, 24 px gutter.

In the grids, `[Arabic word]` and `TN` stand for تونس (written in Latin here so the sketch keeps its order).

**Layout A: title / closing card**

```
+----------------------------------------------------------------+
|                                                                |
|  Vision par ordinateur et application · FSS · I3   (18, grey)  |
|                                                                |
|  Reading Tunisian license plates                    (64)       |
|  from photos and video                                         |
|                                                                |
|                    +--------------------------------+          |
|                    |   117   [Arabic word]    3989  |  plate   |
|                    +--------------------------------+          |
|                                                                |
|  [[names]]                                        [[date]]     |
+----------------------------------------------------------------+
```

**Layout B: message + one visual**

```
+----------------------------------------------------------------+
|  Slide title                                 [04 · TN · 15]    |
|  One message sentence.                                         |
|                                                                |
|  +----------------------------------------------------------+  |
|  |                                                          |  |
|  |        one diagram, figure or screenshot (12 cols)       |  |
|  |                                                          |  |
|  +----------------------------------------------------------+  |
|  source: experiments/...json                        (18)       |
+----------------------------------------------------------------+
```

**Layout C: split (visual + short text or small table)**

```
+----------------------------------------------------------------+
|  Slide title                                 [08 · TN · 15]    |
|  One message sentence.                                         |
|                                                                |
|  +--------------------------------+   +---------------------+  |
|  |                                |   |  3-5 short lines    |  |
|  |  diagram or figure (7 cols)    |   |  or a small table   |  |
|  |                                |   |  (5 cols)           |  |
|  +--------------------------------+   +---------------------+  |
|  Rejected: ... (grey, one line, optional)                      |
|  source: ...                                        (18)       |
+----------------------------------------------------------------+
```

**Layout D: big numbers**

```
+----------------------------------------------------------------+
|  Slide title                                 [11 · TN · 15]    |
|  One message sentence.                                         |
|                                                                |
|     88.3 %             85.8 %             55.0 %      (120)    |
|     real + synthetic   real only          synthetic   (28)     |
|     CER 3.4 %          CER 3.6 %          CER 24.4 %  (24)     |
|                                                                |
|  +----------------------------------------------------------+  |
|  |  small figure strip (curves)                             |  |
|  +----------------------------------------------------------+  |
|  120 test plates: 1 plate = 0.83 points · source: ...          |
+----------------------------------------------------------------+
```

The best result on a slide (e.g. 88.3 %) can carry the one yellow underline.

---

## 6. Live demo script (about 4 minutes)

### Before the talk

1. On the demo laptop: `source .venv/bin/activate` then `python -m alpr.ui`, open `http://127.0.0.1:8000`.
2. Check the header: it says which vehicle model is loaded. It must be the fine-tuned `vehicle_yolo11n_v1.pt`, not the COCO fallback (`docs/app.md`).
3. The sample buttons only appear if the datasets are on the laptop (`sample_files` in `src/alpr/ui/server.py`). If they are missing, keep the sample photos as files on the desktop for drag and drop.
4. Run each sample and both videos once (first runs are slow while models warm up).
5. Copy `runs/demo/traffic_MVI_40864.mp4` and `runs/demo/pan_test.mp4` to the desktop.
6. Browser full screen, zoom so the 5-step strip fits on one screen, notifications off, other apps closed.
7. Note the frames per second shown in the Video tab during the rehearsal: `[[fps on the demo laptop, from the Video tab during rehearsal]]`.

### Steps

| Time | Tab | Click | Say / point at |
|---|---|---|---|
| 0:00 | Image | Sample 1 (a held-out Tunisian photo) | "Yellow box: the vehicle and its type. Plate box: green if the format is valid, red if not. On the right: the reading drawn as a plate." |
| 0:30 | Image | The strip opens on the first vehicle with a plate; click another vehicle in the list to switch | Walk the 5-step strip: Photo → Vehicle → Plate → What the reader sees → Reading. Point at "Model output" (raw text) and the status. |
| 1:10 | Image | Switch on "Straighten plates" and "Enhance plates" (the photo runs again by itself) | "What the reader sees" changes; the reading may or may not change. |
| 1:40 | Image | Tick "Compare with every step off" (runs again by itself) | Side by side: your steps vs every step off; each reading says what the plain run read. "This is slide 12, live." |
| 2:10 | Image | Sample 3 (a UA-DETRAC frame) | Many vehicles found. Plates there are Chinese, so readings are invalid or missing: expected. |
| 2:30 | Video | Set "Vehicle detector" to "Fine-tuned v2, balanced", then drop `traffic_MVI_40864.mp4` | Live annotated frames, progress, frames per second, track ids. This video is from the UA-DETRAC test videos, never used in training (`data/processed/vehicle_det_v1/manifest.csv`). Plates are not Tunisian: the list says so in one line instead of inventing Tunisian plates; the point is detection and tracking. |
| 3:00 | Video | Set "Vehicle detector" back to "COCO-pretrained YOLO11n", then drop `pan_test.mp4` (100 frames at 25 fps) | One car with a Tunisian plate: one confirmed reading, `132 تونس 7067`, with the number of reads and the agreement (rehearsal: 29 reads, 100 % agree). |
| 3:30 | Results | Open the tab, scroll | "The same numbers as on the slides, read from the experiment files." |
| 3:50 | – | Back to slide 15 | – |

Camera tab: skip in the main demo. Use it only if there is spare time and a printed plate photo to hold up.

### If the demo fails

- Do not debug live. Say "I will show the recording instead" and open backup slide B5.
- B5 holds screenshots S1–S8 (section 7) in the same click order as the table above.
- Also embed in B5 the two annotated videos saved with "Download annotated video" during rehearsal (save them as `demo_backup_traffic.mp4` and `demo_backup_pan.mp4`).
- Optional: a 60–90 s screen recording of the whole demo, made during rehearsal, placed on B5.

---

## 7. Checklist before building the deck

### Figures that already exist

| ID | File | Slide | Status |
|---|---|---|---|
| F1 | `runs/plate_det/plate_yolo11n_v1/results.png` | 9 | exists |
| F2 | `runs/figures/plate_detector_near_far.png` | 9 (or table) | exists |
| F3 | `runs/plate_det/plate_yolo11n_v1/val_batch0_labels.jpg` | 8 | exists |
| F4 | `runs/figures/ocr_training_curves.png` | 11 | exists |
| F5 | `runs/figures/ocr_enhancement_ablation.png` | 12 | exists |
| F6 | `runs/figures/ocr_examples.png` | 12, B3 | exists |
| F7 | `runs/plate_det/plate_yolo11n_v1/BoxPR_curve.png`, `runs/plate_det/plate_yolo11n_v1_test_far_small/BoxPR_curve.png` | B2 | exist |
| F8 | `runs/labeling/sheet_00.png` | B4 | exists |
| F9 | `runs/vehicle_det/vehicle_yolo11n_v1/train_batch0.jpg` | 6 (inset) | exists |

### Figures still being produced

- `runs/vehicle_det/vehicle_yolo11n_v1/results.png` (slide 7): written at the end of Model 1 training.
- `runs/figures/vehicle_detector_sizes.png` and `experiments/vehicle_det/comparison_v1.json` (slide 7): `scripts/vehicle/evaluate_vehicle_detector.py`.
- `experiments/ablation/enhancement_v1.json` (slide 12): `scripts/evaluate_enhancement_ablation.py`.
- `experiments/plate_side/plate_side_v1.json` (slide 15): check `experiments/plate_side/plate_text_test.csv` by hand (133 rows), then run `scripts/plate/evaluate_plate_side.py`.

### Screenshots to take from the app

| ID | What | Slide |
|---|---|---|
| S1 | Image tab after sample 1: full page with boxes and the plate list | 14, B5 |
| S2 | Close-up of the 5-step strip for one vehicle | 14, B5 |
| S3 | The four switches and the two confidence sliders | B5 |
| S4 | "Compare with every step off": both results side by side | 12 (optional), B5 |
| S5 | Image tab with the UA-DETRAC sample: many vehicles | B5 |
| S6 | Video tab during `traffic_MVI_40864.mp4`: boxes, track ids, frames per second | B5 |
| S7 | Video tab at the end of `pan_test.mp4`: voted reading, reads, agreement; plus 4–5 frames for diagram D8 | 13, B5 |
| S8 | Results tab, top part | B5 |

### Other images

| ID | What | Where from | Slide |
|---|---|---|---|
| S9 | One UA-DETRAC frame | `data/raw/nguynttthanh_ua-detrac-yolo/test/images/` | 6 |
| S10 | One Open Images photo | `data/raw/abdallahwagih_cars-detection/` (test folder) | 6 |
| S11 | One Tunisian photo and its vehicle crop | app sample 1, or `data/processed/plate_det_v1/images/test/` | 3, 8 |
| S12 | Three real plate crops | `data/raw/bechirbrahem_tunisian-licence-plates/` | 10 |
| S13 | Three synthetic plates | save a few with `TunisianPlateSynth(seed=0).sample()` from `src/alpr/plate/synth.py` | 10 |

---

## 8. Placeholders to fill

| Where | Placeholder | Fill from |
|---|---|---|
| Slide 1 | `[[team member names]]`, `[[presentation date]]` | you |
| Slide 2 | `[[name]]`, `[[role]]` rows | you |
| Slide 15 | plate side end to end, near and far, number of checked crops | `experiments/plate_side/plate_side_v1.json` |
| Closing card | repo URL (optional) | you |
| Backup B1 | reason KITTI was not used (if asked) | you |
| Demo | frames per second on the demo laptop | Video tab during rehearsal |

Slides 7 and 12 are filled from the measured files (2026-11-19).
