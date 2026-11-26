# Presentation: slide by slide (for Canva)

A technical deck of about 35 slides plus backups. Each slide carries **one idea**: a short title, very
little text, one strong visual. The explanation is in "Say", for you, not on the slide.

* Every number comes from a file in `experiments/` (or a build log); the source is named on the slide.
* Every image listed exists already. Regenerate them with:
  `python scripts/presentation/make_assets.py` (images and charts) and the Mermaid commands in § B.
* Asset folders (not in Git, copy them into Canva):
  * `runs/presentation/images/` real examples made by our models
  * `runs/presentation/charts/` result charts and training curves
  * `runs/presentation/diagrams/` every diagram, PNG (for Canva) and SVG (to edit)
  * `runs/presentation/screenshots/` the web app
* Diagram sources: `docs/presentation/diagrams/*.mmd` (also copied in each slide below).

---

## A. Design system (keep it the same on every slide)

**Colours** (same as the app)

| Role | Hex |
|---|---|
| Background (concrete) | `#E3E5E0` |
| Panels, cards (paper) | `#F3F4F0` |
| Text (asphalt) | `#262B2F` |
| Secondary text | `#5E656A` |
| Highlight: vehicles, switches, numbers to look at (lane yellow) | `#E8B90D` |
| Accent: models, links (road-sign blue) | `#1E4F8C` |
| Good / bad | `#2F7A4A` / `#B3261E` |
| The plate | black `#0A0A0A`, characters `#F4F4F2`, rim `#B9BCC0` |

**Type**: Barlow (titles 40–48 pt SemiBold, body 20–24 pt Regular), Barlow Condensed for big numbers,
Noto Kufi Arabic for تونس. All are in Canva's font list.

**Signature**: the black Tunisian plate. Use it on the title slide, the section dividers and for every
reading on a slide. Build it from three text boxes (number, تونس, number) on a black rounded rectangle,
never one text box: mixing Arabic and digits in one box reorders them.

**Rules**: one idea per slide; maximum ~25 words of slide text; no bullet walls; numbers big and
alone; source line at the bottom in 12 pt grey; lots of empty space; no gradients, no stock icons.

**Six layouts**

```
L1 TITLE                          L2 STATEMENT                     L3 DIAGRAM
┌──────────────────────────┐     ┌──────────────────────────┐     ┌──────────────────────────┐
│                          │     │ Title                    │     │ Title                    │
│  [ 130  تونس  9017 ]     │     │                          │     │ ┌──────────────────────┐ │
│  Reading Tunisian plates │     │  One big sentence.       │     │ │   diagram, full width │ │
│  subtitle                │     │                [visual]  │     │ └──────────────────────┘ │
│  names · date            │     │ source                   │     │ one caption line         │
└──────────────────────────┘     └──────────────────────────┘     └──────────────────────────┘
L4 TWO COLUMNS                    L5 RESULT                        L6 SECTION DIVIDER
┌──────────────────────────┐     ┌──────────────────────────┐     ┌──────────────────────────┐
│ Title                    │     │ Title                    │     │                          │
│ ┌───────────┐ • point 1  │     │ ┌──────────────┐  0.47   │     │  02                      │
│ │  visual   │ • point 2  │     │ │    chart     │  small  │     │  Architecture            │
│ └───────────┘ • point 3  │     │ └──────────────┘  AP     │     │  [plate motif, small]    │
│ source                   │     │ takeaway line · source   │     │                          │
└──────────────────────────┘     └──────────────────────────┘     └──────────────────────────┘
```

---

## B. Rendering the diagrams yourself (optional)

All diagrams are already rendered in `runs/presentation/diagrams/`. To change one, edit its `.mmd` file
and run (from `docs/presentation/diagrams/`):

```bash
npx -p @mermaid-js/mermaid-cli mmdc -i 01_pipeline.mmd -o 01_pipeline.png -c theme.json -s 3 -b "#F3F4F0"
```

You can also paste any Mermaid block below into https://mermaid.live and export PNG/SVG.

---

## C. The slides

### Part 1 · The problem

---

#### Slide 1 · Title (L1)

**On slide**
* Plate motif: `130` · تونس · `9017`
* "Reading Tunisian licence plates in photos and video"
* "A three-model computer vision system: detection, recognition, validation"
* `[[names]]` · Faculté des Sciences de Sfax · Vision par ordinateur · `[[date]]`

**Visual**: the plate motif (or `runs/presentation/images/walk_7_reading.png`).

**Say**: "We built a system that finds every vehicle in a photo or a video, finds its plate, reads it and
checks it against Tunisian formats. I'll show how it is designed, why we made each choice, and how we
measured that each choice works."

---

#### Slide 2 · The problem (L4)

**On slide**
* Left: `walk_1_photo.jpg`
* Right, three lines:
  * In: photo, video or webcam, several vehicles
  * Out: vehicle, class, plate box, text, valid or not, confidence, time
  * Hard: tiny plates, Arabic word between numbers, blur, night

**Visual**: `runs/presentation/images/walk_1_photo.jpg` (a held-out test photo, 3024 × 5376 px).

**Say**: "The plate in this phone photo is about 300 × 75 pixels inside a 16-megapixel image: under
0.2 % of the picture. Tunisian plates also mix two scripts: digits, then the Arabic word تونس, then
digits. And real images are blurred, dark or tilted. The output is not just a string: it is a
structured result with boxes, classes, confidences and a validity flag, for every vehicle."

---

#### Slide 3 · From the brief to our system (L6-style table)

**On slide** (small table)

| Brief step | Our component |
|---|---|
| 1. Improve the image | Clean up the photo (OpenCV) |
| 2. Detect vehicles | Model 1 · YOLO11n |
| 3. Detect the plate | Model 2 · YOLO11n on vehicle crops |
| 4. Prepare the plate | Deskew, resize, enhance |
| 5. Read + validate | Model 3 · CRNN + CTC, Tunisian rules |
| (video) | ByteTrack + vote |

**Say**: "Every step of the brief maps to one component we can switch, replace and measure on its own.
We added video tracking and a vote, because one frame is not enough to trust a reading."

---

### Part 2 · Architecture

---

#### Slide 4 · Section divider: Architecture (L6)

---

#### Slide 5 · System architecture (L3)

**On slide**: the diagram, one caption line: "Three specialised models, switchable image steps, one structured result."

**Visual**: `runs/presentation/diagrams/01_pipeline.png` (wide band). Backup, tall version: `01b_pipeline_detailed.png`.

```mermaid
flowchart LR
    IN["Photo · video · webcam"]:::io --> S1(["clean up photo?"]):::switch
    S1 --> M1["MODEL 1<br/>YOLO11n<br/>vehicles"]:::model
    M1 --> R1["vehicle<br/>crops"]:::data
    R1 --> S2(["enhance vehicle?"]):::switch
    S2 --> M2["MODEL 2<br/>YOLO11n<br/>plate"]:::model
    M2 --> R2["plate<br/>crop"]:::data
    R2 --> S3(["straighten /<br/>enhance plate?"]):::switch
    S3 --> M3["MODEL 3<br/>CRNN + CTC<br/>characters"]:::model
    M3 --> V["Tunisian<br/>validator"]:::rule
    V --> OUT["117 TUN 3989<br/>+ boxes, confidences"]:::io
    M1 -. video .-> TR["ByteTrack<br/>vehicle ids"]:::cv
    TR -.-> VOTE["vote per vehicle<br/>3+ reads, 60 %+"]:::rule
    V -.-> VOTE
    VOTE -.-> OUT
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
    classDef switch fill:#FFF6D6,stroke:#E8B90D,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
    classDef io fill:#F3F4F0,stroke:#262B2F,color:#262B2F
```

**Say**: "Follow the dark boxes: three neural networks. Model 1 finds vehicles in the whole frame. Each
vehicle is cropped, and Model 2 looks for the plate only inside that crop. The plate crop goes to
Model 3, a sequence reader. A rule-based validator turns its output into a Tunisian plate or flags it.
The yellow tags are optional image steps; each is a switch, because we measured that they help only
in bad conditions. For video, a tracker keeps vehicle identities and a vote turns many readings into
one trusted plate."

---

#### Slide 6 · Why a cascade (L4)

**On slide**
* Diagram: Full photo → Vehicle → Plate → Characters, with real sizes
* Three wins: smaller search space · replace one model without touching the others · measure each stage
* One cost: **errors propagate**: a missed vehicle is a missed plate

**Visual**: `runs/presentation/diagrams/02_cascade_zoom.png`

```mermaid
flowchart LR
    A["Full photo<br/>3024 × 5376 px"]:::io -->|"Model 1"| B["Vehicle crop<br/>1215 × 836 px"]:::data
    B -->|"Model 2"| C["Plate crop<br/>288 × 74 px"]:::data
    C -->|"Model 3"| D["Characters<br/>130T9017"]:::data
    D -->|"rules"| E["130 TUN 9017"]:::io
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef io fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
```

**Say**: "These are the real sizes for our example photo. Each stage shrinks the problem: from 16
megapixels to one vehicle, to one plate, to eight characters. A single detector looking for a
300-pixel plate in a 16-megapixel image would also find signs and shop fronts. The price of the
cascade is error propagation, so we measure every stage separately, including how many small, far
vehicles Model 1 misses."

---

#### Slide 7 · One photo through the system (L3)

**On slide**: the strip, caption: "Held-out test photo, 16 megapixels · 17 ms end to end on the laptop GPU".

**Visual**: `runs/presentation/images/walk_strip.png` (or the separate `walk_1` … `walk_7` images, one per click).

**Say** (real values for this photo, from the run that made the images):
"Model 1 finds the car with confidence 0.91 at pixels (489, 1099) to (1704, 1935). Model 2 finds the
plate inside that crop with confidence 0.83. The plate is resized to a 32 × 128 grey image, the only
thing the reader ever sees. The reader outputs `130T9017` with confidence 0.998, and the validator
returns `130 TUN 9017`, valid ordinary format. The whole chain took 17 ms: 6 ms for vehicles, 11 ms
for the plate side."

---

#### Slide 8 · The contracts between components (L4)

**On slide**
* Left: class diagram
* Right: "Plate boxes live in vehicle-crop pixels. The frame result converts them:
  frame = vehicle origin + crop position"

**Visual**: `runs/presentation/diagrams/03_contracts.png` + `runs/presentation/images/coordinates_crop_to_frame.png`

```mermaid
classDiagram
    direction LR
    class VehicleROI {
      vehicle_id : int
      bbox : BBox  (frame pixels)
      vehicle_class : car | truck | bus | motorcycle
      confidence : float
      crop : image (original)
      enhanced_crop : image | None
      track_id : int | None
    }
    class PlateResult {
      vehicle_id : int
      bbox : BBox  (vehicle-crop pixels)
      detection_confidence : float
      plate_crop : image
      ocr_input : image
      raw_text : str
      text : str
      status : valid | invalid_format | no_text
      ocr_confidence : float
    }
    class FrameResult {
      vehicles : list~VehicleROI~
      plates : list~PlateResult~
      timings_ms : dict
      plate_bbox_in_frame(plate) BBox
    }
    VehicleROI --> PlateResult : recognize(vehicle)
    FrameResult o-- VehicleROI
    FrameResult o-- PlateResult
```

**Say**: "The two halves of the system never share hidden state; they exchange these typed objects
(`src/alpr/contracts.py`). That is what let us develop and test the plate side before the vehicle side
existed, with fake detectors. A concrete example from our photo: the vehicle crop starts at (489, 1099)
in the photo; the plate is at (259, 542) inside the crop; so in the photo it is at
(489 + 259, 1099 + 542) = (748, 1641). One more rule: original pixels are never overwritten. Enhanced
images live next to them, so we can always compare with and without."

---

### Part 3 · Inside every component

---

#### Slide 9 · Section divider: Components (L6)

---

#### Slide 10 · Image enhancement: three OpenCV steps (L4)

**On slide**
* Bilateral filter: removes noise, keeps edges
* Auto-gamma: brightens dark images, darkens washed-out ones
* CLAHE: local contrast without shifting colours
* "Model 1 may look at the cleaned photo; crops are always cut from the original."

**Visual**: `runs/presentation/images/enhance_frame_example.png` (one test frame: 11 vehicles as recorded, 4 when dark and noisy, 10 after clean-up)

**Say**: "Bilateral filtering averages a pixel only with neighbours of similar colour, so edges survive.
Gamma correction applies `out = in^γ`, with γ chosen so the mean brightness moves toward mid-grey,
clipped to [0.5, 2]. CLAHE is next slide. This frame is one example; the averaged numbers come in the
evaluation part. Code: `src/alpr/vehicle/preprocessing.py`."

---

#### Slide 11 · CLAHE in one picture (L3)

**On slide**: three panels, caption: "Global equalisation uses one curve for the whole image. CLAHE
equalises 8 × 8 tiles and clips each histogram, so noise is not blown up."

**Visual**: `runs/presentation/images/clahe_vs_global.png`

**Say**: "Contrast Limited Adaptive Histogram Equalisation. Adaptive: each tile gets its own
equalisation, so a dark bumper and a bright sky are both improved. Contrast limited: the histogram is
clipped at 2× before equalising, so flat noisy areas are not stretched into grain. We apply it only to
the lightness channel (LAB colour space), so colours stay natural."

---

#### Slide 12 · Model 1: vehicle detector (L4)

**On slide**
* YOLO11n: one pass → boxes + classes + confidence
* Classes: car · truck · bus · motorcycle
* Box + 4 % margin, so the plate is never cut
* 6.5–6.7 ms per image (RTX 4050)

**Visual**: `runs/presentation/images/walk_2_vehicles.jpg` (or `tracking_ids.png`, first frame)

**Say**: "YOLO is a one-stage detector: a single forward pass predicts boxes and classes for the whole
image, which is what makes video possible. The n, for nano, is the smallest version: about 6.5
milliseconds per image on our laptop GPU (`experiments/vehicle_det/comparison_v1.json`). We enlarge
each box by 4 % before cropping because detector boxes are tight, and a plate on the bumper edge can
be cut off. Code: `src/alpr/vehicle/detector.py`."

---

#### Slide 13 · Model 1 data: near + far, classes from a teacher (L3)

**On slide**: diagram + the two-image strip; caption: "Boxes drawn by people, classes from a teacher model (86 % matched)."

**Visual**: `runs/presentation/diagrams/04_model1_data.png` + `runs/presentation/images/model1_data_near_far.png`

```mermaid
flowchart LR
    subgraph FAR["Far, small vehicles"]
      D1["UA-DETRAC<br/>traffic-camera video<br/>1 class: vehicle"]
    end
    subgraph NEAR["Near vehicles"]
      O1["Open Images photos<br/>Car, Bus, Truck,<br/>Motorcycle, Ambulance"]
    end
    D1 --> T["Teacher YOLO11m<br/>gives each box a class<br/>(IoU ≥ 0.5; 86 % matched)"]:::rule
    O1 --> N["Map names<br/>ambulance → car"]:::rule
    T --> M["Merge: car, truck, bus, motorcycle"]:::data
    N --> M
    M --> S["Split by video<br/>40 test videos never seen"]:::rule
    S --> V1["v1: 5,896 frames + photos × 3"]:::model
    S --> V2["v2: 2,948 frames + photos × 6"]:::model
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
```

**Say**: "The brief asks for both near and far vehicles. UA-DETRAC, recommended in the brief, gives
traffic-camera video with many small vehicles, every one boxed; but this copy has a single class,
'vehicle'. We kept the human boxes and asked a bigger COCO model, YOLO11m, to name each box: if one of
its detections overlaps the box with IoU ≥ 0.5, we take its class. That matched 66,967 of 78,244 boxes;
the rest became 'car' (`teacher_stats.json`). This is pseudo-labelling: cheap, but the classes can be
wrong, so on UA-DETRAC we judge the model on finding vehicles, not on naming them. Open Images adds near
vehicles and nearly all our motorcycles."

---

#### Slide 14 · A dataset we rejected (L2)

**On slide**: "We checked labels before training. This set was dropped: trucks labelled 'car', many vehicles without a box."

**Visual**: `runs/presentation/images/rejected_dataset_example.png`

**Say**: "A detector learns that anything without a box is background. Training on this set would teach
it to ignore real vehicles. We also dropped a 5,000-image Roboflow set because about 1,180 of its images
are copies of the professor's photos, which would leak our test images into training."

---

#### Slide 15 · Model 2: the plate, inside the vehicle (L4)

**On slide**
* YOLO11n, one class: `license_plate`, 416 px input
* Trained on **vehicle crops**, like at runtime
* Plate box in crop pixels → converted for the photo

**Visual**: `runs/presentation/images/walk_4_plate_in_crop.jpg`

**Say**: "At runtime Model 2 only ever sees a vehicle crop. If we trained it on whole street photos it
would learn a different scale and context. So we turned the plate datasets into vehicle crops (next
slide). 416 pixels is enough because a crop is much smaller than a photo, and it keeps the model fast:
7.9 ms per crop (`experiments/plate_det/plate_yolo11n_v1.json`)."

---

#### Slide 16 · Model 2 data: crops, far copies, duplicate groups (L3)

**On slide**: diagram + `model2_data_near_far.png`; caption "1,474 images · test: 133 near + 133 far".

**Visual**: `runs/presentation/diagrams/05_model2_data.png`, `runs/presentation/images/model2_data_near_far.png`, `runs/presentation/images/duplicate_photos.png`

```mermaid
flowchart LR
    P["737 Tunisian photos<br/>one plate box each"]:::io --> Y["COCO YOLO11s<br/>finds vehicles"]:::cv
    Y --> A["Give each plate to the<br/>vehicle box that contains it"]:::rule
    A --> C["Crop vehicle (0–8 % margin)<br/>move plate box into crop pixels"]:::cv
    C --> N["Near crop"]:::data
    C --> F["Far copy<br/>shrunk to 64–224 px"]:::data
    H["Perceptual hash<br/>19 duplicate pairs"]:::rule --> SP
    N --> SP["Split 70/15/15<br/>by duplicate group"]:::rule
    F --> SP
    SP --> T["1,474 images<br/>test: 133 near + 133 far"]:::model
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef io fill:#F3F4F0,stroke:#262B2F,color:#262B2F
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
```

**Say**: "The plate datasets give full photos with one plate box. We detect the vehicles, give each plate
to the vehicle containing it, crop, and move the box into crop coordinates. Other cars in the photo are
not used as 'no plate' examples, because their plates were never labelled. Every crop also gets a
shrunk copy, 64 to 224 pixels, to imitate far vehicles, and those form a separate far test. Finally, a
perceptual hash found 19 pairs of near-identical photos, like these two; each pair stays on one side of
the split."

---

#### Slide 17 · Plate preprocessing (L3)

**On slide**: diagram; caption "Binarisation is implemented but off: it erases thin strokes on small plates."

**Visual**: `runs/presentation/diagrams/06_plate_preprocessing.png`

```mermaid
flowchart LR
    A["Plate crop<br/>any size, BGR"]:::data --> B{"Straighten?"}:::switch
    B -- on --> C["Canny edges → Hough lines<br/>→ rotate (max ±20°)<br/>→ height 64 px"]:::cv
    B -- off --> D
    C --> D{"Enhance?"}:::switch
    D -- on --> E["Bilateral denoise<br/>CLAHE contrast<br/>unsharp mask"]:::cv
    D -- off --> F
    E --> F["Gray, resize 32 × 128<br/>scale to −1…1"]:::cv
    F --> G["CRNN"]:::model
    X["Otsu binarization<br/>implemented, off:<br/>erases thin strokes"]:::off
    classDef switch fill:#FFF6D6,stroke:#E8B90D,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
    classDef off fill:#F3F4F0,stroke:#C7CBC4,color:#5E656A,stroke-dasharray: 4 3
```

**Say**: "Whatever happens before, the reader always receives the same thing: a 32 × 128 grey image
scaled to −1…1. A fixed input is what lets one network handle plates from 80 to 1,000 pixels wide.
Code: `src/alpr/plate/rectification.py`, `enhancement.py`, `ocr.py`."

---

#### Slide 18 · Deskew, step by step (L3)

**On slide**: the 4 panels; caption "Corrects rotation only, not perspective (that would need the plate's 4 corners)."

**Visual**: `runs/presentation/images/deskew_steps.png` (a real test plate: the photo is already tilted
+4.9°; we add 12°; the estimate is −7.6° against an expected −7.1°; rotated back it is level)

**Say**: "Canny finds intensity edges; the probabilistic Hough transform finds long straight segments:
the plate border and the character rows. We keep segments within ±20° and take their length-weighted
median angle, which ignores a few stray lines, then rotate back. Its limit: a plate seen from the side
is a trapezoid, not a rotated rectangle. Fixing that needs a perspective warp from the 4 corners, and
our datasets only give rectangles."

---

#### Slide 19 · Model 3: the CRNN (L3)

**On slide**: diagram; caption "2.05 M parameters · 13 outputs per column: 0–9, T (تونس), N (ن ت), blank".

**Visual**: `runs/presentation/diagrams/07_crnn.png`

```mermaid
flowchart LR
    I["Input<br/>1 × 32 × 128"]:::data --> C1["Conv 32 + pool<br/>32 × 16 × 64"]:::cnn
    C1 --> C2["Conv 64 + pool<br/>64 × 8 × 32"]:::cnn
    C2 --> C3["Conv 128 ×2 + pool(2,1)<br/>128 × 4 × 32"]:::cnn
    C3 --> C4["Conv 256 ×2 + pool(2,1)<br/>256 × 2 × 32"]:::cnn
    C4 --> C5["Conv (2×1)<br/>256 × 1 × 32"]:::cnn
    C5 --> S["32 columns<br/>× 256 features"]:::data
    S --> L["BiLSTM × 2<br/>128 per direction"]:::rnn
    L --> H["Linear<br/>32 × 13 classes"]:::rnn
    H --> O["CTC<br/>loss in training<br/>greedy decode at inference"]:::rule
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef cnn fill:#262B2F,stroke:#262B2F,color:#FFFFFF
    classDef rnn fill:#1E4F8C,stroke:#1E4F8C,color:#FFFFFF
    classDef rule fill:#FFF6D6,stroke:#E8B90D,color:#262B2F
```

**Say**: "The trick is in the pooling: the first two poolings halve height and width, the next two
halve only the height. So the image keeps 32 positions along its width while its height collapses to
1. The result is a left-to-right sequence of 32 feature vectors, one per vertical strip of the plate.
A two-layer bidirectional LSTM reads that sequence in both directions, so an unclear digit can use
its neighbours. A linear layer gives, for each of the 32 positions, a score for each of 13 symbols.
We represent the Arabic word تونس as one symbol T, because it always appears as a whole, and the RS
mark ن ت as N."

---

#### Slide 20 · CTC: learning without character positions (L3)

**On slide**: the real decoding image; one line: "We know the text, not where each character is."

**Visual**: `runs/presentation/images/ctc_decoding_real.png` (real output of our reader on a test plate) + `runs/presentation/diagrams/08_ctc.png`

```mermaid
flowchart LR
    A["32 columns<br/>best symbol each"]:::data -->|"--1--2--88---TTTT-88-00-88-66---"| B["Merge repeats"]:::cv
    B -->|"-1-2-8-T-8-0-8-6-"| C["Remove blanks"]:::cv
    C -->|"128T8086"| D["Validator"]:::rule
    D --> E["128 TUN 8086"]:::io
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
    classDef io fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
```

**Say**: "Our labels are just `128T8086`; nobody marked where each digit is. Connectionist Temporal
Classification solves this: during training, CTC sums the probability of every alignment of the label
over the 32 columns, with a blank symbol for 'no character here', and maximises it. At inference we
take the best symbol per column, merge repeats, drop blanks. This picture is real output: a character
spans several columns, so '88' or 'TTTT' collapse to one symbol. The blank is what makes a real double
letter possible: two identical characters next to each other must be written '8-8', otherwise they
would merge. Why not detect each character? Touching, dirty or tilted characters make segmentation
fail, and we would need a box for every character."

---

#### Slide 21 · Model 3 data: real plates split by text + synthetic plates (L3)

**On slide**: diagram + the two strips; caption "900 crops but 596 plates: split by plate text."

**Visual**: `runs/presentation/diagrams/12_model3_data.png`, `runs/presentation/images/same_plate_many_photos.png`, `runs/presentation/images/synthetic_plates.png`

```mermaid
flowchart LR
    Z["Zindi recognition set<br/>900 crops, 596 different plates"]:::io --> SP["Split by plate TEXT<br/>665 / 115 / 120"]:::rule
    SP --> TR["Train: real crops × 8<br/>light augmentation"]:::data
    SP --> TE["Validation + test<br/>real plates only"]:::data
    G["Synthetic generator<br/>fonts, تونس, perspective,<br/>blur, noise, light"]:::cv --> SY["8,000 new plates<br/>per epoch"]:::data
    TR --> M["CRNN training<br/>real / synth / mixed"]:::model
    SY --> M
    M --> TE
    classDef io fill:#F3F4F0,stroke:#262B2F,color:#262B2F
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
```

**Say**: "The only labelled Tunisian plate text we found is 900 crops from a Zindi competition, and one
plate appears in up to 10 photos. A random split would test the reader on plates it memorised, so we
split by plate text. To add variety we wrote a generator that renders Tunisian plates with real fonts,
shapes the Arabic word correctly and degrades them with perspective, blur, noise, JPEG and lighting. It
is used in training only; every reported number is on real plates."

---

#### Slide 22 · Tunisian validation: rules, not guesses (L3)

**On slide**: diagram; one line: "Fix look-alikes, never invent or drop a digit."

**Visual**: `runs/presentation/diagrams/09_validator.png`

```mermaid
flowchart LR
    R["Reader output<br/>e.g. 117T3989"]:::data --> N["Normalize<br/>Arabic-Indic digits → 0-9<br/>تونس → T, ن ت → N<br/>O→0, B→8 (look-alikes only)"]:::cv
    N --> Q1{"digits at all?"}:::switch
    Q1 -- no --> X1["no_text"]:::bad
    Q1 -- yes --> Q2{"1–3 digits T 1–4 digits?"}:::switch
    Q2 -- yes --> OK1["valid, ordinary<br/>117 TUN 3989"]:::ok
    Q2 -- no --> Q3{"5–6 digits N?"}:::switch
    Q3 -- yes --> OK2["valid, RS<br/>103679 NT"]:::ok
    Q3 -- no --> X2["invalid_format<br/>text kept, never repaired"]:::bad
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef switch fill:#FFF6D6,stroke:#E8B90D,color:#262B2F
    classDef ok fill:#E3F1E8,stroke:#2F7A4A,color:#262B2F
    classDef bad fill:#F8E5E3,stroke:#B3261E,color:#262B2F
```

**Say**: "Reading and validating are separate jobs. The network says what it sees; the validator says
whether that is a Tunisian plate: series of 1–3 digits, تونس, serial of 1–4 digits, or 5–6 digits
followed by ن ت for RS plates. We tightened the RS rule to 5–6 digits after a motion-blurred crop was
read as 5948N and wrongly accepted. We would rather show 'format not recognised' than silently produce
a valid-looking wrong plate."

---

#### Slide 23 · Video: tracking with ByteTrack (L3)

**On slide**: the 4 frames; caption "Same id on the same vehicle across frames 0 → 45."

**Visual**: `runs/presentation/images/tracking_ids.png`

**Say**: "ByteTrack links each new detection to an existing track by box overlap, and it also uses
low-confidence detections to keep a track alive through blur or occlusion. It does not read plates;
it gives us one identity per vehicle, so we can collect that vehicle's readings over time."

---

#### Slide 24 · Video: a confidence-weighted vote (L3)

**On slide**: diagram + the formula, large:
`weight = detection confidence × reading confidence × (2 if valid format)`

**Visual**: `runs/presentation/diagrams/10_video_vote.png`

```mermaid
flowchart LR
    F["Frame t"]:::io --> M1["Model 1 + ByteTrack<br/>vehicle #12"]:::model
    M1 --> P["Plate side<br/>read + confidences"]:::model
    P --> G{"reading<br/>confidence ≥ 0.5?"}:::switch
    G -- no --> X["ignored"]:::off
    G -- yes --> W["weight = det conf × read conf<br/>× 2 if valid format"]:::rule
    W --> B["Vote box of #12<br/>117 TUN 3989 : 4.1<br/>117 TUN 3988 : 0.9"]:::data
    B --> C{"3+ reads and<br/>60 %+ of the weight?"}:::switch
    C -- yes --> OK["confirmed:<br/>117 TUN 3989"]:::ok
    C -- no --> WAIT["not confirmed yet"]:::off
    classDef io fill:#F3F4F0,stroke:#262B2F,color:#262B2F
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF
    classDef switch fill:#FFF6D6,stroke:#E8B90D,color:#262B2F
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef ok fill:#E3F1E8,stroke:#2F7A4A,color:#262B2F
    classDef off fill:#F3F4F0,stroke:#C7CBC4,color:#5E656A,stroke-dasharray: 4 3
```

**Say**: "One blurred frame can drop a digit, so no single frame decides. Reads the reader itself doubts,
below 0.5, are ignored. The rest vote, weighted by both confidences, with valid formats counting
double. A plate is shown only after 3 reads holding 60 % of the weight. On our Tunisian test clip: one
plate, 29 reads, 100 % agreement. On the Chinese traffic video: no false Tunisian plate at all. The
numbers in the diagram's vote box are an illustration. One honest limit: a vote improves consistency,
not correctness; if the reader repeats the same mistake, the vote repeats it too."

---

### Part 4 · Software

---

#### Slide 25 · Software architecture (L3)

**On slide**: diagram + endpoints table (small).

| Endpoint | Job |
|---|---|
| `POST /api/image` | one photo → every stage |
| `POST /api/video` + MJPEG stream | annotated frames live |
| `WS /api/camera` | webcam frames in, boxes out |
| `GET /api/results` | measured metrics |

**Visual**: `runs/presentation/diagrams/11_software.png` (and backup `15_image_request.png`, the sequence of one request)

```mermaid
flowchart LR
    subgraph L1["Presentation · browser"]
      UI["index.html · app.js · app.css<br/>Image · Video · Camera · Results"]
    end
    subgraph L2["API · FastAPI, one Python process"]
      A1["POST /api/image"]
      A2["POST /api/video<br/>+ MJPEG stream + status"]
      A3["WS /api/camera"]
      A4["GET /api/results"]
    end
    subgraph L3["Inference · ALPRSystem"]
      S["models loaded once<br/>one GPU lock"]
      VM["vehicle/<br/>detector · preprocessing · tracker"]
      PM["plate/<br/>detector · rectification ·<br/>enhancement · ocr · validator"]
    end
    EXP[("experiments/*.json")]
    UI -- "HTTP · WebSocket · MJPEG" --> A1
    UI --> A2
    UI --> A3
    UI --> A4
    A1 --> S
    A2 --> S
    A3 --> S
    S --> VM --> PM
    A4 --> EXP
```

**Say**: "Three layers. The browser only displays. FastAPI turns requests into frames. `ALPRSystem`
loads the three models once and runs every frame through the same code, whatever the source: photo,
video or webcam. One lock serialises GPU work: simple and safe on a 6 GB laptop GPU, at the cost of
not processing two requests at the same time. The Results tab reads the same JSON files as these
slides, so the demo and the report can never disagree."

---

#### Slide 26 · The web app (L4)

**On slide**: two screenshots; three labels: "switch each step" · "compare with every step off" · "see the 5 steps"

**Visual**: `runs/presentation/screenshots/app_4_compare.png` and `app_5_video_running.png`
(others: `app_1_start.png`, `app_2_image_result.png`, `app_3_five_steps.png`, `app_6_video_done.png`, `app_7_results_page.png`)

**Say**: "Everything on these slides can be shown live: every switch, the side-by-side comparison, the
vehicle-detector menu, and video with tracking. I'll demo it at the end."

---

### Part 5 · Training and evaluation

---

#### Slide 27 · Section divider: Does it work? (L6)

---

#### Slide 28 · Keeping the test honest (L3)

**On slide**: diagram; one line: "Test data never seen in training or model choice."

**Visual**: `runs/presentation/diagrams/13_no_leakage.png`

```mermaid
flowchart LR
    subgraph M1["Model 1"]
      a["consecutive video frames<br/>are near-identical"] --> a2["split by VIDEO"]
    end
    subgraph M2["Model 2"]
      b["19 duplicate photo pairs"] --> b2["split by DUPLICATE GROUP"]
    end
    subgraph M3["Model 3"]
      c["one plate up to 10 photos"] --> c2["split by PLATE TEXT"]
    end
    a2 --> R["Test data never seen<br/>in training or model choice"]
    b2 --> R
    c2 --> R
```

**Say**: "Each dataset has its own way of leaking: neighbouring video frames, duplicate photos, the same
plate photographed again. A random split would give flattering numbers. We split along the thing that
repeats. Every number from here on is on held-out data."

---

#### Slide 29 · Training at a glance (L6 table)

**On slide**

| Model | Starts from | Data | Settings | Time (RTX 4050) |
|---|---|---|---|---|
| 1 · vehicles | COCO YOLO11n | 8,530 images (v1) | 640 px, 30 epochs | 30 min |
| 2 · plates | COCO YOLO11n | 1,018 crops | 416 px, stopped at epoch 70 | 9 min |
| 3 · reader | random | 665 real + 8,000 synthetic / epoch | 40 epochs, CTC | 9 min (mixed) |

**Visual**: small curves: `runs/presentation/charts/model1_v1_results.png`, `model2_results.png`, `ocr_training_curves.png`

**Say**: "All three models trained on a laptop GPU. Model 2 stopped early: no improvement for 25
epochs. Times: 1,824 s, 524 s and 561 s (`runs/*/results.csv`, `runs/ocr/*/history.csv`). On CPU the
plate detector took about 90 s per epoch against 7.5 s on the GPU."

---

#### Slide 30 · Experiment 1: does fine-tuning Model 1 help? (L5)

**On slide**: chart + big number "0.17 → 0.47" "small vehicles, traffic cameras"

**Visual**: `runs/presentation/charts/vehicle_detector_sizes.png`

| AP@0.5, any vehicle | Traffic: small | Traffic: all | Close-up photos |
|---|---|---|---|
| COCO-pretrained | 0.173 | 0.778 | **0.742** |
| Fine-tuned v1 | **0.468** | 0.860 | 0.662 |
| Fine-tuned v2 | 0.454 | **0.866** | 0.633 |

Source: `experiments/vehicle_det/comparison_v1.json` · 2,354 frames / 28,272 vehicles and 126 photos / 258 vehicles

**Say**: "Same test images for all three. On traffic cameras, fine-tuning almost triples the detection of
small, far vehicles, and recall on them goes from 16.7 % to 36.0 %. But on close-up photos the
original COCO model is better: our fine-tuned models saw only 878 different photos. Version 2 repeated
those photos twice as often; it did not help, because repeating images adds no new information. This is
a domain trade-off, not a failure."

---

#### Slide 31 · Decision 1: use each model where it measured best (L2)

**On slide**: "Default: COCO-pretrained (Tunisian footage is close-up or street level). Menu: fine-tuned v1 / v2 for traffic cameras."

**Visual**: crop of `app_5_video_running.png` showing the "Vehicle detector" menu.

**Say**: "Instead of pretending one model is best everywhere, the app lets you choose, with the measured
reason written under the menu. In the demo I'll switch detectors on the traffic video."

---

#### Slide 32 · Experiment 2: plates near and far (L5)

**On slide**: chart + numbers "0.995 near · 0.969 far (mAP@0.5)"

**Visual**: `runs/presentation/charts/plate_detector_near_far.png` (+ `model2_BoxPR_curve.png` if space)

| Test set | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| near (133) | 1.000 | 0.991 | 0.995 | 0.775 |
| far (133) | 0.999 | 0.940 | 0.969 | 0.703 |

Source: `experiments/plate_det/plate_yolo11n_v1.json`

**Say**: "Precision stays at 1.0: when it says plate, it is a plate. Far vehicles cost recall, 0.991 to
0.940, because some far plates are only a few pixels high. mAP@0.5:0.95 is lower because it also rewards
tight box edges. Two cautions: the far test is made by shrinking images, and test crops come from the
same photo collection as training, so a new camera may score lower."

---

#### Slide 33 · Experiment 3: does synthetic data help the reader? (L5)

**On slide**: three big numbers: "85.8 % real · 55.0 % synthetic · 88.3 % both" (plates read completely right, 120 real test plates)

**Visual**: `runs/presentation/charts/ocr_training_curves.png`

Source: `experiments/ocr/crnn_{real,synth,mixed}_v1.json` · CER 3.6 % / 24.4 % / 3.4 %

**Say**: "Synthetic plates alone do not transfer to real photos: the domain gap is large. Added to the real
plates they help a little, 85.8 to 88.3 %, a character error rate of 3.4 %. But with 120 test plates one
plate is 0.83 points, so this gain is three plates: promising, not proven."

---

#### Slide 34 · Where the reader still fails (L3)

**On slide**: the example strip; caption "Typical errors: one similar digit (8/0, 4/6, 2/7), an edge digit lost on a cut or blurred plate."

**Visual**: `runs/presentation/charts/ocr_examples.png`

**Say**: "Errors are mostly one character. The validator catches some of them, a missing digit often
breaks the format, but not a wrong digit that keeps the format valid. That is the case the video vote
and better training data must handle."

---

#### Slide 35 · Experiment 4: with and without enhancement, the protocol (L3)

**On slide**: diagram; one line: "Same weights, same images, only the step changes."

**Visual**: `runs/presentation/diagrams/14_ablation_protocol.png`

```mermaid
flowchart LR
    T["Held-out test images"]:::data --> C1["As recorded"]:::data
    T --> C2["Dark and noisy copy<br/>30 % brightness + noise σ 10"]:::data
    C1 --> OFF1["step off"]:::cv
    C1 --> ON1["step on"]:::cv
    C2 --> OFF2["step off"]:::cv
    C2 --> ON2["step on"]:::cv
    OFF1 & ON1 & OFF2 & ON2 --> M["Same weights<br/>measured at the stage the step targets"]:::model
    M --> R["Model 1: vehicles AP<br/>Model 2: plate mAP<br/>Model 3: plates read right"]:::rule
    classDef data fill:#E3E5E0,stroke:#C7CBC4,color:#262B2F
    classDef cv fill:#FFFFFF,stroke:#5E656A,color:#262B2F
    classDef model fill:#262B2F,stroke:#262B2F,color:#FFFFFF,font-weight:bold
    classDef rule fill:#E8EEF6,stroke:#1E4F8C,color:#262B2F
```

**Say**: "An ablation: change one thing, keep everything else fixed. Each step is measured where it is meant
to help: photo clean-up on vehicle finding, vehicle enhancement on plate finding, plate steps on reading.
And because our test images are mostly well lit, we also run everything on a dark, noisy copy."

---

#### Slide 36 · Experiment 4: results (L5)

**On slide**: chart; takeaway: "Clean images: no gain. Dark images: every step helps."

**Visual**: `runs/presentation/charts/enhancement_ablation.png` (+ examples `enhance_frame_example.png`, `enhance_plate_example.png`)

| Step | Measured with | As recorded: off → on | Dark and noisy: off → on |
|---|---|---|---|
| Clean up the photo | vehicles found, AP@0.5 | 87.2 → 87.0 % | **62.3 → 68.4 %** |
| Enhance each vehicle | far plates, mAP@0.5 | 97.0 → 96.5 % | **63.8 → 77.2 %** |
| Enhance plates | plates read fully right | 88.3 → 85.8 % | **75.0 → 82.5 %** |
| Straighten plates | plates read fully right | 88.3 → 87.5 % | 75.0 → 75.8 % |

Source: `experiments/ablation/enhancement_v1.json` · 600 frames / 6,319 vehicles, 133 far crops, 120 plates

**Say**: "On clean images enhancement changes little or costs a little: our models learned from ordinary
images, and enhancement moves pixels away from what they know. On dark, noisy images every enhancement
step recovers a large part of the loss: +6 points of vehicles found, +13 points of far plates, +7.5 points
of plates read. Straightening does not help in either case. Decision: steps are switches, off by default,
on for dark or noisy input. Our choices come from measurements, not assumptions."

---

#### Slide 37 · Speed (L6 numbers)

**On slide**: three big numbers
* **6.5 ms** vehicle detection per image
* **10–13 fps** busy traffic video, ~29 vehicles per frame
* **33–42 fps** one car

**Say**: "Measured on the laptop RTX 4050. Video speed depends on the number of vehicles, because every
vehicle goes through Model 2 and Model 3. The traffic video is recorded at 10 frames per second, so
it runs in real time. Sources: `experiments/vehicle_det/comparison_v1.json` (detection time) and the
app's Video tab (frames per second)."

---

### Part 6 · Close

---

#### Slide 38 · Limitations and next steps (L6 table)

**On slide**

| Limitation | Next step |
|---|---|
| End-to-end accuracy on full photos not measured yet | hand-check the 133-crop sheet, then measure |
| Errors propagate: a missed vehicle is a missed plate | raise Model 1 recall on small vehicles |
| Deskew = rotation only | 4-corner plate detection + perspective warp |
| Small plate test sets (120, 133) | more labelled Tunisian plates |
| No Tunisian traffic video | record our own, test there |
| Vote ≠ truth | calibrated confidences, sequence-level reading |
| Only ordinary and RS formats | add government, diplomatic, military |

**Say**: "The biggest open item: we measured every stage, but not yet the whole chain on full photos.
88.3 % on cropped plates is not 88.3 % on photos, because the vehicle and the plate must first be found.
The sheet for that measurement is ready (`experiments/plate_side/plate_text_test.csv`)."

---

#### Slide 39 · What we built (L2)

**On slide**, four short lines:
* Three models, each trained and measured on its own
* Data built for the job: near/far, crops, synthetic, no leakage
* Every image step measured with and without
* One web app for photo, video and webcam

**Say**: "Not three networks glued together, but an inference system: preprocessing, orchestration,
typed contracts, tracking, validation, evaluation and visualisation, with each design choice backed by a
measurement."

---

#### Slide 40 · Live demo, then questions (L1-style)

**On slide**: plate motif `000 · تونس · 0000`, "Live demo" then "Questions".

**Demo script (4 minutes)**

| Time | Do | Show |
|---|---|---|
| 0:00 | `python -m alpr.ui`, open http://127.0.0.1:8000, Image tab, Sample 1 | 2 vehicles, 1 plate; the far car has none |
| 0:30 | click the plate in the list | the 5-step strip |
| 1:00 | Sample 2, turn on "Enhance plates" and "Compare with every step off" | both runs side by side, same reading |
| 1:45 | Video tab, detector "Fine-tuned v2", drop `runs/demo/traffic_MVI_40864.mp4` | tracking ids, ~10 fps; no false Tunisian plates on Chinese traffic |
| 2:45 | detector back to "COCO-pretrained", drop `runs/demo/pan_test.mp4` | one confirmed plate, 29 reads, 100 % agree |
| 3:30 | Results tab | the same numbers as the slides |

Fallback if anything fails: the screenshots in `runs/presentation/screenshots/`.

---

## D. Backup slides (after "Questions")

* **B1 · All datasets we looked at** (table from `data/README.md`: used, rejected, why).
* **B2 · Model 1 per class** (`experiments/vehicle_det/comparison_v1.json` → `per_class`; on photos
  fine-tuning improves car 0.553 → 0.670 and truck 0.584 → 0.701 but loses motorcycle 0.707 → 0.379;
  UA-DETRAC test has one motorcycle, so its per-class column is not meaningful).
* **B3 · Training curves and confusion matrices**: `runs/presentation/charts/model1_v1_results.png`,
  `model1_v2_results.png`, `model2_results.png`, `*_confusion_matrix_normalized.png`, `*_BoxPR_curve.png`.
* **B4 · One request, step by step**: `runs/presentation/diagrams/15_image_request.png`.
* **B5 · Plate steps on the reader, all variants**: `runs/presentation/charts/ocr_enhancement_ablation.png`.
* **B6 · The detailed pipeline**: `runs/presentation/diagrams/01b_pipeline_detailed.png`.

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as FastAPI
    participant S as ALPRSystem
    B->>A: POST /api/image (photo + switches)
    A->>S: run(frame, settings)
    S->>S: clean up photo (if on)
    S->>S: Model 1 → vehicle crops
    S->>S: Model 2 → plate crops
    S->>S: straighten / enhance (if on)
    S->>S: Model 3 → text → validator
    S-->>A: FrameResult + timings
    A-->>B: JSON: annotated photo, crops, readings
    Note over B: draws the 5-step strip and the plate list
```

---

## E. Questions you should be ready for

| Question | Short answer |
|---|---|
| Why two YOLO models? | Model 1 shrinks the search to vehicles; Model 2 specialises in plates at vehicle scale. Each is trained and measured separately. |
| Why CRNN and not YOLO on characters? | A CRNN reads the whole line from the plate text alone; character detection needs a box per character and fails on touching or dirty characters. |
| Why CTC? | We know the text but not where each character is; CTC sums over all alignments, with a blank for gaps and repeated letters. |
| What if Model 1 misses the vehicle? | The plate is lost: error propagation. That is why we measured Model 1 recall by size. |
| Detection vs reading confidence? | Detection: the detector's score for a box. Reading: geometric mean of the kept characters' probabilities. Neither is a calibrated probability of being right. |
| Why not always enhance? | Measured: no gain on clean images, clear gain on dark ones. So it is a switch. |
| Why pseudo-labels? | UA-DETRAC has one class; a bigger model named each human-drawn box. We judge Model 1 on finding vehicles there, because the classes may be wrong. |
| How do you avoid leakage? | Split by video, by duplicate group, by plate text. |
| Why is the fine-tuned detector not the default? | Better on traffic cameras, worse on close-up photos; the app uses each where it measured best. |
| Why 32 × 128? | Plates are about 4:1; a fixed size lets one network read plates of any size, and 32 columns are enough for 8–9 symbols with blanks. |
| What is mAP@0.5:0.95? | AP averaged over IoU thresholds 0.5 to 0.95: it also rewards precise box edges. |
| Biggest remaining challenge? | End-to-end accuracy on real Tunisian traffic: far plates, blur, night. |
