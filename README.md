# Tunisian License Plate Recognition (ALPR)

Course project: *Système de reconnaissance automatique des plaques d'immatriculation*,
Computer Vision and Applications, Faculté des Sciences de Sfax, I3, 2026–2027.

Given an image or a video, the system finds each vehicle, finds the plate on each
vehicle, reads the plate text, and checks it against Tunisian plate formats.

```
frame ─► [Model 1] vehicle detector ─► vehicle crops ─► (optional enhancement)
      ─► [Model 2] plate detector ─► plate crop ─► rectify / (optional enhancement)
      ─► [Model 3] OCR ─► Tunisian format validation ─► result + UI
```

The three models are separate stages, each measured on its own.

## Run the demo

```bash
source .venv/bin/activate
pip install -e ".[vehicle,plate,ui]"
python -m alpr.ui              # open http://127.0.0.1:8000
```

Upload a photo or a video (or use the camera), see each stage (vehicle, plate, what the reader
saw, reading), switch the enhancement steps on and off, compare with every step off, and drag a
line across each image (photo, vehicle, plate) to see it before and after the steps.
Measured results are on the Results tab. Details: [docs/app.md](docs/app.md).

## Team and ownership

| Area | Owner | Code |
|---|---|---|
| Input (image, video, webcam), vehicle detection, cropping, vehicle enhancement, tracking, Streamlit UI, orchestration | **Student A: Dali** | `src/alpr/vehicle/`, `src/alpr/ui/`, `src/alpr/pipeline.py` |
| Plate detection, rectification, plate enhancement, OCR, Tunisian validation | **Student B: Yessine** | `src/alpr/plate/` |
| Interface between the two halves | **Both** (agree before changing) | `src/alpr/contracts.py`, `tests/test_contracts.py` |
| Metrics, datasets/splits, final report | **Both** | `src/alpr/evaluation/` |

**Start by reading [`src/alpr/contracts.py`](src/alpr/contracts.py).** It defines exactly
what Student A hands to Student B (`VehicleROI`) and what comes back (`PlateResult`),
plus the image and coordinate conventions. Then read [CONTRIBUTING.md](CONTRIBUTING.md)
for how we use Git.

## Where things run

- **Laptop with an NVIDIA GPU** (RTX 4050, 6 GB, CUDA build of PyTorch): all three models were trained
  here; training scripts are in `scripts/`. Google Colab works the same way.
- **Any laptop (CPU):** unit tests and the demo, with the trained weights in `weights/`.

## Setup on a laptop

Python 3.12 is recommended (ML libraries often lag the newest Python release).

```bash
git clone https://github.com/yessineabdelmaksoud/tunisian-plate-recognition.git
cd tunisian-plate-recognition
python3.12 -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.12
pip install -e ".[dev]"            # contract + tests only (fast)
pip install -e ".[vehicle,plate,ui,dev]"  # everything: models, web app, tests
pytest -q
```

## Setup in Colab

First cell of every notebook:

```python
!git clone -q https://github.com/yessineabdelmaksoud/tunisian-plate-recognition.git
%cd tunisian-plate-recognition
!pip install -q -e ".[vehicle]"   # or ".[plate]"
```

Colab machines are wiped when the session ends: save checkpoints to Google Drive
while training, and move final weights as described in [weights/README.md](weights/README.md).

## Repository layout

```
src/alpr/
  contracts.py      shared types and conventions (both)
  pipeline.py       minimal orchestrator used by the contract tests (A)
  system.py         the full system: three models + switchable enhancement steps + tracking
  visualize.py      draws boxes and readings on frames
  vehicle/          Model 1, crops, frame/vehicle enhancement, tracking and plate voting (A)
  plate/            Model 2, rectification, plate enhancement, Model 3, validation (B)
  evaluation/       metrics: detection by object size, CER / exact plate accuracy (both)
  ui/               web app: FastAPI server + one static page (A)
scripts/            dataset download/building, training and evaluation for each model
experiments/        measured results as small JSON files (committed)
tests/              contract + unit tests (run before every push)
notebooks/          Colab notebooks for training/evaluation
data/               datasets, NOT in Git (see data/README.md)
weights/            trained models, NOT in Git (see weights/README.md)
docs/               design notes: app.md, vehicle_side.md, plate_side.md
```

## Results

Metrics are added here only once measured on held-out test data; all of them are also on the
app's Results tab.

- **Vehicle side (Model 1):** see [docs/vehicle_side.md § Results](docs/vehicle_side.md#6-results-measured-2026-11-19).
- **With vs without enhancement, at every stage:** see [docs/enhancement.md](docs/enhancement.md).
- **Plate side (Model 2 + Model 3):** measured on held-out data, see
  [docs/plate_side.md § Results](docs/plate_side.md#7-results-measured-2026-11-17).
