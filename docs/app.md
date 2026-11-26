# The web app: upload, watch every stage, switch steps on and off

```bash
source .venv/bin/activate
pip install -e ".[vehicle,plate,ui]"
python -m alpr.ui            # open http://127.0.0.1:8000
python -m alpr.ui --device cpu   # without a GPU (slower)
```

The app needs the weights in `weights/` (see [weights/README.md](../weights/README.md)). The
"Vehicle detector" menu lists the Model 1 weights that are present.

## What it does

| Mode | Input | What you see |
|---|---|---|
| Image | a photo (drag and drop, file picker, or a sample) | annotated photo; one plate per vehicle in the side list; for the selected vehicle the five steps: photo, vehicle crop, plate crop, the exact image the reader saw, reading |
| Video | MP4 / AVI / MOV | annotated frames live while the video is processed, progress and frames per second, one voted reading per tracked vehicle, download of the annotated video |
| Camera | the laptop webcam | live boxes and readings drawn over the camera picture; readings stabilised per tracked vehicle |
| Results | – | the measured metrics of the three models and the training figures |

**Steps that can be switched on and off** (same switches in every mode):

| Switch | Code | Where it acts |
|---|---|---|
| Clean up the photo | `alpr.vehicle.preprocessing.enhance_frame` | whole frame, before Model 1 (denoise, automatic gamma, CLAHE) |
| Enhance each vehicle | `alpr.vehicle.preprocessing.enhance_vehicle` | vehicle crop, before Model 2 (contrast, sharpening) |
| Straighten plates | `alpr.plate.rectification` | plate crop, before Model 3 (deskew) |
| Enhance plates | `alpr.plate.enhancement` | plate crop, before Model 3 (denoise, CLAHE, sharpen) |
| Vehicle / plate confidence | detector thresholds | which detections are kept |
| Vehicle detector (menu) | `alpr.system.VEHICLE_MODELS` | Model 1 weights: COCO-pretrained (default, best on close-up and street photos) or fine-tuned v1 / v2 (best on traffic cameras), see [vehicle_side.md](vehicle_side.md) |

**Compare with every step off** runs the same photo a second time with all four switches off and
shows both results side by side; each reading in the list says what the plain run read. This is the
live version of the with/without-enhancement experiment.

**Before and after** (button above the photo, Image mode) shows one image at a time, large, with a line
to drag between the image as received (left) and the same image after the steps that are on (right):

| Stage | Before | After | Changed by |
|---|---|---|---|
| Photo | photo as received | cleaned-up photo (what Model 1 looks at) | Clean up the photo |
| Vehicle | vehicle as cut from the photo | enhanced vehicle (what Model 2 looks at) | Enhance each vehicle |
| Plate | plate as cut from the photo | the exact image Model 3 reads | Enhance each vehicle, Straighten plates, Enhance plates |

Vehicle and Plate follow the vehicle selected in the side list. When no step changes a stage, it shows
the one image and says so. The plate "before" is cut from the vehicle as received (`crop_received` in
`/api/image`), so it really is before every step.

Original pixels are never overwritten: enhanced images are made next to them, and Model 1 can
look at the cleaned-up frame while the crops are still cut from the original.

## Video: tracking and voting

Model 1 tracks vehicles with ByteTrack (`YoloVehicleDetector.track`). Every plate read in a frame
votes for its text, weighted by detection and reading confidence, with valid Tunisian formats
counting double; reads with a reading confidence under 0.5 do not vote (`alpr.vehicle.tracker.PlateVoter`).
The list shows a plate once it is **confirmed**: the winning text was read exactly 3 times or more,
and it holds 70 % or more of the vote **over the frames where it was seen** (from its first read to its
last). Two details make this work on dashcam video:

- **One-digit slips count for the winner.** A read of the same length that differs by one character
  (`175 TUN 9007` or `175 TUN 9031` for `175 TUN 9001`) supports it: that is the usual OCR slip on a
  small plate. Reads of another length (a dropped digit) do not, so a truncated read never wins.
- **Only the frames where the plate was seen are judged.** ByteTrack can give a track id to another
  car once the first one leaves the frame, and a big close-up box can catch a neighbour's plate for a
  few frames. Those reads, before or after, no longer count against the plate.

Readings not confirmed yet, and plates that never match a Tunisian format (for example foreign
plates), are summarised in one line each instead of being listed. The winner is always a text that
was actually read; nothing is invented. Vehicles that lose their track and come back with a new id
are merged in the list when their reading is the same.

How the rule was chosen: every read of four clips was recorded once, then replayed under each
candidate rule. With the older rule (60 % of all the car's reads, exact text only) the 3:12 Hay El
Khadra clip listed 1–2 plates; the taxi `175 TUN 9001` was read 31 times but its exact text held 24 %.
With this rule it lists 7. On two Hay El Khadra clips, 12 of the 14 listed plates match their crops by eye
and the other 2 are too blurry to check. Looser rules listed more but let in false plates: on a Chinese traffic
video, where no plate is Tunisian, letting any one-character difference count (dropped digits too)
or using "twice the weight of any rival" listed plates such as `18 TUN 78`; this rule lists none.

On the video (and the camera view) every plate box gets its reading from the first frame it is read.
A **grey** label is the best reading so far for that vehicle (the vote leader, or this frame's read
before any vote); it turns **black** once the reading is confirmed, the same rule as the list. On
dashcam footage many plates stay grey: far plates under 40 px wide come out different from frame to
frame and never settle.

Measured on this laptop (RTX 4050): a busy traffic video with about 29 vehicles per frame runs at
11 frames per second, one car at 33 frames per second; a 1000 × 747 photo takes about 12 ms once the
models are loaded (the first request loads them and takes 1–2 s). On the CPU, a 3024 × 5376 phone
photo took 0.25 s.

## How it is built

* `src/alpr/system.py`: loads the three models once; `ALPRSystem.run(frame, settings)` runs
  enhancement, Model 1 (+ tracking), Model 2, Model 3 and validation and returns the contract
  `FrameResult` plus the enhanced frame.
* `src/alpr/ui/server.py`: FastAPI in the same Python process. `POST /api/image`,
  `POST /api/video` + `GET /api/video/{id}/stream` (MJPEG) + `/status`, `WS /api/camera`,
  `GET /api/results`. One lock serialises GPU work between requests.
* `src/alpr/ui/static/`: one HTML page, one stylesheet, one script, no build step and no framework.
  Fonts are bundled so the demo works offline.

A custom page was chosen over Streamlit because the demo needs live video frames, a webcam overlay
and a side-by-side comparison, which are awkward in Streamlit's rerun model; it is still one
Python process.

## Design

The look comes from the road: concrete grey page `#E3E5E0`, paper panels `#F3F4F0`, asphalt text
`#262B2F`, lane-marking yellow `#E8B90D` for vehicles and the active step, road-sign blue `#1E4F8C`
for controls. Type is Barlow, a typeface derived from highway signs, with Barlow Condensed for plate
digits and Noto Kufi Arabic for تونس. The one strong element is the reading itself, drawn as a real
Tunisian plate (black, white characters, silver rim); everything else stays quiet. Keyboard focus is
visible, motion is limited to the five steps appearing in order and respects reduced-motion settings,
and the layout collapses to one column on small screens.

## Tests

`tests/test_vehicle_and_app.py` checks the API with a fake system (no models needed): every stage is
returned for an image, non-images are rejected with a clear message, and the camera WebSocket returns
boxes and the voted reading.
