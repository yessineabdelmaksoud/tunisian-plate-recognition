"""Tests for the vehicle side, the video vote, detection metrics and the web API (with a fake system).
Parts needing OpenCV, PyTorch or FastAPI are skipped when those are not installed (CI)."""

import importlib.util

import numpy as np
import pytest

from alpr.contracts import BBox, FrameResult, PlateResult, PlateStatus, VehicleClass, VehicleROI
from alpr.evaluation.detection_metrics import Box, evaluate, size_of

needs_cv2 = pytest.mark.skipif(importlib.util.find_spec("cv2") is None, reason="OpenCV not installed")


def blank(h, w):
    return np.zeros((h, w, 3), np.uint8)


def plate(text="117 TUN 3989", status=PlateStatus.VALID, ocr=0.9, det=0.9, vehicle_id=0):
    return PlateResult(vehicle_id=vehicle_id, bbox=BBox(10, 40, 70, 55), detection_confidence=det,
                       plate_crop=blank(15, 60), raw_text=text.replace(" TUN ", "T"), text=text, status=status,
                       ocr_confidence=ocr, plate_format="ordinary" if status is PlateStatus.VALID else None)


# --- detection metrics ----------------------------------------------------------------


def test_size_buckets_follow_coco():
    assert size_of(31 * 31) == "small" and size_of(50 * 50) == "medium" and size_of(100 * 100) == "large"


def test_perfect_predictions_score_one_and_misses_lower_recall():
    gts = [Box("a", 0, (0, 0, 100, 100)), Box("a", 0, (200, 200, 220, 220)), Box("b", 2, (10, 10, 60, 60))]
    perfect = [Box(g.image, g.cls, g.xyxy, 0.9) for g in gts]
    r = evaluate(perfect, gts, ["car", "truck", "bus", "motorcycle"])
    assert r["mAP50"] == pytest.approx(1.0)
    assert r["per_size"]["small"]["recall"] == pytest.approx(1.0)
    missing_small = [p for p in perfect if p.area >= 32 * 32]
    r2 = evaluate(missing_small, gts, ["car", "truck", "bus", "motorcycle"])
    assert r2["per_size"]["small"]["recall"] == 0.0
    assert r2["per_size"]["large"]["mAP50"] == pytest.approx(1.0)


def test_wrong_class_is_a_false_positive():
    gts = [Box("a", 0, (0, 0, 100, 100))]
    r = evaluate([Box("a", 1, (0, 0, 100, 100), 0.9)], gts, ["car", "truck"])
    assert r["per_class"]["car"]["AP50"] == 0.0


# --- video vote -------------------------------------------------------------------------


def test_voter_keeps_the_most_supported_reading():
    from alpr.vehicle.tracker import PlateVoter

    voter = PlateVoter()
    voter.add(7, plate("117 TUN 3989"), 0)
    voter.add(7, plate("117 TUN 3989"), 1)
    voter.add(7, plate("11 TUN 3989", PlateStatus.VALID, ocr=0.95), 2)
    voter.add(7, plate("1173989", PlateStatus.INVALID_FORMAT, ocr=0.99), 3)
    assert voter.text_for(7) == "117 TUN 3989"
    assert voter.confirmed_text(7) == ""  # the winner was read only twice (3 needed)
    (row,) = voter.summary()
    assert row["reads"] == 4 and row["confirmed"] is False
    voter.add(None, plate(), 4)  # no track id: ignored
    assert len(voter.summary()) == 1


def test_one_digit_misreads_count_for_the_winner():
    from alpr.vehicle.tracker import PlateVoter

    voter = PlateVoter()
    for i, text in enumerate(["175 TUN 9001", "175 TUN 9007", "175 TUN 9001", "175 TUN 9031", "175 TUN 9001", "175 TUN 9007"]):
        voter.add(1, plate(text), i)
    # exact text holds only half the weight, but every other read is one character away from it
    assert voter.confirmed_text(1) == "175 TUN 9001"
    assert voter.summary()[0]["agreement"] == pytest.approx(1.0)


def test_reads_of_other_cars_before_and_after_do_not_block_confirmation():
    from alpr.vehicle.tracker import PlateVoter

    voter = PlateVoter()
    frames = ["67 TUN 9017"] * 4 + ["175 TUN 9001"] * 5 + ["106 TUN 1833"] * 4  # the track id is reused
    for i, text in enumerate(frames):
        voter.add(1, plate(text), i)
    voter.add(1, plate("175T93031", PlateStatus.INVALID_FORMAT, ocr=0.9), 6)  # one garbled read in between
    assert voter.text_for(1) == "175 TUN 9001"
    assert voter.confirmed_text(1) == "175 TUN 9001"  # judged on the frames where it was seen


def test_two_different_plates_in_the_same_frames_stay_unconfirmed():
    from alpr.vehicle.tracker import PlateVoter

    voter = PlateVoter()
    for i in range(10):
        voter.add(1, plate("175 TUN 9001" if i % 2 else "128 TUN 3671"), i)
    assert voter.confirmed_text(1) == ""
    assert voter.summary()[0]["confirmed"] is False


# --- settings ---------------------------------------------------------------------------


def test_settings_from_browser_json():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from alpr.system import Settings

    s = Settings.from_dict({"frame_enhance": True, "vehicle_conf": "0.5", "unknown": 1})
    assert s.frame_enhance is True and s.vehicle_conf == 0.5 and s.plate_enhance is False
    off = s.all_off()
    assert off.frame_enhance is False and off.vehicle_conf == 0.5


# --- vehicle enhancement and drawing -----------------------------------------------------


@needs_cv2
def test_vehicle_enhancement_keeps_shape_and_input():
    from alpr.vehicle.preprocessing import auto_gamma, enhance_frame, enhance_vehicle

    rng = np.random.default_rng(0)
    img = (rng.random((60, 80, 3)) * 80).astype(np.uint8)  # dark image
    before = img.copy()
    for fn in (enhance_frame, enhance_vehicle):
        out = fn(img)
        assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(img, before)
    assert auto_gamma(img).mean() > img.mean()  # dark image gets brighter


@needs_cv2
def test_draw_result_marks_vehicle_and_plate():
    from alpr.visualize import draw_result

    frame = blank(200, 300)
    v = VehicleROI(0, BBox(50, 50, 250, 180), VehicleClass.CAR, 0.9, crop=blank(130, 200))
    out = draw_result(frame, FrameResult(vehicles=[v], plates=[plate()]))
    assert out.shape == frame.shape and out.any() and not frame.any()


@needs_cv2
def test_video_overlay_writes_the_reading_before_it_is_confirmed():
    from alpr.visualize import GUESS_GREY, draw_result

    frame = blank(200, 300)
    v = VehicleROI(0, BBox(50, 50, 250, 180), VehicleClass.CAR, 0.9, crop=blank(130, 200), track_id=1)
    result = FrameResult(vehicles=[v], plates=[plate()])
    below_plate = (slice(110, 122), slice(64, 115))  # plate is x 60-120, y 90-105 in the frame
    is_grey = lambda img: (img[below_plate] == GUESS_GREY).all(axis=-1).any()

    guess = draw_result(frame, result, stable_text={})  # video: nothing confirmed yet
    assert guess[below_plate].any() and is_grey(guess)  # the read is written, on a grey label
    voted = draw_result(frame, result, stable_text={}, guess_text={1: "117 TUN 3988"})
    assert not np.array_equal(voted, guess)  # the best reading so far wins over this frame's read
    confirmed = draw_result(frame, result, stable_text={1: "117 TUN 3989"})
    assert confirmed[below_plate].any() and not is_grey(confirmed)  # confirmed: black label


# --- web API with a fake system ----------------------------------------------------------


class FakeTracker:
    pass


class FakeSystem:
    vehicle_weights = type("P", (), {"name": "fake.pt"})()
    device = "cpu"

    def run(self, frame, settings, tracker=None, frame_index=None):
        h, w = frame.shape[:2]
        v = VehicleROI(0, BBox(0, 0, w, h), VehicleClass.CAR, 0.9, crop=frame.copy(), track_id=1 if tracker else None,
                       enhanced_crop=(255 - frame) if settings.vehicle_enhance else None)
        result = FrameResult(vehicles=[v], plates=[plate()], frame_index=frame_index,
                             timings_ms={"enhance": 0.0, "vehicles": 1.0, "plates": 1.0, "total": 2.0})
        return result, (frame.copy() if settings.frame_enhance else None)

    def new_tracker(self, settings=None):
        return FakeTracker()


@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from alpr.ui import server

    monkeypatch.setattr(server, "_system", FakeSystem())
    return TestClient(server.app)


def jpeg(h=120, w=160):
    import cv2

    return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()


def test_api_image_returns_every_stage(client):
    r = client.post("/api/image", files={"file": ("car.jpg", jpeg(), "image/jpeg")},
                    data={"settings": '{"frame_enhance": true}', "compare": "true"})
    assert r.status_code == 200
    data = r.json()
    assert data["annotated"].startswith("data:image/jpeg") and data["enhanced"]
    (v,) = data["vehicles"]
    (p,) = v["plates"]
    assert p["text"] == "117 TUN 3989" and p["parts"] == {"left": "117", "word": "تونس", "right": "3989"}
    assert p["crop"] and p["bbox"] == [10, 40, 70, 55]
    assert data["baseline"]["settings"]["frame_enhance"] is False


def test_api_image_sends_plate_before_every_step(client):
    """The before/after view needs the plate as cut from the vehicle before vehicle enhancement."""
    r = client.post("/api/image", files={"file": ("car.jpg", jpeg(), "image/jpeg")},
                    data={"settings": '{"vehicle_enhance": true, "plate_enhance": true}'})
    (v,) = r.json()["vehicles"]
    (p,) = v["plates"]
    assert p["crop_received"].startswith("data:image/jpeg") and p["crop_received"] != p["crop"]
    r = client.post("/api/image", files={"file": ("car.jpg", jpeg(), "image/jpeg")}, data={"settings": "{}"})
    (p,) = r.json()["vehicles"][0]["plates"]
    assert p["crop_received"] == p["crop"]


def test_api_rejects_non_images(client):
    r = client.post("/api/image", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and "image" in r.json()["detail"]


def test_camera_websocket_returns_detections(client):
    with client.websocket_connect("/api/camera") as ws:
        ws.send_text('{"settings": {"plate_enhance": true}}')
        replies = []
        for _ in range(3):
            ws.send_bytes(jpeg())
            replies.append(ws.receive_json())
    stable = [r["vehicles"][0]["plates"][0]["stable_text"] for r in replies]
    assert stable == ["", "", "117 TUN 3989"]  # confirmed after 3 agreeing reads
    guesses = [r["vehicles"][0]["plates"][0]["guess_text"] for r in replies]
    assert guesses == ["117 TUN 3989"] * 3  # the reading is there from the first frame
    data = replies[-1]
    assert "annotated" not in data  # camera mode sends boxes only, the page draws them
