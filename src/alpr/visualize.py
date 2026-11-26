"""Draw results on frames (vehicle boxes, plate boxes, readings) for the app and for exported videos."""

from __future__ import annotations

import cv2
import numpy as np

from alpr.contracts import FrameResult, PlateStatus

# BGR versions of the app palette (see src/alpr/ui/static/app.css)
LANE_YELLOW = (13, 185, 232)  # #E8B90D
SIGN_BLUE = (140, 79, 30)  # #1E4F8C
VALID_GREEN = (74, 122, 47)  # #2F7A4A
INVALID_RED = (30, 38, 179)  # #B3261E
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GUESS_GREY = (88, 88, 88)  # label of a reading not confirmed by the vote yet


def _label(img: np.ndarray, text: str, x: int, y: int, fg, bg, scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    pad = max(2, int(4 * scale))
    y = max(th + 2 * pad, y)
    cv2.rectangle(img, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), bg, -1)
    cv2.putText(img, text, (x + pad, y - pad), font, scale, fg, thick, cv2.LINE_AA)


def draw_result(frame: np.ndarray, result: FrameResult, stable_text: dict[int, str] | None = None,
                selected: int | None = None, guess_text: dict[int, str] | None = None) -> np.ndarray:
    """Photo (``stable_text`` None): every plate is labelled with its reading.
    Video (``stable_text`` maps track_id -> confirmed text): a confirmed reading gets the black label; until
    then the plate shows its best reading so far (``guess_text`` track_id -> text, else this frame's read)
    on a grey label. ``selected`` highlights one vehicle_id."""
    img = frame.copy()
    h, w = img.shape[:2]
    scale = max(0.45, min(1.2, w / 1400))
    line = max(2, int(round(w / 500)))
    for v in result.vehicles:
        b = v.bbox
        thick = line * 2 if selected == v.vehicle_id else line
        cv2.rectangle(img, (b.x1, b.y1), (b.x2 - 1, b.y2 - 1), LANE_YELLOW, thick)
        tag = f"{v.vehicle_class.value} {v.confidence:.2f}"
        if v.track_id is not None:
            tag = f"#{v.track_id} {tag}"
        _label(img, tag, b.x1, b.y1, BLACK, LANE_YELLOW, scale)
    for p in result.plates:
        pb = result.plate_bbox_in_frame(p)
        color = VALID_GREEN if p.status is PlateStatus.VALID else INVALID_RED
        cv2.rectangle(img, (pb.x1, pb.y1), (pb.x2 - 1, pb.y2 - 1), WHITE, line + 2)
        cv2.rectangle(img, (pb.x1, pb.y1), (pb.x2 - 1, pb.y2 - 1), color, line)
        v = result.vehicle(p.vehicle_id)
        bg = BLACK
        if stable_text is None:
            text = p.text or "?"
        else:
            text = stable_text.get(v.track_id, "")
            if not text:
                text, bg = (guess_text or {}).get(v.track_id, "") or p.text or "", GUESS_GREY
        if text:
            _label(img, text, pb.x1, pb.y2 + int(28 * scale) + 6, WHITE, bg, scale * 1.1)
    return img
