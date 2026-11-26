"""Stable plate readings for video: one vote box per tracked vehicle.

The same car is read in many frames; single reads flicker (a blurred frame drops or changes a digit).
Each read with OCR confidence >= 0.5 votes for its text with weight = OCR confidence x detection
confidence, valid Tunisian formats count double, and the vehicle shows the text with the most weight so far.
This never invents text: the winner is always one of the strings actually read.

Agreement is judged on the frames where the winning text was seen (from its first to its last read,
counting reads one character away from it): a track id can be reused by another car before or after,
and its reads should not count against this one. Reads of the same length that differ from the winner
by one character (``9001`` / ``9007``) count for it: that is the usual OCR slip on a small plate.
A reading is confirmed after 3 exact reads of it with 70 % or more agreement.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from alpr.contracts import PlateResult, PlateStatus

MIN_READS = 3  # exact reads of the winning text
MIN_AGREEMENT = 0.7


def one_char_apart(a: str, b: str) -> bool:
    """Same length and at most one different character."""
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1


@dataclass
class TrackVotes:
    weights: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    reads: int = 0
    best_crop: object = None  # plate crop of the most confident read, for display
    best_conf: float = -1.0
    vehicle_class: str = ""
    first_frame: int = 0
    last_frame: int = 0
    history: list[tuple[int, str, float]] = field(default_factory=list)  # (frame, text, weight)
    _cache: tuple | None = None

    def add(self, frame_index: int, text: str, weight: float) -> None:
        self.weights[text] += weight
        self.reads += 1
        self.history.append((frame_index, text, weight))
        self._cache = None

    def _judge(self) -> tuple[str, float, int]:
        if self._cache is None:
            if not self.weights:
                self._cache = ("", 0.0, 0)
            else:
                text = max(self.weights, key=self.weights.get)
                seen = [f for f, t, _ in self.history if one_char_apart(text, t)]
                inside = [(t, w) for f, t, w in self.history if seen[0] <= f <= seen[-1]]
                total = sum(w for _, w in inside)
                support = sum(w for t, w in inside if one_char_apart(text, t))
                exact = sum(1 for _, t, _ in self.history if t == text)
                self._cache = (text, support / total if total else 0.0, exact)
        return self._cache

    @property
    def text(self) -> str:
        return self._judge()[0]

    @property
    def agreement(self) -> float:
        """Share of the vote weight, over the frames where the winner was seen, held by the winner and
        its one-character variants (1.0 = all reads there agree)."""
        return self._judge()[1]

    def confirmed(self, min_reads: int = MIN_READS, min_agreement: float = MIN_AGREEMENT) -> bool:
        text, agreement, exact = self._judge()
        return bool(text) and exact >= min_reads and agreement >= min_agreement


class PlateVoter:
    def __init__(self, min_confidence: float = 0.5) -> None:
        self.tracks: dict[int, TrackVotes] = {}
        self.min_confidence = min_confidence  # reads the OCR itself doubts do not vote

    def add(self, track_id: int | None, plate: PlateResult, frame_index: int, vehicle_class: str = "") -> None:
        if track_id is None or plate.status is PlateStatus.NO_TEXT or not plate.text:
            return
        if (plate.ocr_confidence or 0.0) < self.min_confidence:
            return
        votes = self.tracks.setdefault(track_id, TrackVotes(first_frame=frame_index))
        weight = (plate.ocr_confidence or 0.0) * plate.detection_confidence
        if plate.status is PlateStatus.VALID:
            weight *= 2.0
        votes.add(frame_index, plate.text, weight)
        votes.last_frame = frame_index
        votes.vehicle_class = vehicle_class or votes.vehicle_class
        if weight > votes.best_conf:
            votes.best_conf, votes.best_crop = weight, plate.plate_crop

    def text_for(self, track_id: int | None) -> str:
        votes = self.tracks.get(track_id) if track_id is not None else None
        return votes.text if votes else ""

    def confirmed_text(self, track_id: int | None, min_reads: int = MIN_READS,
                       min_agreement: float = MIN_AGREEMENT) -> str:
        """The voted text once it is trusted (enough reads that agree), else ""."""
        votes = self.tracks.get(track_id) if track_id is not None else None
        return votes.text if votes is not None and votes.confirmed(min_reads, min_agreement) else ""

    def summary(self) -> list[dict]:
        rows = []
        for tid, v in sorted(self.tracks.items()):
            rows.append({"track_id": tid, "text": v.text, "reads": v.reads, "agreement": round(v.agreement, 2),
                         "confirmed": v.confirmed(), "vehicle_class": v.vehicle_class,
                         "first_frame": v.first_frame, "last_frame": v.last_frame})
        return rows
