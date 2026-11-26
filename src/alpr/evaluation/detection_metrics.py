"""Detection metrics with a breakdown by object size (COCO size rules).

AP@0.5 per class (all-point interpolated precision-recall area) and per size bucket:
small < 32² px, medium 32²-96², large > 96² (box area in the evaluated image's pixels).
For a size bucket, predictions matched to objects of another size are ignored, and unmatched
predictions count as false positives only if their own size is in the bucket (as in COCO).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

SIZE_BUCKETS = {"small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, float("inf"))}


@dataclass
class Box:
    image: str
    cls: int
    xyxy: tuple[float, float, float, float]
    score: float = 1.0

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def size_of(area: float) -> str:
    return next(name for name, (lo, hi) in SIZE_BUCKETS.items() if lo <= area < hi)


def _ap(tp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    recall = ctp / n_gt
    precision = ctp / np.arange(1, len(tp) + 1)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(preds: list[Box], gts: list[Box], classes: list[str], iou_thr: float = 0.5,
             conf_thr: float = 0.35) -> dict:
    """Returns AP@iou_thr per class and per size, plus precision/recall at ``conf_thr``."""
    gt_by = defaultdict(list)
    for g in gts:
        gt_by[(g.image, g.cls)].append(g)
    # match every prediction once, best score first, to the best unmatched GT of its class
    matched_gt: dict[int, Box] = {}
    used = set()
    for i, p in sorted(enumerate(preds), key=lambda ip: -ip[1].score):
        best, best_iou = None, iou_thr
        for g in gt_by[(p.image, p.cls)]:
            if id(g) in used:
                continue
            o = iou(p.xyxy, g.xyxy)
            if o >= best_iou:
                best, best_iou = g, o
        if best is not None:
            used.add(id(best))
            matched_gt[i] = best

    order = sorted(range(len(preds)), key=lambda i: -preds[i].score)
    out = {"per_class": {}, "per_size": {}, "n_images": len({g.image for g in gts})}
    aps = []
    for c, name in enumerate(classes):
        idx = [i for i in order if preds[i].cls == c]
        tp = np.array([1.0 if i in matched_gt else 0.0 for i in idx])
        n_gt = sum(1 for g in gts if g.cls == c)
        ap = _ap(tp, n_gt)
        keep = [i for i in idx if preds[i].score >= conf_thr]
        tp_at = sum(1 for i in keep if i in matched_gt)
        out["per_class"][name] = {
            "n_gt": n_gt, "AP50": ap,
            "precision": tp_at / len(keep) if keep else float("nan"),
            "recall": tp_at / n_gt if n_gt else float("nan"),
        }
        if not np.isnan(ap):
            aps.append(ap)
    out["mAP50"] = float(np.mean(aps)) if aps else float("nan")

    for bucket in SIZE_BUCKETS:
        bucket_aps, n_total, tp_total, kept_total = [], 0, 0, 0
        for c in range(len(classes)):
            n_gt = sum(1 for g in gts if g.cls == c and size_of(g.area) == bucket)
            tps = []
            for i in order:
                p = preds[i]
                if p.cls != c:
                    continue
                g = matched_gt.get(i)
                if g is not None:
                    if size_of(g.area) != bucket:
                        continue  # belongs to another size: ignore
                    tps.append((p.score, 1.0))
                elif size_of(p.area) == bucket:
                    tps.append((p.score, 0.0))
            ap = _ap(np.array([t for _, t in tps]), n_gt)
            if not np.isnan(ap):
                bucket_aps.append(ap)
            n_total += n_gt
            tp_total += sum(1 for s, t in tps if t and s >= conf_thr)
            kept_total += sum(1 for s, _ in tps if s >= conf_thr)
        out["per_size"][bucket] = {
            "n_gt": n_total,
            "mAP50": float(np.mean(bucket_aps)) if bucket_aps else float("nan"),
            "recall": tp_total / n_total if n_total else float("nan"),
            "precision": tp_total / kept_total if kept_total else float("nan"),
        }
    return out
