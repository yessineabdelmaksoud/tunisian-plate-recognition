"""Image enhancement before and after vehicle detection.

* ``enhance_frame``: the whole image, before Model 1 (brief step 1: noise, contrast, luminance).
* ``enhance_vehicle``: one vehicle crop, before Model 2. Stored in ``VehicleROI.enhanced_crop``;
  the original crop is never modified, so on/off comparisons stay possible.

Every function returns a new BGR uint8 array.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EnhanceConfig:
    denoise: bool = True
    auto_gamma: bool = True  # brighten dark images / darken washed-out ones toward mid-grey
    clahe: bool = True
    sharpen: bool = False
    clahe_clip: float = 2.0


def auto_gamma(image: np.ndarray, target: float = 0.5) -> np.ndarray:
    """Gamma that moves the mean luminance toward ``target``; mild, clipped to [0.5, 2]."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean()) / 255.0
    if mean <= 0.02 or mean >= 0.98:
        return image.copy()
    gamma = float(np.clip(np.log(target) / np.log(mean), 0.5, 2.0))
    if abs(gamma - 1.0) < 0.05:
        return image.copy()
    table = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(image, table)


def clahe_luminance(image: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    l_channel = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(l_channel)
    return cv2.cvtColor(cv2.merge((l_channel, a, b)), cv2.COLOR_LAB2BGR)


def denoise(image: np.ndarray) -> np.ndarray:
    # Bilateral filtering keeps edges (vehicle outlines, characters) while smoothing sensor noise.
    return cv2.bilateralFilter(image, d=5, sigmaColor=35, sigmaSpace=5)


def unsharp(image: np.ndarray, amount: float = 0.6) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def _apply(image: np.ndarray, cfg: EnhanceConfig) -> np.ndarray:
    out = image.copy()
    if cfg.denoise:
        out = denoise(out)
    if cfg.auto_gamma:
        out = auto_gamma(out)
    if cfg.clahe:
        out = clahe_luminance(out, cfg.clahe_clip)
    if cfg.sharpen:
        out = unsharp(out)
    return out


def enhance_frame(frame: np.ndarray, cfg: EnhanceConfig = EnhanceConfig()) -> np.ndarray:
    return _apply(frame, cfg)


def enhance_vehicle(crop: np.ndarray, cfg: EnhanceConfig = EnhanceConfig(auto_gamma=False, sharpen=True)) -> np.ndarray:
    return _apply(crop, cfg)
