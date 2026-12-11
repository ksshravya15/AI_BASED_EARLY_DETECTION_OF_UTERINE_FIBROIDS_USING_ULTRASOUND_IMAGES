"""Individual Fibroid Morphological Analysis using OpenCV contour geometry.

Computes objective geometric and intensity descriptors for each connected
foreground region extracted by ``instance_segmentation.py``.

Important:
- Morphological descriptors characterize the geometry of the extracted spatial
  region and are not standalone clinical diagnoses.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _fit_axes(contour: np.ndarray) -> tuple[float, float]:
    """Return (major_axis_px, minor_axis_px) using fitEllipse with minAreaRect fallback."""
    if len(contour) >= 5:
        try:
            (_, _), (d1, d2), _ = cv2.fitEllipse(contour)
            if math.isfinite(d1) and math.isfinite(d2) and d1 > 0.0 and d2 > 0.0:
                return float(max(d1, d2)), float(min(d1, d2))
        except cv2.error:
            pass

    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    major = float(max(w, h))
    minor = float(min(w, h))
    return max(major, 1.0), max(minor, 1.0)


def _classify_geometry(circularity: float, aspect_ratio: float) -> str:
    if aspect_ratio <= 1.35 and circularity >= 0.65:
        return "Round / Oval"
    if aspect_ratio > 1.75:
        return "Elongated"
    return "Irregular / Lobulated"


def analyze_region_morphology(
    *,
    component_mask: np.ndarray,
    heatmap_array: np.ndarray | None = None,
    base_rgb: np.ndarray | None = None,
    mm_per_pixel: float | None = None,
) -> dict[str, Any] | None:
    """Compute geometric, echogenicity, and activation metrics for a binary region mask."""
    if (
        component_mask is None
        or not isinstance(component_mask, np.ndarray)
        or component_mask.ndim != 2
        or component_mask.size == 0
    ):
        return None

    fg_bool = component_mask > 0
    area_px = int(np.count_nonzero(fg_bool))
    if area_px == 0:
        return None

    binary_u8 = np.where(fg_bool, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    contour_area = float(cv2.contourArea(contour))
    effective_area = contour_area if contour_area > 0.0 else float(area_px)

    perimeter_px = float(cv2.arcLength(contour, True))
    if perimeter_px > 1e-6:
        circularity = min(1.0, max(0.0, (4.0 * math.pi * effective_area) / (perimeter_px ** 2)))
    else:
        circularity = 0.0

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = min(1.0, max(0.0, effective_area / hull_area)) if hull_area > 1e-6 else 1.0

    major_axis_px, minor_axis_px = _fit_axes(contour)
    aspect_ratio = major_axis_px / minor_axis_px if minor_axis_px > 1e-6 else 1.0
    ratio_sq = (minor_axis_px / major_axis_px) ** 2 if major_axis_px > 1e-6 else 1.0
    eccentricity = math.sqrt(max(0.0, min(1.0, 1.0 - ratio_sq)))

    mean_intensity: float | None = None
    std_intensity: float | None = None
    if (
        base_rgb is not None
        and isinstance(base_rgb, np.ndarray)
        and base_rgb.ndim == 3
        and base_rgb.shape[:2] == component_mask.shape
    ):
        gray = cv2.cvtColor(np.clip(base_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        pixels = gray[fg_bool].astype(np.float32)
        if pixels.size > 0:
            mean_intensity = round(float(np.mean(pixels)), 2)
            std_intensity = round(float(np.std(pixels)), 2)

    mean_activation: float | None = None
    peak_activation: float | None = None
    if (
        heatmap_array is not None
        and isinstance(heatmap_array, np.ndarray)
        and heatmap_array.shape == component_mask.shape
    ):
        act_vals = heatmap_array[fg_bool].astype(np.float32)
        if act_vals.size > 0:
            mean_activation = round(float(np.mean(act_vals)), 4)
            peak_activation = round(float(np.max(act_vals)), 4)

    calibrated = (
        mm_per_pixel is not None
        and math.isfinite(float(mm_per_pixel))
        and float(mm_per_pixel) > 0.0
    )
    spacing = float(mm_per_pixel) if calibrated else None

    return {
        "perimeter_px": round(perimeter_px, 2),
        "major_axis_px": round(major_axis_px, 2),
        "minor_axis_px": round(minor_axis_px, 2),
        "aspect_ratio": round(aspect_ratio, 3),
        "eccentricity": round(eccentricity, 4),
        "circularity": round(circularity, 4),
        "solidity": round(solidity, 4),
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "mean_activation": mean_activation,
        "peak_activation": peak_activation,
        "shape_descriptor": _classify_geometry(circularity, aspect_ratio),
        "calibrated": calibrated,
        "mm_per_pixel": round(spacing, 6) if spacing is not None else None,
        "area_mm2": round(area_px * (spacing ** 2), 3) if spacing is not None else None,
        "perimeter_mm": round(perimeter_px * spacing, 3) if spacing is not None else None,
        "major_axis_mm": round(major_axis_px * spacing, 3) if spacing is not None else None,
        "minor_axis_mm": round(minor_axis_px * spacing, 3) if spacing is not None else None,
    }
