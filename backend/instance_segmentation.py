"""Multi-Fibroid Instance Segmentation using OpenCV connectedComponentsWithStats.

Operates on the spatial activation map produced by the existing Hybrid U-Net + Swin
model's Grad-CAM pipeline without altering model weights, classification logic, or
the original Grad-CAM outputs.

Important limitations:
- Detected regions represent spatial activation components from the research model
  and are NOT confirmed individual fibroids without clinical validation.
- Connected-component labeling cannot automatically separate touching or overlapping
  lesions that form a single connected foreground region.
"""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np

from morphological_analysis import analyze_region_morphology

INSTANCE_LIMITATION_NOTE = (
    "Detected regions are derived from spatial activation thresholding and OpenCV "
    "connected-component labeling. They are not confirmed individual fibroids without "
    "clinical validation, and connected-component analysis cannot automatically separate "
    "touching or overlapping lesions."
)

# Distinct BGR-free RGB palette for color-coded instance overlays
_INSTANCE_PALETTE_RGB: list[tuple[int, int, int]] = [
    (220, 53, 69),    # Crimson
    (13, 148, 136),   # Teal
    (234, 179, 8),    # Amber
    (59, 130, 246),   # Blue
    (168, 85, 247),   # Violet
    (249, 115, 22),   # Orange
    (34, 197, 94),    # Emerald
    (236, 72, 153),   # Pink
]


def _encode_png_data_url(image_array: np.ndarray, is_rgb: bool = True) -> str:
    if is_rgb:
        encoded_input = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    else:
        encoded_input = image_array
    ok, encoded = cv2.imencode(".png", encoded_input)
    if not ok:
        raise RuntimeError("OpenCV failed to encode PNG output.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _empty_result(
    *,
    available: bool,
    min_area_px: int,
    activation_threshold: float,
    mm_per_pixel: float | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    binary_mask_url: str | None = None,
    note: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "available": available,
        "total_regions": 0,
        "min_area_px": int(min_area_px),
        "activation_threshold": float(activation_threshold),
        "mm_per_pixel": mm_per_pixel,
        "image_width": image_width,
        "image_height": image_height,
        "combined_overlay": None,
        "binary_mask": binary_mask_url,
        "regions": [],
        "note": note or INSTANCE_LIMITATION_NOTE,
        "error": error,
    }


def extract_instances_from_binary_mask(
    *,
    binary_mask: np.ndarray,
    base_rgb: np.ndarray | None = None,
    heatmap_array: np.ndarray | None = None,
    min_area_px: int = 80,
    activation_threshold: float = 0.5,
    overlay_alpha: float = 0.45,
    mm_per_pixel: float | None = None,
) -> dict[str, Any]:
    """Identify separate connected regions from a 2D binary mask using connectedComponentsWithStats."""
    if binary_mask is None or not isinstance(binary_mask, np.ndarray):
        return _empty_result(
            available=False,
            min_area_px=min_area_px,
            activation_threshold=activation_threshold,
            error="Binary segmentation mask is missing.",
        )

    if binary_mask.ndim != 2 or binary_mask.shape[0] <= 0 or binary_mask.shape[1] <= 0:
        return _empty_result(
            available=False,
            min_area_px=min_area_px,
            activation_threshold=activation_threshold,
            error=f"Invalid mask dimensions: {getattr(binary_mask, 'shape', None)}.",
        )

    height, width = int(binary_mask.shape[0]), int(binary_mask.shape[1])
    min_area = max(1, int(min_area_px))
    clean_mask = np.where(binary_mask > 0, 255, 0).astype(np.uint8)

    if not np.any(clean_mask):
        return _empty_result(
            available=True,
            min_area_px=min_area,
            activation_threshold=activation_threshold,
            image_width=width,
            image_height=height,
            binary_mask_url=_encode_png_data_url(clean_mask, is_rgb=False),
            note=(
                "No foreground region exceeded the activation threshold. "
                + INSTANCE_LIMITATION_NOTE
            ),
        )

    if base_rgb is not None:
        if base_rgb.ndim != 3 or base_rgb.shape[2] != 3:
            return _empty_result(
                available=False,
                min_area_px=min_area,
                activation_threshold=activation_threshold,
                error=f"Invalid base image dimensions: {base_rgb.shape}.",
            )
        if base_rgb.shape[0] != height or base_rgb.shape[1] != width:
            canvas_rgb = cv2.resize(base_rgb, (width, height), interpolation=cv2.INTER_AREA)
        else:
            canvas_rgb = base_rgb.copy()
        canvas_rgb = np.clip(canvas_rgb, 0, 255).astype(np.uint8)
    else:
        canvas_rgb = np.zeros((height, width, 3), dtype=np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        clean_mask, connectivity=8
    )

    total_pixels = float(height * width)
    regions: list[dict[str, Any]] = []
    color_mask = np.zeros((height, width, 3), dtype=np.uint8)
    fg_mask = np.zeros((height, width), dtype=bool)
    contour_specs: list[tuple[int, np.ndarray, tuple[int, int, int], float, float]] = []

    region_counter = 0
    for label_id in range(1, num_labels):
        area_px = int(stats[label_id, cv2.CC_STAT_AREA])
        if area_px < min_area:
            continue

        region_counter += 1
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[label_id][0])
        cy = float(centroids[label_id][1])

        component_mask = np.where(labels == label_id, 255, 0).astype(np.uint8)
        color = _INSTANCE_PALETTE_RGB[(region_counter - 1) % len(_INSTANCE_PALETTE_RGB)]

        component_bool = labels == label_id
        color_mask[component_bool] = color
        fg_mask |= component_bool
        contour_specs.append((region_counter, component_mask, color, cx, cy))

        morphology = analyze_region_morphology(
            component_mask=component_mask,
            heatmap_array=heatmap_array,
            base_rgb=canvas_rgb if base_rgb is not None else None,
            mm_per_pixel=mm_per_pixel,
        )

        regions.append(
            {
                "region_id": region_counter,
                "area_px": area_px,
                "area_ratio": round(area_px / total_pixels, 6),
                "centroid": {"x": round(cx, 2), "y": round(cy, 2)},
                "bounding_box": {"x": x, "y": y, "width": w, "height": h},
                "binary_mask": _encode_png_data_url(component_mask, is_rgb=False),
                "morphology": morphology,
            }
        )

    binary_mask_url = _encode_png_data_url(clean_mask, is_rgb=False)

    if not regions:
        return _empty_result(
            available=True,
            min_area_px=min_area,
            activation_threshold=activation_threshold,
            image_width=width,
            image_height=height,
            binary_mask_url=binary_mask_url,
            note=(
                f"All foreground components were smaller than the minimum area threshold "
                f"({min_area} px) and were filtered as noise. " + INSTANCE_LIMITATION_NOTE
            ),
        )

    alpha = min(max(float(overlay_alpha), 0.15), 0.85)
    overlay_rgb = canvas_rgb.copy()
    blended = cv2.addWeighted(canvas_rgb, 1.0 - alpha, color_mask, alpha, 0)
    overlay_rgb[fg_mask] = blended[fg_mask]

    for region_id, comp_mask, color, cx, cy in contour_specs:
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_rgb, contours, -1, color, thickness=2)
        label_pos = (max(4, min(width - 28, int(round(cx)) - 10)), max(16, min(height - 6, int(round(cy)) + 5)))
        cv2.putText(
            overlay_rgb,
            f"#{region_id}",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay_rgb,
            f"#{region_id}",
            label_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return {
        "available": True,
        "total_regions": len(regions),
        "min_area_px": min_area,
        "activation_threshold": float(activation_threshold),
        "mm_per_pixel": mm_per_pixel,
        "image_width": width,
        "image_height": height,
        "combined_overlay": _encode_png_data_url(overlay_rgb, is_rgb=True),
        "binary_mask": binary_mask_url,
        "regions": regions,
        "note": INSTANCE_LIMITATION_NOTE,
        "error": None,
    }


def extract_instances_from_activation_map(
    *,
    heatmap_array: np.ndarray | None,
    base_rgb: np.ndarray | None = None,
    activation_threshold: float = 0.5,
    min_area_px: int = 80,
    overlay_alpha: float = 0.45,
    mm_per_pixel: float | None = None,
) -> dict[str, Any]:
    """Threshold a [0, 1] spatial activation map and extract connected regions."""
    if heatmap_array is None or not isinstance(heatmap_array, np.ndarray):
        return _empty_result(
            available=False,
            min_area_px=min_area_px,
            activation_threshold=activation_threshold,
            error="Spatial activation map is unavailable for instance segmentation.",
        )

    if heatmap_array.ndim != 2 or heatmap_array.shape[0] <= 0 or heatmap_array.shape[1] <= 0:
        return _empty_result(
            available=False,
            min_area_px=min_area_px,
            activation_threshold=activation_threshold,
            error=f"Invalid activation map dimensions: {getattr(heatmap_array, 'shape', None)}.",
        )

    sanitized = np.nan_to_num(heatmap_array.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    sanitized = np.clip(sanitized, 0.0, 1.0)
    thresh = min(max(float(activation_threshold), 0.05), 0.95)
    binary_mask = np.where(sanitized >= thresh, 255, 0).astype(np.uint8)

    return extract_instances_from_binary_mask(
        binary_mask=binary_mask,
        base_rgb=base_rgb,
        heatmap_array=sanitized,
        min_area_px=min_area_px,
        activation_threshold=thresh,
        overlay_alpha=overlay_alpha,
        mm_per_pixel=mm_per_pixel,
    )
