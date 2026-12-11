"""Unit tests for Multi-Fibroid Instance Segmentation (OpenCV + NumPy)."""

from __future__ import annotations

import numpy as np

from instance_segmentation import (
    extract_instances_from_activation_map,
    extract_instances_from_binary_mask,
)


def test_multiple_regions_and_noise_filtering() -> None:
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[10:30, 15:35] = 255
    mask[70:100, 90:110] = 255
    mask[5:8, 130:133] = 255  # 9 px noise (< 80 px)

    base_rgb = np.full((120, 160, 3), 80, dtype=np.uint8)
    res = extract_instances_from_binary_mask(
        binary_mask=mask,
        base_rgb=base_rgb,
        min_area_px=80,
    )

    assert res["available"] is True
    assert res["total_regions"] == 2
    assert res["binary_mask"].startswith("data:image/png;base64,")
    assert res["combined_overlay"].startswith("data:image/png;base64,")

    r1, r2 = res["regions"]
    assert r1["region_id"] == 1
    assert r1["area_px"] == 400
    assert r1["bounding_box"] == {"x": 15, "y": 10, "width": 20, "height": 20}
    assert r1["binary_mask"].startswith("data:image/png;base64,")

    assert r2["region_id"] == 2
    assert r2["area_px"] == 600
    assert r2["bounding_box"] == {"x": 90, "y": 70, "width": 20, "height": 30}
    assert r2["binary_mask"].startswith("data:image/png;base64,")


def test_empty_mask_returns_zero_regions() -> None:
    empty_mask = np.zeros((100, 100), dtype=np.uint8)
    res = extract_instances_from_binary_mask(binary_mask=empty_mask, min_area_px=50)

    assert res["available"] is True
    assert res["total_regions"] == 0
    assert res["regions"] == []
    assert res["combined_overlay"] is None


def test_invalid_dimensions_handled_safely() -> None:
    bad_mask = np.zeros((10, 10, 3), dtype=np.uint8)
    res = extract_instances_from_binary_mask(binary_mask=bad_mask)
    assert res["available"] is False
    assert res["total_regions"] == 0
    assert res["error"] is not None

    res_none = extract_instances_from_activation_map(heatmap_array=None)
    assert res_none["available"] is False
    assert res_none["total_regions"] == 0
