"""Unit tests for Individual Fibroid Morphological Analysis and Robustness Testing."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from gradcam import GradCamResult
from instance_segmentation import extract_instances_from_binary_mask
from morphological_analysis import analyze_region_morphology
from robustness_testing import (
    apply_brightness_shift,
    apply_contrast_shift,
    apply_gaussian_blur,
    apply_rotation,
    apply_speckle_noise,
    compute_mask_dice_iou,
    inverse_rotate_mask,
    run_robustness_suite,
)


def test_morphology_circle_and_ellipse_metrics() -> None:
    mask = np.zeros((160, 160), dtype=np.uint8)
    # Filled circle of radius 25 at (80, 80)
    yy, xx = np.ogrid[:160, :160]
    circle = ((xx - 80) ** 2 + (yy - 80) ** 2) <= 25 ** 2
    mask[circle] = 255

    rgb = np.full((160, 160, 3), 100, dtype=np.uint8)
    heatmap = np.zeros((160, 160), dtype=np.float32)
    heatmap[circle] = 0.75

    morph = analyze_region_morphology(
        component_mask=mask,
        heatmap_array=heatmap,
        base_rgb=rgb,
    )
    assert morph is not None
    assert 0.85 <= morph["circularity"] <= 1.0
    assert morph["solidity"] >= 0.95
    assert 0.95 <= morph["aspect_ratio"] <= 1.15
    assert morph["shape_descriptor"] == "Round / Oval"
    assert morph["mean_intensity"] == 100.0
    assert morph["peak_activation"] == 0.75
    assert morph["calibrated"] is False
    assert morph["area_mm2"] is None

    morph_cal = analyze_region_morphology(
        component_mask=mask,
        heatmap_array=heatmap,
        base_rgb=rgb,
        mm_per_pixel=0.2,
    )
    assert morph_cal is not None
    assert morph_cal["calibrated"] is True
    assert morph_cal["mm_per_pixel"] == 0.2
    assert morph_cal["area_mm2"] is not None and morph_cal["area_mm2"] > 0
    assert morph_cal["major_axis_mm"] is not None and morph_cal["major_axis_mm"] > 0


def test_morphology_empty_or_invalid_mask_returns_none() -> None:
    assert analyze_region_morphology(component_mask=np.zeros((50, 50), dtype=np.uint8)) is None
    assert analyze_region_morphology(component_mask=np.zeros((50, 50, 3), dtype=np.uint8)) is None


def test_instance_extraction_includes_morphology() -> None:
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[20:50, 20:80] = 255  # 30x60 elongated rectangle
    res = extract_instances_from_binary_mask(binary_mask=mask, min_area_px=80)
    assert res["total_regions"] == 1
    morph = res["regions"][0]["morphology"]
    assert morph is not None
    assert morph["shape_descriptor"] == "Elongated"
    assert morph["aspect_ratio"] > 1.75


def test_perturbation_helpers_and_dice_iou() -> None:
    rgb = np.full((80, 80, 3), 120, dtype=np.uint8)
    assert apply_speckle_noise(rgb).shape == rgb.shape
    assert apply_gaussian_blur(rgb).shape == rgb.shape
    assert apply_brightness_shift(rgb).shape == rgb.shape
    assert apply_contrast_shift(rgb).shape == rgb.shape
    assert apply_rotation(rgb).shape == rgb.shape

    m1 = np.zeros((64, 64), dtype=np.uint8)
    m1[16:48, 16:48] = 1
    m2 = m1.copy()
    dice, iou = compute_mask_dice_iou(m1, m2)
    assert dice == 1.0 and iou == 1.0

    m_empty = np.zeros((64, 64), dtype=np.uint8)
    assert compute_mask_dice_iou(m_empty, m_empty) == (1.0, 1.0)
    assert compute_mask_dice_iou(m1, m_empty) == (0.0, 0.0)

    rot = inverse_rotate_mask(m1, angle_deg=0.0)
    assert np.array_equal(rot, m1)


def test_run_robustness_suite_with_mock_service() -> None:
    service = MagicMock()
    service.models_ready = True
    service.validate_and_decode_image.side_effect = lambda b, fn: Image.open(io.BytesIO(b)).convert("RGB")
    service._passes_ultrasound_domain_check.return_value = (True, None)
    service.preprocess_image.return_value = np.zeros((1, 64, 64, 3), dtype=np.float32)
    service.suitability_model.predict.return_value = np.array([[0.95]], dtype=np.float32)
    service.hybrid_model.predict.return_value = np.array([[0.82]], dtype=np.float32)
    service._extract_binary_score.side_effect = lambda arr, **kw: float(np.asarray(arr).squeeze())

    heatmap = np.zeros((64, 64), dtype=np.float32)
    heatmap[16:48, 16:48] = 0.85
    fake_cam = GradCamResult(
        available=True,
        layer_name="conv2d_9",
        heatmap_data_url="data:image/png;base64,HM",
        overlay_data_url="data:image/png;base64,OV",
        heatmap_array=heatmap,
        display_rgb=np.full((64, 64, 3), 90, dtype=np.uint8),
    )

    img = Image.new("RGB", (64, 64), color=(90, 90, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    with patch("robustness_testing.generate_gradcam", return_value=fake_cam):
        res = run_robustness_suite(service, buf.getvalue(), "scan.png")

    assert res["suitable"] is True
    assert res["baseline"]["classification"] == "Fibroid"
    assert res["baseline"]["region_count"] == 1
    assert len(res["perturbations"]) == 5
    assert res["summary"]["classification_consistency_rate"] == 1.0
    assert res["summary"]["stability_grade"] == "High"
