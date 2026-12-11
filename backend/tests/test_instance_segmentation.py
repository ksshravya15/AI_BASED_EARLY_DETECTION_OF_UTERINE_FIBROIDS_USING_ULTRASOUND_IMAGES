"""Unit and API integration tests for Multi-Fibroid Instance Segmentation."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main as backend_main
from config import settings
from database import init_db
from gradcam import GradCamResult
from instance_segmentation import (
    extract_instances_from_activation_map,
    extract_instances_from_binary_mask,
)
from model_service import model_service


def test_multiple_regions_and_noise_filtering() -> None:
    mask = np.zeros((120, 160), dtype=np.uint8)
    # Region 1: 20x20 = 400 px
    mask[10:30, 15:35] = 255
    # Region 2: 30x20 = 600 px
    mask[70:100, 90:110] = 255
    # Small noise: 3x3 = 9 px (below min_area_px=80)
    mask[5:8, 130:133] = 255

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


def test_api_analyze_preserves_gradcam_and_returns_instances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "DATABASE_PATH", tmp_path / "test_inst.db")
    init_db()

    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.94]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[0.86]], dtype=np.float32)

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    heatmap = np.zeros((100, 100), dtype=np.float32)
    heatmap[10:30, 10:30] = 0.9
    heatmap[60:85, 55:80] = 0.85
    display_rgb = np.full((100, 100, 3), 90, dtype=np.uint8)

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="conv2d_9",
        heatmap_data_url="data:image/png;base64,HEATMAP",
        overlay_data_url="data:image/png;base64,OVERLAY",
        heatmap_array=heatmap,
        display_rgb=display_rgb,
    )

    img = Image.new("RGB", (100, 100), color=(90, 90, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    with TestClient(backend_main.app) as client:
        with patch("model_service.generate_gradcam", return_value=fake_gradcam):
            res = client.post(
                "/api/analyze",
                files={"file": ("multi.png", buf.getvalue(), "image/png")},
            )

    assert res.status_code == 200
    body = res.json()
    assert body["classification"] == "Fibroid"
    assert body["gradcam_heatmap"] == "data:image/png;base64,HEATMAP"
    assert body["gradcam_overlay"] == "data:image/png;base64,OVERLAY"

    inst = body["instance_segmentation"]
    assert inst["available"] is True
    assert inst["total_regions"] == 2
    assert len(inst["regions"]) == 2
    assert body["analysis"]["instance_segmentation"]["total_regions"] == 2
