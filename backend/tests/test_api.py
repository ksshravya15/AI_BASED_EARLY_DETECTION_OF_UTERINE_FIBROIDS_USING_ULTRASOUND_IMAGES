"""Pytest suite for FibroLens AI FastAPI backend (no-auth research dashboard + Grad-CAM)."""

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
from model_service import UNSUITABLE_REJECTION_MESSAGE, model_service


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_fibrolens.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    init_db()

    model_service.suitability_model = None
    model_service.hybrid_model = None
    model_service.suitability_meta.loaded = False
    model_service.hybrid_meta.loaded = False

    with TestClient(backend_main.app) as test_client:
        yield test_client


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color=(110, 110, 110))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_dashboard_stats_start_empty(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["models_loaded"] is False

    stats = client.get("/api/dashboard/stats")
    assert stats.status_code == 200
    assert stats.json()["total_analyses"] == 0
    assert stats.json()["fibroid_count"] == 0
    assert stats.json()["non_fibroid_count"] == 0


def test_performance_endpoint_returns_real_metrics(client: TestClient) -> None:
    res = client.get("/api/model/performance")
    assert res.status_code == 200
    data = res.json()
    assert data["hybrid"]["accuracy"] == 82.26
    assert data["hybrid"]["auc"] == 92.63
    assert data["hybrid"]["confusion_matrix"] == [[68, 18], [4, 34]]
    assert data["suitability"]["test_split_accuracy"] == 100.0


def test_suitability_gate_skips_hybrid_and_gradcam(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.15]], dtype=np.float32)
    hybrid_mock = MagicMock()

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

    res = client.post(
        "/api/analyze",
        files={"file": ("reject.png", _make_png_bytes(), "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is False
    assert body["message"] == UNSUITABLE_REJECTION_MESSAGE
    assert body["gradcam_available"] is False
    hybrid_mock.predict.assert_not_called()


def test_suitable_scan_runs_hybrid_gradcam_and_updates_stats_and_history(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.92]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[0.81]], dtype=np.float32)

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

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="unet_conv_last",
        heatmap_data_url="data:image/png;base64,AAAA",
        overlay_data_url="data:image/png;base64,BBBB",
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        res = client.post(
            "/api/analyze",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is True
    assert body["classification"] == "Fibroid"
    assert body["gradcam_available"] is True
    assert body["gradcam_layer_name"] == "unet_conv_last"

    stats = client.get("/api/dashboard/stats").json()
    assert stats["total_analyses"] == 1
    assert stats["fibroid_count"] == 1

    hist_id = body["analysis"]["id"]
    del_res = client.delete(f"/api/history/{hist_id}")
    assert del_res.status_code == 200


def test_infer_endpoint_returns_prediction_and_gradcam(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.95]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[0.18]], dtype=np.float32)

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

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="unet_conv_last",
        heatmap_data_url="data:image/png;base64,AAAA",
        overlay_data_url="data:image/png;base64,BBBB",
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        res = client.post(
            "/api/infer",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is True
    assert body["classification"] == "Non-Fibroid"
    assert body["gradcam_available"] is True
    assert body["image_thumbnail"].startswith("data:image/jpeg;base64,")
