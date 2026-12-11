"""Verify that both supplied .keras models deserialize and run a forward pass.

Run from the project root after setup:
    backend/.venv/Scripts/python.exe backend/verify_models.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from config import settings
from model_service import FibroLensModelService


def main() -> int:
    service = FibroLensModelService()
    service.load_models()

    report = service.health_payload()
    print(json.dumps(report, indent=2))

    if not service.models_ready:
        print("\nMODEL LOAD FAILED. Read the error field above.")
        return 1

    checks = [
        ("Suitability", service.suitability_model, service.suitability_meta),
        ("Hybrid", service.hybrid_model, service.hybrid_meta),
    ]
    for label, model, meta in checks:
        shape = (1, meta.input_height, meta.input_width, meta.input_channels)
        sample = np.zeros(shape, dtype=np.float32)
        try:
            output = model.predict(sample, verbose=0)
            print(
                f"{label}: LOAD OK | input={shape} | "
                f"output_shape={np.asarray(output).shape}"
            )
        except Exception as exc:
            print(f"{label}: FORWARD PASS FAILED: {type(exc).__name__}: {exc}")
            return 2

    print("\nSUCCESS: both trained models loaded and completed a test forward pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
