"""CLI utility to inspect saved .keras models, preprocessing layers, and candidate Grad-CAM Conv2D layers.

Run from backend/:
    python inspect_models.py
"""

from __future__ import annotations

import json
from config import settings
from gradcam import list_candidate_conv_layers
from model_service import FibroLensModelService, inspect_keras_archive


def main() -> None:
    print("=" * 72)
    print("FibroLens AI — Saved Keras Model & Grad-CAM Layer Inspector")
    print("=" * 72)

    for label, path in [
        ("Ultrasound Suitability Checker", settings.SUITABILITY_MODEL_PATH),
        ("Hybrid U-Net + Swin Classifier", settings.HYBRID_MODEL_PATH),
    ]:
        print(f"\n[{label}]")
        print(f"Path: {path}")
        archive = inspect_keras_archive(path)
        print(json.dumps(archive, indent=2))

    print("\nAttempting live TensorFlow/Keras model load...")
    service = FibroLensModelService()
    service.load_models()
    print("\nHealth Summary:")
    print(json.dumps(service.health_payload(), indent=2))

    if service.hybrid_model is not None:
        print("\nCandidate U-Net Conv2D Layers for Grad-CAM:")
        candidates = list_candidate_conv_layers(service.hybrid_model)
        for item in candidates:
            print(
                f"  - {item['path']} | type={item['type']} | shape={item['output_shape']} | "
                f"attention_branch={item['in_attention_branch']}"
            )


if __name__ == "__main__":
    main()
