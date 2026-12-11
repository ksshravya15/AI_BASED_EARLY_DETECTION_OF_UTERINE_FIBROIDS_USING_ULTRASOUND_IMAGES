"""Segmentation Robustness Testing using controlled ultrasound perturbations.

Evaluates the stability of the existing Hybrid U-Net + Swin model's predictions,
Grad-CAM spatial activation maps, and connected-region masks under realistic
ultrasound perturbations (speckle noise, blur, gain/brightness, contrast, and
small probe rotation) using actual model inference.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import settings
from gradcam import GradCamResult, generate_gradcam
from instance_segmentation import extract_instances_from_activation_map


def apply_speckle_noise(rgb: np.ndarray, sigma: float = 0.08, seed: int = 42) -> np.ndarray:
    """Apply multiplicative ultrasound speckle noise."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=rgb.shape).astype(np.float32)
    noisy = rgb.astype(np.float32) * (1.0 + noise)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_gaussian_blur(rgb: np.ndarray, ksize: int = 5, sigma: float = 1.1) -> np.ndarray:
    """Apply mild Gaussian blur simulating probe defocus."""
    return cv2.GaussianBlur(rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def apply_brightness_shift(rgb: np.ndarray, delta: float = 20.0) -> np.ndarray:
    """Shift image brightness simulating ultrasound gain/TGC adjustment."""
    shifted = rgb.astype(np.float32) + delta
    return np.clip(shifted, 0, 255).astype(np.uint8)


def apply_contrast_shift(rgb: np.ndarray, alpha: float = 1.2, beta: float = -15.0) -> np.ndarray:
    """Adjust dynamic range / contrast."""
    adjusted = rgb.astype(np.float32) * alpha + beta
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def apply_rotation(rgb: np.ndarray, angle_deg: float = 5.0) -> np.ndarray:
    """Rotate image around its center using reflection padding."""
    h, w = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(rgb, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def inverse_rotate_mask(mask: np.ndarray, angle_deg: float = 5.0) -> np.ndarray:
    """Rotate a binary mask back by -angle_deg for aligned Dice/IoU comparison."""
    h, w = mask.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -angle_deg, 1.0)
    rotated = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return (rotated > 0).astype(np.uint8)


def compute_mask_dice_iou(mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> tuple[float, float]:
    """Compute Dice coefficient and IoU between two 2D binary masks."""
    if mask_a is None or mask_b is None:
        return 0.0, 0.0
    if mask_a.shape != mask_b.shape:
        mask_b = cv2.resize(
            mask_b.astype(np.uint8),
            (mask_a.shape[1], mask_a.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    a = mask_a > 0
    b = mask_b > 0
    sum_a = int(np.count_nonzero(a))
    sum_b = int(np.count_nonzero(b))

    if sum_a == 0 and sum_b == 0:
        return 1.0, 1.0
    if sum_a == 0 or sum_b == 0:
        return 0.0, 0.0

    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    dice = (2.0 * intersection) / float(sum_a + sum_b)
    iou = intersection / float(union) if union > 0 else 0.0
    return round(dice, 4), round(iou, 4)


def _binarize_heatmap(heatmap_array: np.ndarray | None, threshold: float) -> np.ndarray | None:
    if heatmap_array is None or not isinstance(heatmap_array, np.ndarray) or heatmap_array.ndim != 2:
        return None
    sanitized = np.nan_to_num(heatmap_array.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(sanitized, 0.0, 1.0) >= threshold).astype(np.uint8)


def _run_single_hybrid_pass(service: Any, image: Image.Image) -> dict[str, Any]:
    tensor = service.preprocess_image(image, service.hybrid_meta)
    pred = service.hybrid_model.predict(tensor, verbose=0)
    score = service._extract_binary_score(
        pred,
        positive_index=settings.HYBRID_FIBROID_CLASS_INDEX,
        invert_sigmoid=settings.HYBRID_INVERT_BINARY_LABEL,
    )
    is_fibroid = score >= settings.HYBRID_THRESHOLD
    classification = "Fibroid" if is_fibroid else "Non-Fibroid"

    gradcam_res: GradCamResult = generate_gradcam(
        model=service.hybrid_model,
        preprocessed_tensor=tensor,
        original_image=image,
        configured_layer_name=settings.GRADCAM_LAYER_NAME,
        positive_class_index=settings.HYBRID_FIBROID_CLASS_INDEX,
        alpha=settings.GRADCAM_OVERLAY_ALPHA,
    )

    binary_mask = (
        _binarize_heatmap(gradcam_res.heatmap_array, settings.INSTANCE_ACTIVATION_THRESHOLD)
        if gradcam_res.available
        else None
    )

    if is_fibroid and gradcam_res.available and gradcam_res.heatmap_array is not None:
        inst = extract_instances_from_activation_map(
            heatmap_array=gradcam_res.heatmap_array,
            base_rgb=gradcam_res.display_rgb,
            activation_threshold=settings.INSTANCE_ACTIVATION_THRESHOLD,
            min_area_px=settings.INSTANCE_MIN_AREA_PX,
            overlay_alpha=settings.INSTANCE_OVERLAY_ALPHA,
        )
    else:
        inst = {
            "available": False,
            "total_regions": 0,
            "combined_overlay": None,
        }

    return {
        "model_score": round(float(score), 6),
        "classification": classification,
        "gradcam_available": gradcam_res.available,
        "gradcam_overlay": gradcam_res.overlay_data_url,
        "binary_mask": binary_mask,
        "region_count": int(inst.get("total_regions", 0)),
        "instance_overlay": inst.get("combined_overlay"),
    }


def run_robustness_suite(service: Any, file_bytes: bytes, filename: str) -> dict[str, Any]:
    """Run actual model inference across baseline and 5 ultrasound perturbations."""
    if not service.models_ready:
        raise RuntimeError("Trained Keras models are not loaded on the backend.")

    image = service.validate_and_decode_image(file_bytes, filename)

    # Stage 1 suitability gate
    domain_ok, domain_reason = service._passes_ultrasound_domain_check(image)
    suit_tensor = service.preprocess_image(image, service.suitability_meta)
    suit_pred = service.suitability_model.predict(suit_tensor, verbose=0)
    suitability_score = service._extract_binary_score(
        suit_pred,
        positive_index=settings.SUITABILITY_POSITIVE_CLASS_INDEX,
    )
    if not (domain_ok and suitability_score >= settings.SUITABILITY_THRESHOLD):
        return {
            "suitable": False,
            "message": "Please upload an appropriate uterine ultrasound image.",
            "suitability_score": round(suitability_score if domain_ok else min(suitability_score, 0.05), 6),
            "baseline": None,
            "perturbations": [],
            "summary": None,
            "note": domain_reason or "Image failed ultrasound suitability verification.",
        }

    base_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    baseline = _run_single_hybrid_pass(service, image)
    base_mask = baseline["binary_mask"]

    perturbation_specs = [
        ("speckle_noise", "Speckle Noise (sigma=0.08)", apply_speckle_noise(base_rgb, sigma=0.08), 0.0),
        ("gaussian_blur", "Gaussian Blur (5x5, sigma=1.1)", apply_gaussian_blur(base_rgb, ksize=5, sigma=1.1), 0.0),
        ("brightness_shift", "Brightness Shift (+20)", apply_brightness_shift(base_rgb, delta=20.0), 0.0),
        ("contrast_shift", "Contrast Shift (alpha=1.20)", apply_contrast_shift(base_rgb, alpha=1.20, beta=-15.0), 0.0),
        ("slight_rotation", "Probe Rotation (+5 deg)", apply_rotation(base_rgb, angle_deg=5.0), 5.0),
    ]

    results: list[dict[str, Any]] = []
    for key, label, pert_rgb, rot_deg in perturbation_specs:
        pert_img = Image.fromarray(pert_rgb, mode="RGB")
        pert_out = _run_single_hybrid_pass(service, pert_img)

        pert_mask = pert_out["binary_mask"]
        if pert_mask is not None and rot_deg != 0.0:
            pert_mask = inverse_rotate_mask(pert_mask, angle_deg=rot_deg)

        dice, iou = compute_mask_dice_iou(base_mask, pert_mask)
        score_delta = round(pert_out["model_score"] - baseline["model_score"], 6)
        consistent = pert_out["classification"] == baseline["classification"]

        results.append(
            {
                "key": key,
                "label": label,
                "model_score": pert_out["model_score"],
                "score_delta": score_delta,
                "classification": pert_out["classification"],
                "classification_consistent": consistent,
                "region_count": pert_out["region_count"],
                "region_count_delta": pert_out["region_count"] - baseline["region_count"],
                "mask_dice": dice,
                "mask_iou": iou,
                "overlay": pert_out["instance_overlay"] or pert_out["gradcam_overlay"],
            }
        )

    consistency_rate = sum(1 for r in results if r["classification_consistent"]) / float(len(results))
    mean_abs_delta = sum(abs(r["score_delta"]) for r in results) / float(len(results))
    mean_dice = sum(r["mask_dice"] for r in results) / float(len(results))
    mean_iou = sum(r["mask_iou"] for r in results) / float(len(results))

    if consistency_rate >= 0.8 and mean_dice >= 0.75:
        grade = "High"
    elif consistency_rate >= 0.6 and mean_dice >= 0.50:
        grade = "Moderate"
    else:
        grade = "Low"

    return {
        "suitable": True,
        "message": "Robustness testing completed across 5 ultrasound perturbations.",
        "suitability_score": round(suitability_score, 6),
        "baseline": {
            "model_score": baseline["model_score"],
            "classification": baseline["classification"],
            "region_count": baseline["region_count"],
            "overlay": baseline["instance_overlay"] or baseline["gradcam_overlay"],
        },
        "perturbations": results,
        "summary": {
            "total_perturbations": len(results),
            "classification_consistency_rate": round(consistency_rate, 4),
            "mean_abs_score_delta": round(mean_abs_delta, 6),
            "mean_mask_dice": round(mean_dice, 4),
            "mean_mask_iou": round(mean_iou, 4),
            "stability_grade": grade,
        },
        "note": (
            "All perturbation runs executed live inference on Hybrid_UNet_Swin_Final.keras "
            "and compared thresholded Grad-CAM activation masks against the unperturbed baseline."
        ),
    }
