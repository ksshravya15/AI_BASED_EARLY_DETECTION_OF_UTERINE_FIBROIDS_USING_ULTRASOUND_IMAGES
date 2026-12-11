"""TensorFlow/Keras model loading, inspection, preprocessing, inference, and Grad-CAM service."""

from __future__ import annotations

import base64
import io
import json
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from config import BASE_DIR, settings
from custom_layers import get_custom_objects
from gradcam import GradCamResult, generate_gradcam, select_unet_conv_layer
from instance_segmentation import (
    INSTANCE_LIMITATION_NOTE,
    extract_instances_from_activation_map,
)

logger = logging.getLogger("fibrolens.models")

UNSUITABLE_REJECTION_MESSAGE = "Please upload an appropriate uterine ultrasound image."
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}


@dataclass
class ModelMetadata:
    path: Path
    loaded: bool = False
    input_height: int | None = None
    input_width: int | None = None
    input_channels: int = 3
    input_shape: list[int | None] | None = None
    output_shape: list[int | None] | None = None
    preprocess_mode: str = "rescale_0_1"
    embedded_preprocessing: list[str] | None = None
    gradcam_layer_name: str | None = None
    gradcam_ready: bool = False
    error: str | None = None


def inspect_keras_archive(model_path: Path) -> dict[str, Any]:
    """Read config.json from a .keras zip archive without requiring full deserialization."""
    info: dict[str, Any] = {
        "exists": model_path.exists(),
        "path": str(model_path),
        "custom_classes": [],
        "preprocessing_layers": [],
        "conv2d_layers": [],
        "raw_error": None,
    }
    if not model_path.exists():
        return info

    try:
        with zipfile.ZipFile(model_path, "r") as zf:
            if "config.json" not in zf.namelist():
                info["raw_error"] = "Archive does not contain config.json"
                return info
            config = json.loads(zf.read("config.json").decode("utf-8"))
    except Exception as exc:  # pragma: no cover
        info["raw_error"] = str(exc)
        return info

    custom_classes: set[str] = set()
    prep_layers: list[str] = []
    conv_layers: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            cls_name = node.get("class_name")
            module = node.get("module", "")
            cfg = node.get("config", {}) if isinstance(node.get("config"), dict) else {}
            if cls_name:
                if cls_name in {"Rescaling", "Normalization", "CenterCrop", "Resizing", "Lambda"}:
                    prep_layers.append(f"{cls_name}({cfg})")
                if cls_name in {"Conv2D", "SeparableConv2D", "DepthwiseConv2D"} and cfg.get("name"):
                    conv_layers.append(str(cfg.get("name")))
                if module and not module.startswith("keras.") and not module.startswith("tf_keras."):
                    custom_classes.add(f"{module}.{cls_name}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(config)
    info["custom_classes"] = sorted(custom_classes)
    info["preprocessing_layers"] = prep_layers
    info["conv2d_layers"] = conv_layers
    return info


class FibroLensModelService:
    """Singleton service managing both trained Keras models and Grad-CAM."""

    def __init__(self) -> None:
        self.suitability_model: Any = None
        self.hybrid_model: Any = None
        self.suitability_meta = ModelMetadata(path=settings.SUITABILITY_MODEL_PATH)
        self.hybrid_meta = ModelMetadata(path=settings.HYBRID_MODEL_PATH)

    @property
    def models_ready(self) -> bool:
        return bool(self.suitability_meta.loaded and self.hybrid_meta.loaded)

    @staticmethod
    def _resolve_existing_model_path(configured_path: Path, keyword: str) -> Path:
        if configured_path.exists():
            return configured_path

        search_dirs = [
            configured_path.parent,
            BASE_DIR / "deployment_models",
            BASE_DIR.parent / "deployment_models",
        ]
        target_name = configured_path.name.lower()
        target_stem = configured_path.stem.lower()

        for directory in search_dirs:
            if not directory.is_dir():
                continue
            for item in directory.iterdir():
                if not item.is_file():
                    continue
                if item.name.lower() == target_name:
                    return item.resolve()
            for item in directory.iterdir():
                if not item.is_file():
                    continue
                if item.suffix.lower() in {".keras", ".h5"} and (
                    item.stem.lower() == target_stem or keyword in item.stem.lower()
                ):
                    return item.resolve()

        return configured_path

    @staticmethod
    def _load_keras_file(
        *,
        tf: Any,
        model_path: Path,
        custom_objects: dict[str, Any],
    ) -> Any:
        errors: list[str] = []

        # 1) TensorFlow Keras 3 with safe_mode=False (allows Lambda / TFOpLambda)
        try:
            return tf.keras.models.load_model(
                str(model_path),
                custom_objects=custom_objects,
                compile=False,
                safe_mode=False,
            )
        except TypeError:
            # Older TF versions do not accept safe_mode kwarg
            try:
                return tf.keras.models.load_model(
                    str(model_path),
                    custom_objects=custom_objects,
                    compile=False,
                )
            except Exception as exc:
                errors.append(f"tf.keras: {exc}")
        except Exception as exc:
            errors.append(f"tf.keras(safe_mode=False): {exc}")

        # 2) Standalone keras package (if model was saved directly via `import keras`)
        try:
            import keras as standalone_keras

            return standalone_keras.models.load_model(
                str(model_path),
                custom_objects=custom_objects,
                compile=False,
                safe_mode=False,
            )
        except Exception as exc:
            errors.append(f"keras: {exc}")

        # 3) Legacy tf_keras (Keras 2 compatibility for Colab TF <= 2.15 exports)
        try:
            import tf_keras

            return tf_keras.models.load_model(
                str(model_path),
                custom_objects=custom_objects,
                compile=False,
            )
        except Exception as exc:
            errors.append(f"tf_keras: {exc}")

        raise RuntimeError(" | ".join(errors))

    def load_models(self) -> None:
        """Load both .keras models once during application startup."""
        try:
            import tensorflow as tf
        except Exception as exc:  # pragma: no cover
            err = f"TensorFlow runtime unavailable: {exc}"
            self.suitability_meta.error = err
            self.hybrid_meta.error = err
            logger.error(err)
            return

        custom_objects = get_custom_objects()

        suitability_path = self._resolve_existing_model_path(
            settings.SUITABILITY_MODEL_PATH, "suitability"
        )
        hybrid_path = self._resolve_existing_model_path(
            settings.HYBRID_MODEL_PATH, "hybrid"
        )

        self.suitability_model, self.suitability_meta = self._load_single_model(
            tf=tf,
            model_path=suitability_path,
            configured_mode=settings.SUITABILITY_PREPROCESS_MODE,
            custom_objects=custom_objects,
            label="Suitability Checker",
            inspect_gradcam=False,
        )
        self.hybrid_model, self.hybrid_meta = self._load_single_model(
            tf=tf,
            model_path=hybrid_path,
            configured_mode=settings.HYBRID_PREPROCESS_MODE,
            custom_objects=custom_objects,
            label="Hybrid U-Net + Swin Classifier",
            inspect_gradcam=True,
        )

    def _load_single_model(
        self,
        *,
        tf: Any,
        model_path: Path,
        configured_mode: str,
        custom_objects: dict[str, Any],
        label: str,
        inspect_gradcam: bool,
    ) -> tuple[Any, ModelMetadata]:
        meta = ModelMetadata(path=model_path)
        if not model_path.exists():
            meta.error = (
                f"{label} model file not found at {model_path}. "
                "Place your trained .keras file in backend/deployment_models/."
            )
            logger.warning(meta.error)
            return None, meta

        try:
            model = self._load_keras_file(
                tf=tf,
                model_path=model_path,
                custom_objects=custom_objects,
            )

            input_shape = self._extract_shape(model.input_shape)
            output_shape = self._extract_shape(model.output_shape)
            if not input_shape or len(input_shape) < 4:
                raise ValueError(f"Unexpected model input_shape: {model.input_shape}")

            height = int(input_shape[1] or 224)
            width = int(input_shape[2] or 224)
            channels = int(input_shape[3] or 3)

            embedded = self._inspect_preprocessing_layers(model)
            preprocess_mode = self._resolve_preprocess_mode(configured_mode, embedded)

            meta.loaded = True
            meta.input_height = height
            meta.input_width = width
            meta.input_channels = channels
            meta.input_shape = input_shape
            meta.output_shape = output_shape
            meta.embedded_preprocessing = embedded
            meta.preprocess_mode = preprocess_mode

            if inspect_gradcam:
                try:
                    layer, layer_name, err = select_unet_conv_layer(
                        model, settings.GRADCAM_LAYER_NAME
                    )
                    meta.gradcam_layer_name = layer_name
                    meta.gradcam_ready = layer is not None and err is None
                except Exception as grad_exc:
                    logger.warning("Grad-CAM layer inspection warning: %s", grad_exc)
                    meta.gradcam_ready = False

            logger.info(
                "%s loaded from %s | input=%s | output=%s | preprocess=%s | gradcam_layer=%s",
                label,
                model_path.name,
                input_shape,
                output_shape,
                preprocess_mode,
                meta.gradcam_layer_name,
            )
            return model, meta
        except Exception as exc:
            archive_info = inspect_keras_archive(model_path)
            custom_hint = ""
            if archive_info.get("custom_classes"):
                custom_hint = (
                    f" Detected custom classes in archive: {archive_info['custom_classes']}. "
                    "Register any missing classes in backend/custom_layers.py."
                )
            meta.error = f"Failed to load {label}: {exc}.{custom_hint}"
            logger.exception(meta.error)
            return None, meta

    @staticmethod
    def _extract_shape(raw_shape: Any) -> list[int | None] | None:
        if isinstance(raw_shape, list) and raw_shape:
            if isinstance(raw_shape[0], (tuple, list)):
                raw_shape = raw_shape[0]
        if isinstance(raw_shape, (tuple, list)):
            return [int(d) if d is not None else None for d in raw_shape]
        return None

    @staticmethod
    def _inspect_preprocessing_layers(model: Any) -> list[str]:
        found: list[str] = []

        def visit(layer: Any) -> None:
            cls_name = layer.__class__.__name__
            if cls_name in {"Rescaling", "Normalization", "Resizing", "CenterCrop"}:
                cfg = layer.get_config() if hasattr(layer, "get_config") else {}
                found.append(f"{cls_name}({cfg})")
            if hasattr(layer, "layers"):
                for sub in layer.layers:
                    visit(sub)

        visit(model)
        return found

    @staticmethod
    def _resolve_preprocess_mode(configured: str, embedded: list[str]) -> str:
        if configured and configured.lower() != "auto":
            return configured.lower()
        joined = " ".join(embedded)
        if "Rescaling" in joined or "Normalization" in joined:
            return "raw_0_255"
        return "rescale_0_1"

    @staticmethod
    def validate_and_decode_image(file_bytes: bytes, filename: str) -> Image.Image:
        ext = Path(filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError("Unsupported file type. Please upload a JPG, JPEG, or PNG image.")
        if not file_bytes or len(file_bytes) > settings.MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Image must be non-empty and under {settings.MAX_UPLOAD_SIZE_MB} MB."
            )
        try:
            with Image.open(io.BytesIO(file_bytes)) as img:
                if img.format not in ALLOWED_PIL_FORMATS:
                    raise ValueError("Invalid image format. Only JPG, JPEG, and PNG are allowed.")
                img.verify()
            decoded = Image.open(io.BytesIO(file_bytes))
            decoded.load()
            return decoded
        except UnidentifiedImageError as exc:
            raise ValueError("Uploaded file is not a valid readable image.") from exc
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not decode image safely: {exc}") from exc

    @staticmethod
    def preprocess_image(image: Image.Image, meta: ModelMetadata) -> np.ndarray:
        if not meta.input_height or not meta.input_width:
            raise RuntimeError("Model input dimensions are unavailable.")

        target_mode = "L" if meta.input_channels == 1 else "RGB"
        converted = image.convert(target_mode)
        resized = converted.resize(
            (meta.input_width, meta.input_height), Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32)

        if meta.input_channels == 1 and arr.ndim == 2:
            arr = np.expand_dims(arr, axis=-1)

        mode = meta.preprocess_mode
        if mode == "raw_0_255":
            pass
        elif mode == "rescale_0_1":
            arr = arr / 255.0
        elif mode in {"rescale_neg1_1", "imagenet_tf"}:
            arr = (arr / 127.5) - 1.0
        elif mode == "imagenet_caffe":
            if arr.shape[-1] == 3:
                arr = arr[..., ::-1]
                mean = np.array([103.939, 116.779, 123.68], dtype=np.float32)
                arr = arr - mean
        else:
            arr = arr / 255.0

        return np.expand_dims(arr, axis=0)

    @staticmethod
    def create_thumbnail_data_url(image: Image.Image, max_size: int = 320) -> str:
        thumb = image.convert("RGB")
        thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=82)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"

    @staticmethod
    def _extract_binary_score(
        raw_output: np.ndarray,
        positive_index: int = 1,
        invert_sigmoid: bool = False,
    ) -> float:
        flat = np.asarray(raw_output, dtype=np.float64).squeeze()

        if flat.ndim == 0:
            score = float(flat)
            if score < 0.0 or score > 1.0:
                score = float(1.0 / (1.0 + np.exp(-score)))
            return float(1.0 - score) if invert_sigmoid else score

        if flat.ndim == 1 and flat.shape[0] == 1:
            score = float(flat[0])
            if score < 0.0 or score > 1.0:
                score = float(1.0 / (1.0 + np.exp(-score)))
            return float(1.0 - score) if invert_sigmoid else score

        if flat.ndim == 1 and flat.shape[0] >= 2:
            probs = flat
            if np.any(probs < 0.0) or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
                exp = np.exp(probs - np.max(probs))
                probs = exp / np.sum(exp)
            idx = min(max(positive_index, 0), probs.shape[0] - 1)
            return float(probs[idx])

        raise ValueError(f"Unsupported binary model output shape: {raw_output.shape}")

    @staticmethod
    def _passes_ultrasound_domain_check(image: Image.Image) -> tuple[bool, str | None]:
        """Screen out obvious non-ultrasound images (e.g. full-color photos or bright documents)."""
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        chroma = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
        mean_chroma = float(np.mean(chroma))
        colorful_fraction = float(np.mean(chroma > 25.0))

        # Uterine B-mode ultrasounds are grayscale (even with small Doppler/caliper overlays).
        if colorful_fraction > 0.30 and mean_chroma > 15.0:
            return (
                False,
                "The uploaded image contains widespread full-color content inconsistent with a uterine ultrasound scan.",
            )

        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if float(np.mean(luma)) > 205.0:
            return (
                False,
                "The uploaded image is overly bright and does not match the dark-field characteristics of a uterine ultrasound scan.",
            )

        return True, None

    def analyze_image(
        self,
        file_bytes: bytes,
        filename: str,
        mm_per_pixel: float | None = None,
    ) -> dict[str, Any]:
        """Run strict two-stage pipeline: Suitability -> Hybrid Classifier -> Grad-CAM."""
        if not self.models_ready:
            missing = []
            if not self.suitability_meta.loaded:
                missing.append(self.suitability_meta.error or "Suitability model not loaded")
            if not self.hybrid_meta.loaded:
                missing.append(self.hybrid_meta.error or "Hybrid model not loaded")
            raise RuntimeError(" | ".join(missing))

        image = self.validate_and_decode_image(file_bytes, filename)
        thumbnail_data_url = (
            self.create_thumbnail_data_url(image)
            if settings.STORE_HISTORY_THUMBNAIL
            else None
        )

        # Stage 1: Ultrasound Suitability Checker
        domain_ok, domain_reason = self._passes_ultrasound_domain_check(image)
        suit_tensor = self.preprocess_image(image, self.suitability_meta)
        suit_pred = self.suitability_model.predict(suit_tensor, verbose=0)
        suitability_score = self._extract_binary_score(
            suit_pred,
            positive_index=settings.SUITABILITY_POSITIVE_CLASS_INDEX,
        )
        is_suitable = domain_ok and (suitability_score >= settings.SUITABILITY_THRESHOLD)

        if not is_suitable:
            effective_score = suitability_score if domain_ok else min(suitability_score, 0.05)
            return {
                "suitable": False,
                "message": UNSUITABLE_REJECTION_MESSAGE,
                "suitability_score": round(effective_score, 6),
                "classification": None,
                "model_score": None,
                "gradcam_heatmap": None,
                "gradcam_overlay": None,
                "gradcam_layer_name": None,
                "gradcam_available": False,
                "gradcam_error": None,
                "instance_segmentation": None,
                "explanation": domain_reason
                or (
                    "The ultrasound suitability screening model determined that the uploaded "
                    "image does not meet the characteristics of an appropriate uterine ultrasound "
                    "scan for downstream analysis. The hybrid classification model and Grad-CAM "
                    "pipeline were not executed."
                ),
                "image_thumbnail": thumbnail_data_url,
                "suitability_model_version": self.suitability_meta.path.name,
                "hybrid_model_version": None,
            }

        # Stage 2: Hybrid U-Net + Swin-inspired Classifier
        hybrid_tensor = self.preprocess_image(image, self.hybrid_meta)
        hybrid_pred = self.hybrid_model.predict(hybrid_tensor, verbose=0)
        model_score = self._extract_binary_score(
            hybrid_pred,
            positive_index=settings.HYBRID_FIBROID_CLASS_INDEX,
            invert_sigmoid=settings.HYBRID_INVERT_BINARY_LABEL,
        )
        is_fibroid = model_score >= settings.HYBRID_THRESHOLD
        classification = "Fibroid" if is_fibroid else "Non-Fibroid"

        # Stage 3: Grad-CAM Explainable AI on U-Net convolutional layer
        gradcam_res: GradCamResult = generate_gradcam(
            model=self.hybrid_model,
            preprocessed_tensor=hybrid_tensor,
            original_image=image,
            configured_layer_name=settings.GRADCAM_LAYER_NAME,
            positive_class_index=settings.HYBRID_FIBROID_CLASS_INDEX,
            alpha=settings.GRADCAM_OVERLAY_ALPHA,
        )

        # Stage 4: Multi-Fibroid Instance Segmentation (non-invasive post-processing of Grad-CAM map)
        if not is_fibroid:
            instance_seg = {
                "available": True,
                "total_regions": 0,
                "min_area_px": settings.INSTANCE_MIN_AREA_PX,
                "activation_threshold": settings.INSTANCE_ACTIVATION_THRESHOLD,
                "image_width": None,
                "image_height": None,
                "combined_overlay": None,
                "binary_mask": None,
                "regions": [],
                "note": (
                    "Classification output was Non-Fibroid; no fibroid ROI regions were extracted. "
                    + INSTANCE_LIMITATION_NOTE
                ),
                "error": None,
            }
        elif gradcam_res.available and gradcam_res.heatmap_array is not None:
            instance_seg = extract_instances_from_activation_map(
                heatmap_array=gradcam_res.heatmap_array,
                base_rgb=gradcam_res.display_rgb,
                activation_threshold=settings.INSTANCE_ACTIVATION_THRESHOLD,
                min_area_px=settings.INSTANCE_MIN_AREA_PX,
                overlay_alpha=settings.INSTANCE_OVERLAY_ALPHA,
                mm_per_pixel=mm_per_pixel,
            )
        else:
            instance_seg = {
                "available": False,
                "total_regions": 0,
                "min_area_px": settings.INSTANCE_MIN_AREA_PX,
                "activation_threshold": settings.INSTANCE_ACTIVATION_THRESHOLD,
                "image_width": None,
                "image_height": None,
                "combined_overlay": None,
                "binary_mask": None,
                "regions": [],
                "note": INSTANCE_LIMITATION_NOTE,
                "error": gradcam_res.error or "Spatial activation map unavailable for instance extraction.",
            }

        explanation = (
            f"The uploaded image passed ultrasound suitability verification and was evaluated by "
            f"{self.hybrid_meta.path.name}. The raw sigmoid output score ({model_score:.4f}) "
            f"{'met or exceeded' if is_fibroid else 'remained below'} the configured decision "
            f"threshold ({settings.HYBRID_THRESHOLD:.2f}), resulting in a {classification} output "
            f"label. This value is a raw research model score rather than a clinically calibrated "
            f"probability or medical diagnosis."
        )

        return {
            "suitable": True,
            "message": "Analysis completed successfully.",
            "suitability_score": round(suitability_score, 6),
            "classification": classification,
            "model_score": round(model_score, 6),
            "gradcam_heatmap": gradcam_res.heatmap_data_url,
            "gradcam_overlay": gradcam_res.overlay_data_url,
            "gradcam_layer_name": gradcam_res.layer_name,
            "gradcam_available": gradcam_res.available,
            "gradcam_error": gradcam_res.error,
            "instance_segmentation": instance_seg,
            "explanation": explanation,
            "image_thumbnail": thumbnail_data_url,
            "suitability_model_version": self.suitability_meta.path.name,
            "hybrid_model_version": self.hybrid_meta.path.name,
        }

    def health_payload(self) -> dict[str, Any]:
        errors = [e for e in (self.suitability_meta.error, self.hybrid_meta.error) if e]
        return {
            "status": "ok" if self.models_ready else "models_not_loaded",
            "backend": "fastapi",
            "models_loaded": self.models_ready,
            "suitability_model_loaded": self.suitability_meta.loaded,
            "hybrid_model_loaded": self.hybrid_meta.loaded,
            "suitability_model_path": str(self.suitability_meta.path),
            "hybrid_model_path": str(self.hybrid_meta.path),
            "suitability_input_shape": self.suitability_meta.input_shape,
            "hybrid_input_shape": self.hybrid_meta.input_shape,
            "suitability_preprocess_mode": self.suitability_meta.preprocess_mode
            if self.suitability_meta.loaded
            else None,
            "hybrid_preprocess_mode": self.hybrid_meta.preprocess_mode
            if self.hybrid_meta.loaded
            else None,
            "gradcam_layer_name": self.hybrid_meta.gradcam_layer_name,
            "gradcam_ready": self.hybrid_meta.gradcam_ready,
            "error": " | ".join(errors) if errors else None,
        }


model_service = FibroLensModelService()