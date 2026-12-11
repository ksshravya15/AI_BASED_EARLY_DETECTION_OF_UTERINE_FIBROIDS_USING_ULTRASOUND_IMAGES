"""Grad-CAM explainable AI module using TensorFlow GradientTape and OpenCV.

Inspects the loaded Hybrid U-Net + Swin-inspired model to select a convolutional layer
from the U-Net branch, computes gradients of the final classification score with respect
to those spatial feature maps, and generates both a colormap heatmap and an overlay.

Never modifies original model weights or architecture, and never fabricates a heatmap
when a suitable convolutional layer cannot be accessed.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class GradCamResult:
    available: bool
    layer_name: str | None = None
    heatmap_data_url: str | None = None
    overlay_data_url: str | None = None
    error: str | None = None
    heatmap_array: np.ndarray | None = None
    display_rgb: np.ndarray | None = None


def _get_layer_output_shape(layer: Any) -> tuple[int | None, ...] | None:
    """Return a layer's output shape tuple across Keras 2 and Keras 3."""
    out_shape = getattr(layer, "output_shape", None)
    if out_shape is None and hasattr(layer, "output"):
        out_tensor = getattr(layer, "output", None)
        shape_obj = getattr(out_tensor, "shape", None)
        if shape_obj is not None:
            out_shape = tuple(shape_obj)
    if isinstance(out_shape, list) and out_shape:
        out_shape = out_shape[0]
    if isinstance(out_shape, tuple):
        return out_shape
    return None


def list_candidate_conv_layers(model: Any) -> list[dict[str, Any]]:
    """Recursively list 4D convolutional layers suitable for Grad-CAM inspection."""
    candidates: list[dict[str, Any]] = []
    conv_types = {"Conv2D", "SeparableConv2D", "DepthwiseConv2D"}

    def visit(
        layer: Any,
        prefix: str = "",
        in_attention_branch: bool = False,
        top_submodel: Any | None = None,
    ) -> None:
        cls_name = layer.__class__.__name__
        full_name = f"{prefix}/{layer.name}" if prefix else layer.name
        is_attn = in_attention_branch or (
            layer is not model
            and any(
                token in cls_name.lower() or token in layer.name.lower()
                for token in ("swin", "windowattention", "attention", "patchembed", "patchmerging")
            )
        )

        if cls_name in conv_types:
            out_shape = _get_layer_output_shape(layer)
            if isinstance(out_shape, tuple) and len(out_shape) == 4:
                h, w = out_shape[1], out_shape[2]
                if (h is None or h >= 4) and (w is None or w >= 4):
                    candidates.append(
                        {
                            "layer": layer,
                            "name": layer.name,
                            "path": full_name,
                            "type": cls_name,
                            "output_shape": [int(d) if d is not None else None for d in out_shape],
                            "in_attention_branch": is_attn,
                            "nested": bool(prefix),
                            "top_submodel": top_submodel,
                        }
                    )

        if hasattr(layer, "layers"):
            for sub in layer.layers:
                next_top = top_submodel
                if layer is not model and next_top is None:
                    next_top = layer
                elif layer is model and hasattr(sub, "layers"):
                    next_top = sub
                visit(sub, full_name, is_attn, next_top)

    visit(model)
    return candidates


def select_unet_conv_layer(model: Any, configured_name: str = "auto") -> tuple[Any | None, str | None, str | None]:
    """Select the target U-Net convolutional layer without mutating the model."""
    candidates = list_candidate_conv_layers(model)
    if not candidates:
        return (
            None,
            None,
            "No 4D convolutional (Conv2D) layers with spatial resolution >= 4x4 were found in the Hybrid model.",
        )

    if configured_name and configured_name.lower() != "auto":
        for item in candidates:
            if item["name"] == configured_name or item["path"] == configured_name:
                return item["layer"], item["name"], None
        return (
            None,
            None,
            f"Configured GRADCAM_LAYER_NAME '{configured_name}' was not found among candidate Conv2D layers.",
        )

    # Prefer top-level (directly reachable in Functional graph) U-Net non-attention Conv2D layers.
    top_unet = [c for c in candidates if not c["nested"] and not c["in_attention_branch"]]
    if top_unet:
        chosen = top_unet[-1]
        return chosen["layer"], chosen["name"], None

    any_unet = [c for c in candidates if not c["in_attention_branch"]]
    if any_unet:
        chosen = any_unet[-1]
        return chosen["layer"], chosen["name"], None

    chosen = candidates[-1]
    return chosen["layer"], chosen["name"], None


def _encode_rgb_png_data_url(rgb_array: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("OpenCV failed to encode PNG output.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _find_top_submodel(model: Any, target_layer: Any) -> Any | None:
    """Return the direct child submodel of `model` that contains `target_layer`, if any."""
    for item in list_candidate_conv_layers(model):
        if item["layer"] is target_layer:
            return item.get("top_submodel")
    return None


_FORWARD_FN_CACHE: dict[tuple[int, str], Any] = {}


def _build_nested_forward_fn(tf: Any, model: Any, top_submodel: Any, target_layer: Any):
    """Build a callable that returns (conv_outputs, predictions) for nested Functional submodels."""
    sub_grad_model = tf.keras.Model(
        inputs=top_submodel.inputs,
        outputs=[target_layer.output, top_submodel.output],
    )
    model_inputs = model.inputs if isinstance(model.inputs, list) else [model.inputs]
    model_outputs = model.outputs if isinstance(model.outputs, list) else [model.outputs]
    indep_fns: dict[int, Any] = {}

    def _get_indep_fn(layer_obj: Any) -> Any:
        key = id(layer_obj)
        fn = indep_fns.get(key)
        if fn is None:
            fn = tf.function(lambda arg, _l=layer_obj: _l(arg, training=False))
            indep_fns[key] = fn
        return fn

    def forward(input_tensor: Any, tape: Any = None) -> tuple[Any, Any]:
        tensor_map: dict[int, Any] = {id(model_inputs[0]): input_tensor}
        depends_on_target: set[int] = set()
        conv_outputs: Any = None

        for layer in model.layers:
            inbound_nodes = getattr(layer, "_inbound_nodes", None) or []
            if layer.__class__.__name__ == "InputLayer":
                if inbound_nodes and getattr(inbound_nodes[0], "output_tensors", None):
                    for sym_t in inbound_nodes[0].output_tensors:
                        tensor_map[id(sym_t)] = input_tensor
                elif hasattr(layer, "output"):
                    tensor_map[id(layer.output)] = input_tensor
                continue

            if inbound_nodes:
                node = inbound_nodes[0]
                in_tensors = list(getattr(node, "input_tensors", []) or [])
                out_tensors = list(getattr(node, "output_tensors", []) or [])
            else:
                raw_in = layer.input
                in_tensors = raw_in if isinstance(raw_in, list) else [raw_in]
                raw_out = layer.output
                out_tensors = raw_out if isinstance(raw_out, list) else [raw_out]

            resolved_in = [tensor_map[id(t)] for t in in_tensors]
            call_arg = resolved_in[0] if len(resolved_in) == 1 else resolved_in
            is_dependent = (layer is top_submodel) or any(id(t) in depends_on_target for t in in_tensors)

            if layer is top_submodel:
                conv_outputs, out_val = sub_grad_model(call_arg, training=False)
            elif tape is not None and not is_dependent:
                with tape.stop_recording():
                    out_val = _get_indep_fn(layer)(call_arg)
            else:
                out_val = layer(call_arg, training=False)

            out_vals = list(out_val) if isinstance(out_val, (list, tuple)) else [out_val]
            for sym_t, val_t in zip(out_tensors, out_vals):
                tensor_map[id(sym_t)] = val_t
                if is_dependent:
                    depends_on_target.add(id(sym_t))

        predictions = tensor_map[id(model_outputs[0])]
        return conv_outputs, predictions

    return forward


def generate_gradcam(
    *,
    model: Any,
    preprocessed_tensor: np.ndarray,
    original_image: Image.Image,
    configured_layer_name: str = "auto",
    positive_class_index: int = 1,
    alpha: float = 0.42,
) -> GradCamResult:
    """Compute real GradientTape Grad-CAM heatmap and overlay for the Hybrid model."""
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover
        return GradCamResult(available=False, error=f"TensorFlow unavailable for Grad-CAM: {exc}")

    target_layer, layer_name, select_err = select_unet_conv_layer(model, configured_layer_name)
    if target_layer is None:
        return GradCamResult(available=False, error=select_err)

    cache_key = (id(model), layer_name or "")
    forward_fn = _FORWARD_FN_CACHE.get(cache_key)
    if forward_fn is None:
        try:
            grad_model = tf.keras.Model(
                inputs=model.inputs,
                outputs=[target_layer.output, model.output],
            )
            forward_fn = lambda inp, tape=None: grad_model(inp, training=False)
            _FORWARD_FN_CACHE[cache_key] = forward_fn
        except Exception as direct_exc:
            top_submodel = _find_top_submodel(model, target_layer)
            if top_submodel is not None:
                try:
                    forward_fn = _build_nested_forward_fn(tf, model, top_submodel, target_layer)
                    _FORWARD_FN_CACHE[cache_key] = forward_fn
                except Exception as nested_exc:
                    return GradCamResult(
                        available=False,
                        layer_name=layer_name,
                        error=(
                            f"Selected convolutional layer '{layer_name}' belongs to nested submodel "
                            f"'{top_submodel.name}' and could not be traced ({nested_exc})."
                        ),
                    )
            else:
                return GradCamResult(
                    available=False,
                    layer_name=layer_name,
                    error=(
                        f"Selected convolutional layer '{layer_name}' belongs to a nested submodel or "
                        f"graph path that cannot be connected directly to model.inputs ({direct_exc}). "
                        "Inspect layers with `python inspect_models.py` and set GRADCAM_LAYER_NAME in .env."
                    ),
                )

    try:
        input_tensor = tf.cast(preprocessed_tensor, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(input_tensor)
            conv_outputs, predictions = forward_fn(input_tensor, tape)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            pred_shape = predictions.shape
            if len(pred_shape) >= 2 and pred_shape[-1] is not None and pred_shape[-1] > 1:
                idx = min(max(positive_class_index, 0), int(pred_shape[-1]) - 1)
                target_score = predictions[:, idx]
            else:
                target_score = tf.reshape(predictions, [-1])

        grads = tape.gradient(target_score, conv_outputs)
        if grads is None:
            return GradCamResult(
                available=False,
                layer_name=layer_name,
                error=(
                    f"GradientTape returned None gradients for layer '{layer_name}'. "
                    "The classification score may be disconnected from this convolutional branch."
                ),
            )

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if float(max_val) > 1e-8:
            heatmap = heatmap / max_val
        heatmap_np = heatmap.numpy().astype(np.float32)

        orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.uint8)
        orig_h, orig_w = orig_rgb.shape[:2]
        # Cap display size for responsive UI and fast rendering while preserving aspect ratio
        max_dim = 640
        if max(orig_h, orig_w) > max_dim:
            scale = max_dim / float(max(orig_h, orig_w))
            disp_w = max(1, int(round(orig_w * scale)))
            disp_h = max(1, int(round(orig_h * scale)))
            orig_rgb = cv2.resize(orig_rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        else:
            disp_h, disp_w = orig_h, orig_w

        resized_cam = cv2.resize(heatmap_np, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
        resized_cam = np.clip(resized_cam, 0.0, 1.0)
        cam_uint8 = np.uint8(255 * resized_cam)

        heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        clamped_alpha = min(max(alpha, 0.1), 0.85)
        overlay_rgb = cv2.addWeighted(
            orig_rgb, 1.0 - clamped_alpha, heatmap_rgb, clamped_alpha, 0
        )

        return GradCamResult(
            available=True,
            layer_name=layer_name,
            heatmap_data_url=_encode_rgb_png_data_url(heatmap_rgb),
            overlay_data_url=_encode_rgb_png_data_url(overlay_rgb),
            heatmap_array=resized_cam.astype(np.float32),
            display_rgb=orig_rgb,
        )
    except Exception as exc:
        return GradCamResult(
            available=False,
            layer_name=layer_name,
            error=f"Grad-CAM computation encountered an error on layer '{layer_name}': {exc}",
        )
