"""Custom TensorFlow/Keras layers and custom_objects registry for Hybrid U-Net + Swin models.

If your saved Hybrid_UNet_Swin_Final.keras model defines custom layers from Google Colab,
run `python inspect_models.py` after placing your .keras file in `deployment_models/`.
It will inspect config.json inside the .keras archive and print any custom class names
so you can verify they match the classes registered below.
"""

from __future__ import annotations

from typing import Any

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class DropPath(layers.Layer):
    """Stochastic depth / DropPath regularization layer commonly used in Swin blocks."""

    def __init__(self, drop_prob: float = 0.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.drop_prob = float(drop_prob)

    def call(self, x: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        if self.drop_prob == 0.0 or not training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
        random_tensor = keep_prob + tf.random.uniform(shape, dtype=x.dtype)
        binary_tensor = tf.floor(random_tensor)
        return (x / keep_prob) * binary_tensor

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"drop_prob": self.drop_prob})
        return config


class WindowAttention(layers.Layer):
    """Attention + MLP block matching the saved FibroLens hybrid model.

    The supplied .keras archive stores this layer with three constructor
    arguments (dim, num_heads, window_size). Its saved weights contain a
    MultiHeadAttention sublayer named ``attention``, a LayerNormalization
    sublayer named ``norm``, and a two-Dense MLP named ``mlp``. Keeping those
    sublayer names and shapes is essential for restoring the trained weights.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 4,
        dropout_rate: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.window_size = int(window_size)
        self.dropout_rate = float(dropout_rate)

        if self.dim % self.num_heads != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by num_heads ({self.num_heads})."
            )

        self.attention = layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.dim // self.num_heads,
            dropout=self.dropout_rate,
            name="attention",
        )
        self.norm = layers.LayerNormalization(epsilon=1e-6, name="norm")
        self.mlp = keras.Sequential(
            [
                layers.Dense(self.dim * 4, activation="gelu", name="dense"),
                layers.Dropout(self.dropout_rate),
                layers.Dense(self.dim, name="dense_1"),
                layers.Dropout(self.dropout_rate),
            ],
            name="mlp",
        )

    def build(self, input_shape: tf.TensorShape) -> None:
        # Build every nested layer before Keras restores the archive's weights.
        self.attention.build(input_shape, input_shape)
        self.norm.build(input_shape)
        self.mlp.build(input_shape)
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        # Keras MultiHeadAttention accepts both [B, tokens, channels] and
        # [B, height, width, channels], which is the shape in this model.
        attended = self.attention(
            query=inputs,
            value=inputs,
            key=inputs,
            training=training,
        )
        x = self.norm(inputs + attended)
        return x + self.mlp(x, training=training)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "dim": self.dim,
                "num_heads": self.num_heads,
                "window_size": self.window_size,
                "dropout_rate": self.dropout_rate,
            }
        )
        return config


class SwinTransformerBlock(layers.Layer):
    """Swin-inspired Transformer block supporting window and shifted-window attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.mlp_ratio = float(mlp_ratio)
        self.dropout_rate = float(dropout_rate)
        self.drop_path_rate = float(drop_path_rate)

        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attn = WindowAttention(
            dim=self.dim,
            window_size=(self.window_size, self.window_size),
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
        )
        self.drop_path = DropPath(self.drop_path_rate)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        hidden_dim = int(self.dim * self.mlp_ratio)
        self.mlp = keras.Sequential(
            [
                layers.Dense(hidden_dim, activation="gelu"),
                layers.Dropout(self.dropout_rate),
                layers.Dense(self.dim),
                layers.Dropout(self.dropout_rate),
            ]
        )

    def call(self, x: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        if len(x.shape) == 4:
            shape = tf.shape(x)
            b, h, w, c = shape[0], shape[1], shape[2], shape[3]
            shortcut = x
            x_norm = self.norm1(x)
            ws = self.window_size
            pad_b = (ws - h % ws) % ws
            pad_r = (ws - w % ws) % ws
            x_pad = tf.pad(x_norm, [[0, 0], [0, pad_b], [0, pad_r], [0, 0]])
            hp = h + pad_b
            wp = w + pad_r

            if self.shift_size > 0:
                x_shift = tf.roll(
                    x_pad, shift=[-self.shift_size, -self.shift_size], axis=[1, 2]
                )
            else:
                x_shift = x_pad

            windows = tf.reshape(x_shift, [b, hp // ws, ws, wp // ws, ws, c])
            windows = tf.transpose(windows, [0, 1, 3, 2, 4, 5])
            windows = tf.reshape(windows, [-1, ws * ws, c])

            attn_windows = self.attn(windows, training=training)

            attn_windows = tf.reshape(attn_windows, [b, hp // ws, wp // ws, ws, ws, c])
            attn_windows = tf.transpose(attn_windows, [0, 1, 3, 2, 4, 5])
            x_merged = tf.reshape(attn_windows, [b, hp, wp, c])

            if self.shift_size > 0:
                x_merged = tf.roll(
                    x_merged, shift=[self.shift_size, self.shift_size], axis=[1, 2]
                )
            x_unpad = x_merged[:, :h, :w, :]
            x = shortcut + self.drop_path(x_unpad, training=training)
            x = x + self.drop_path(self.mlp(self.norm2(x), training=training), training=training)
            return x

        shortcut = x
        x = shortcut + self.drop_path(
            self.attn(self.norm1(x), training=training), training=training
        )
        return x + self.drop_path(
            self.mlp(self.norm2(x), training=training), training=training
        )

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            {
                "dim": self.dim,
                "num_heads": self.num_heads,
                "window_size": self.window_size,
                "shift_size": self.shift_size,
                "mlp_ratio": self.mlp_ratio,
                "dropout_rate": self.dropout_rate,
                "drop_path_rate": self.drop_path_rate,
            }
        )
        return config


class PatchEmbed(layers.Layer):
    """Patch embedding layer using strided convolution."""

    def __init__(self, patch_size: int = 4, embed_dim: int = 96, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.patch_size = int(patch_size)
        self.embed_dim = int(embed_dim)
        self.proj = layers.Conv2D(
            self.embed_dim, kernel_size=self.patch_size, strides=self.patch_size
        )
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        return self.norm(self.proj(x))

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"patch_size": self.patch_size, "embed_dim": self.embed_dim})
        return config


class PatchMerging(layers.Layer):
    """Hierarchical downsampling layer for Swin stages."""

    def __init__(self, dim: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.reduction = layers.Dense(2 * self.dim, use_bias=False)
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        merged = tf.concat([x0, x1, x2, x3], axis=-1)
        return self.reduction(self.norm(merged))

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"dim": self.dim})
        return config


class AttentionGate(layers.Layer):
    """Attention Gate for U-Net skip connections."""

    def __init__(self, filters: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.filters = int(filters)
        self.wg = layers.Conv2D(self.filters, kernel_size=1, padding="same")
        self.wx = layers.Conv2D(self.filters, kernel_size=1, padding="same")
        self.psi = layers.Conv2D(1, kernel_size=1, padding="same", activation="sigmoid")

    def call(self, inputs: list[tf.Tensor] | tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        x, g = inputs
        g1 = self.wg(g)
        x1 = self.wx(x)
        act = tf.nn.relu(g1 + x1)
        alpha = self.psi(act)
        return x * alpha

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"filters": self.filters})
        return config


def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor, smooth: float = 1e-6) -> tf.Tensor:
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


def get_custom_objects() -> dict[str, Any]:
    """Return custom_objects dictionary passed to keras.models.load_model()."""
    return {
        "DropPath": DropPath,
        "StochasticDepth": DropPath,
        "WindowAttention": WindowAttention,
        "SwinTransformerBlock": SwinTransformerBlock,
        "SwinBlock": SwinTransformerBlock,
        "PatchEmbed": PatchEmbed,
        "PatchEmbedding": PatchEmbed,
        "PatchMerging": PatchMerging,
        "AttentionGate": AttentionGate,
        "dice_loss": dice_loss,
    }
