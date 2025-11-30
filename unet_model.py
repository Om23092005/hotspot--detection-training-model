"""U-Net model definition for hotspot and panel segmentation."""
from typing import Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from config import IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES


def conv_block(x: tf.Tensor, filters: int, name: str) -> tf.Tensor:
    """Two 3x3 convs + BatchNorm + ReLU."""
    x = layers.Conv2D(
        filters,
        (3, 3),
        padding="same",
        kernel_initializer="he_normal",
        name=f"{name}_conv1",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)

    x = layers.Conv2D(
        filters,
        (3, 3),
        padding="same",
        kernel_initializer="he_normal",
        name=f"{name}_conv2",
    )(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_relu2")(x)
    return x


def build_unet(
    input_shape: Tuple[int, int, int] = (IMG_HEIGHT, IMG_WIDTH, 1),
    num_classes: int = NUM_CLASSES,
) -> tf.keras.Model:
    """Build a standard U-Net architecture for segmentation."""
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Encoder
    c1 = conv_block(inputs, 64, name="enc1")
    p1 = layers.MaxPool2D((2, 2), name="pool1")(c1)

    c2 = conv_block(p1, 128, name="enc2")
    p2 = layers.MaxPool2D((2, 2), name="pool2")(c2)

    c3 = conv_block(p2, 256, name="enc3")
    p3 = layers.MaxPool2D((2, 2), name="pool3")(c3)

    c4 = conv_block(p3, 512, name="enc4")
    p4 = layers.MaxPool2D((2, 2), name="pool4")(c4)

    # Bottleneck
    c5 = conv_block(p4, 1024, name="bottleneck")

    # Decoder
    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding="same", name="up4")(c5)
    u6 = layers.Concatenate(name="concat4")([u6, c4])
    c6 = conv_block(u6, 512, name="dec4")

    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding="same", name="up3")(c6)
    u7 = layers.Concatenate(name="concat3")([u7, c3])
    c7 = conv_block(u7, 256, name="dec3")

    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding="same", name="up2")(c7)
    u8 = layers.Concatenate(name="concat2")([u8, c2])
    c8 = conv_block(u8, 128, name="dec2")

    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding="same", name="up1")(c8)
    u9 = layers.Concatenate(name="concat1")([u9, c1])
    c9 = conv_block(u9, 64, name="dec1")

    outputs = layers.Conv2D(
        num_classes,
        (1, 1),
        activation="softmax",
        name="segmentation_output",
    )(c9)

    model = models.Model(inputs=inputs, outputs=outputs, name="unet_hotspot_panel")
    return model

