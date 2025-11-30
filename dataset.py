"""Dataset loading and preprocessing for hotspot/panel segmentation.

This module converts YOLO-format bounding-box annotations into
per-pixel segmentation masks suitable for training a U-Net model.

Each bounding box is rasterized into a rectangular region in the mask
with the corresponding class index. Background is 0.
"""
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
import tensorflow as tf

from config import (
    IMG_HEIGHT,
    IMG_WIDTH,
    NUM_CLASSES,
    YOLO_CLASS_OFFSET,
)


def _list_image_files(images_dir: Path) -> List[str]:
    """Return a sorted list of image file paths (as strings).

    Assumes images are JPEGs but also supports PNG just in case.
    """
    images_dir = Path(images_dir)
    exts = ["*.jpg", "*.jpeg", "*.png"]
    paths: List[Path] = []
    for ext in exts:
        paths.extend(images_dir.glob(ext))
    paths = sorted(paths)
    return [str(p) for p in paths]


def _load_example_py(image_path: tf.Tensor, labels_dir_str: tf.Tensor):
    """Python implementation used via tf.py_function to load one example.

    Parameters
    ----------
    image_path: tf.Tensor (scalar string)
        Path to the image file.
    labels_dir_str: tf.Tensor (scalar string)
        Directory where YOLO label .txt files are stored.
    """
    image_path_str = image_path.numpy().decode("utf-8")
    labels_dir = labels_dir_str.numpy().decode("utf-8")

    # Load grayscale image with OpenCV
    img = cv2.imread(image_path_str, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {image_path_str}")

    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)  # (H, W, 1)

    # Initialize background mask (0 is background)
    mask = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.int32)

    # Corresponding YOLO label file (same stem, .txt extension)
    stem = Path(image_path_str).stem
    label_path = os.path.join(labels_dir, f"{stem}.txt")

    if os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls_id, x_c, y_c, w, h = parts
                try:
                    cls_id = int(float(cls_id))
                    x_c = float(x_c)
                    y_c = float(y_c)
                    w = float(w)
                    h = float(h)
                except ValueError:
                    continue

                # Map YOLO class (0-7) to segmentation class (1-8)
                seg_cls = cls_id + YOLO_CLASS_OFFSET
                if seg_cls < 0 or seg_cls >= NUM_CLASSES:
                    continue

                # YOLO coordinates are normalized (0-1) center x/y and width/height
                x_center = x_c * IMG_WIDTH
                y_center = y_c * IMG_HEIGHT
                box_w = w * IMG_WIDTH
                box_h = h * IMG_HEIGHT

                x1 = int(max(x_center - box_w / 2.0, 0))
                y1 = int(max(y_center - box_h / 2.0, 0))
                x2 = int(min(x_center + box_w / 2.0, IMG_WIDTH - 1))
                y2 = int(min(y_center + box_h / 2.0, IMG_HEIGHT - 1))

                if x2 <= x1 or y2 <= y1:
                    continue

                mask[y1:y2, x1:x2] = seg_cls

    # Expand mask to (H, W, 1) for SparseCategoricalCrossentropy
    mask = np.expand_dims(mask, axis=-1).astype(np.int32)

    return img.astype(np.float32), mask


def _load_example(image_path: tf.Tensor, labels_dir_str: tf.Tensor, augment: bool):
    """Wrapper around _load_example_py to be used inside tf.data pipelines."""
    image, mask = tf.py_function(
        func=_load_example_py,
        inp=[image_path, labels_dir_str],
        Tout=[tf.float32, tf.int32],
    )

    # Set static shapes so Keras knows the tensor ranks
    image.set_shape((IMG_HEIGHT, IMG_WIDTH, 1))
    mask.set_shape((IMG_HEIGHT, IMG_WIDTH, 1))

    if augment:
        image, mask = _random_augment(image, mask)

    return image, mask


def _random_augment(image: tf.Tensor, mask: tf.Tensor):
    """Apply simple random flips while keeping image and mask aligned."""
    # Horizontal flip
    do_flip_lr = tf.random.uniform(()) > 0.5
    image = tf.cond(do_flip_lr, lambda: tf.image.flip_left_right(image), lambda: image)
    mask = tf.cond(do_flip_lr, lambda: tf.image.flip_left_right(mask), lambda: mask)

    # Vertical flip
    do_flip_ud = tf.random.uniform(()) > 0.5
    image = tf.cond(do_flip_ud, lambda: tf.image.flip_up_down(image), lambda: image)
    mask = tf.cond(do_flip_ud, lambda: tf.image.flip_up_down(mask), lambda: mask)

    return image, mask


def create_segmentation_dataset(
    images_dir: Path,
    labels_dir: Path,
    batch_size: int,
    shuffle: bool = True,
    augment: bool = False,
) -> tf.data.Dataset:
    """Create a tf.data.Dataset for segmentation training/validation.

    Parameters
    ----------
    images_dir: Path or str
        Directory containing images.
    labels_dir: Path or str
        Directory containing YOLO label .txt files.
    batch_size: int
        Batch size.
    shuffle: bool
        Whether to shuffle file order.
    augment: bool
        Whether to apply random flips.
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)

    image_paths = _list_image_files(images_dir)
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    ds = tf.data.Dataset.from_tensor_slices(image_paths)

    if shuffle:
        ds = ds.shuffle(len(image_paths), reshuffle_each_iteration=True)

    labels_dir_str = tf.constant(str(labels_dir), dtype=tf.string)

    ds = ds.map(
        lambda p: _load_example(p, labels_dir_str, augment),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Optimize for laptop: prefetch only 2 batches instead of AUTOTUNE
    # This reduces memory usage while still maintaining performance
    ds = ds.batch(batch_size).prefetch(2)
    return ds


