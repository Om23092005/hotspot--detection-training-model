"""Global configuration for hotspot and panel detection project.

This module centralizes paths, hyperparameters, and class definitions.
"""
from pathlib import Path

# Base project directory (the HOTSPOT folder)
BASE_DIR = Path(__file__).resolve().parent

# Dataset paths (Roboflow YOLO export under archive/ImageSet)
DATA_DIR = BASE_DIR / "archive" / "ImageSet"
TRAIN_IMAGES_DIR = DATA_DIR / "train" / "images"
TRAIN_LABELS_DIR = DATA_DIR / "train" / "labels"
VAL_IMAGES_DIR = DATA_DIR / "valid" / "images"
VAL_LABELS_DIR = DATA_DIR / "valid" / "labels"
TEST_IMAGES_DIR = DATA_DIR / "test" / "images"
TEST_LABELS_DIR = DATA_DIR / "test" / "labels"

# Image properties (already 640x640 grayscale per README)
IMG_HEIGHT = 640
IMG_WIDTH = 640

# Segmentation classes
# We add an explicit background class at index 0, then the 8 YOLO classes.
CLASS_NAMES = [
    "Background",  # 0
    "MultiByPassed",  # 1
    "MultiDiode",  # 2
    "MultiHotSpot",  # 3
    "SingleByPassed",  # 4
    "SingleDiode",  # 5
    "SingleHotSpot",  # 6
    "StringOpenCircuit",  # 7
    "StringReversedPolarity",  # 8
]

# Total number of segmentation classes (background + 8 anomaly/panel types)
NUM_CLASSES = len(CLASS_NAMES)

# YOLO label indices (0-7) are mapped to segmentation labels (1-8) by +1
YOLO_CLASS_OFFSET = 1

# Hotspot class IDs in segmentation mask (after offset)
# MultiHotSpot (original YOLO id 2) -> 3, SingleHotSpot (YOLO id 5) -> 6
HOTSPOT_CLASS_IDS = [3, 6]

# Training hyperparameters (optimized for laptop training)
BATCH_SIZE = 2  # Reduced for laptop - will be further halved in train.py
EPOCHS = 50
LEARNING_RATE = 1e-4

# Model saving
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "unet_hotspot_panel.h5"

# Minimum component area (in pixels) to consider a valid panel/hotspot region
MIN_COMPONENT_AREA = 50

