"""Fast training configuration - uses subset of data for quick experimentation.

This config uses only 10% of training data and 20 epochs for MUCH faster training.
Good for testing and quick iterations.

For full training, use config.py instead.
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

NUM_CLASSES = len(CLASS_NAMES)
YOLO_CLASS_OFFSET = 1
HOTSPOT_CLASS_IDS = [3, 6]

# FAST TRAINING PARAMETERS - Much faster but less accurate
BATCH_SIZE = 4  # Larger batch for faster training
EPOCHS = 20  # Fewer epochs for speed
LEARNING_RATE = 5e-4  # Higher learning rate for faster convergence

# Dataset sampling - use only 10% of training data for speed
USE_SUBSET = True
TRAIN_SUBSET_RATIO = 0.1  # Use 10% of training images (~690 images)
VAL_SUBSET_RATIO = 1.0  # Use all validation images

# Model saving
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "unet_hotspot_panel_fast.h5"

# Minimum component area (in pixels) to consider a valid panel/hotspot region
MIN_COMPONENT_AREA = 50
