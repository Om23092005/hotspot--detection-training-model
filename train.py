"""Training script for hotspot and panel segmentation using U-Net.

Usage
-----
python train.py

This will train the model on the YOLO-annotated dataset and save the
best checkpoint to models/unet_hotspot_panel.h5.
"""
import os
import tensorflow as tf
from tensorflow.keras import callbacks, optimizers, mixed_precision

from config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MODEL_DIR,
    MODEL_PATH,
    TRAIN_IMAGES_DIR,
    TRAIN_LABELS_DIR,
    VAL_IMAGES_DIR,
    VAL_LABELS_DIR,
)
from dataset import create_segmentation_dataset
from unet_model import build_unet


def configure_memory_optimization():
    """Configure TensorFlow for efficient memory usage on laptops."""
    # Enable GPU memory growth to prevent TF from allocating all VRAM at once
    gpus = tf.config.list_physical_devices("GPU")
    
    if gpus:
        print(f"\n{'='*60}")
        print(f"Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"  GPU {i}: {gpu.name}")
            try:
                # Enable memory growth - allocates GPU memory as needed
                tf.config.experimental.set_memory_growth(gpu, True)
                print(f"  ✓ Memory growth enabled for GPU {i}")
            except RuntimeError as e:
                print(f"  ✗ Could not set memory growth: {e}")
        
        # Optional: Set memory limit (uncomment to limit GPU memory to 4GB)
        # tf.config.set_logical_device_configuration(
        #     gpus[0],
        #     [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]
        # )
        print(f"{'='*60}\n")
    else:
        print("\n⚠ No GPU detected. Training will use CPU (slower).\n")
    
    # Enable mixed precision for faster training with less memory (if GPU available)
    if gpus:
        try:
            mixed_precision.set_global_policy('mixed_float16')
            print("✓ Mixed precision enabled (float16) - saves GPU memory\n")
        except Exception as e:
            print(f"✗ Could not enable mixed precision: {e}\n")
    
    # Limit CPU threads to avoid overloading laptop
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    print("✓ CPU thread limit configured (4 intra, 2 inter)\n")


def main() -> None:
    # Ensure the model directory exists
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Configure memory and GPU optimization for laptop training
    configure_memory_optimization()

    # Use smaller batch size for laptop (reduce if you get OOM errors)
    batch_size = max(1, BATCH_SIZE // 2)  # Half the configured batch size
    print(f"Using batch size: {batch_size} (reduced for laptop training)\n")

    print("Preparing datasets...")
    train_ds = create_segmentation_dataset(
        TRAIN_IMAGES_DIR,
        TRAIN_LABELS_DIR,
        batch_size=batch_size,
        shuffle=True,
        augment=True,
    )

    val_ds = create_segmentation_dataset(
        VAL_IMAGES_DIR,
        VAL_LABELS_DIR,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
    )
    
    # Print dataset info
    print("\nDataset Information:")
    print(f"  Training images: {len(list(TRAIN_IMAGES_DIR.glob('*.jpg')))} images")
    print(f"  Validation images: {len(list(VAL_IMAGES_DIR.glob('*.jpg')))} images")
    print(f"  Batch size: {batch_size}")
    print(f"  Steps per epoch: ~{len(list(TRAIN_IMAGES_DIR.glob('*.jpg'))) // batch_size}")
    print()

    print("Building model...")
    model = build_unet()
    model.summary()

    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    metrics = [tf.keras.metrics.SparseCategoricalAccuracy(name="sparse_acc")]

    optimizer = optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

    ckpt_cb = callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_sparse_acc",
        mode="max",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    es_cb = callbacks.EarlyStopping(
        monitor="val_sparse_acc",
        mode="max",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    )

    rlrop_cb = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    )

    print("Starting training...")
    print("\nTraining Configuration:")
    print(f"  Total epochs: {EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Early stopping patience: 10 epochs")
    print(f"  Model checkpoint: {MODEL_PATH}")
    print(f"\n{'='*60}\n")
    
    try:
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            callbacks=[ckpt_cb, es_cb, rlrop_cb],
            verbose=1,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user. Saving current model...")
        model.save(str(MODEL_PATH.parent / "interrupted_model.h5"))
        print(f"Model saved to: {MODEL_PATH.parent / 'interrupted_model.h5'}")
        return
    except Exception as e:
        print(f"\n\nError during training: {e}")
        print("\nTroubleshooting tips:")
        print("  - Reduce batch size in config.py if you get OOM errors")
        print("  - Check GPU memory usage with nvidia-smi (if using NVIDIA GPU)")
        print("  - Ensure dataset paths are correct")
        raise

    print(f"Training complete. Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()

