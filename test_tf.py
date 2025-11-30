"""Quick test to verify TensorFlow installation and GPU availability."""
import tensorflow as tf

print("="*60)
print("TensorFlow Installation Test")
print("="*60)
print(f"\nTensorFlow version: {tf.__version__}")

gpus = tf.config.list_physical_devices('GPU')
print(f"\nGPU Available: {len(gpus) > 0}")
print(f"Number of GPUs: {len(gpus)}")

if gpus:
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu.name}")
else:
    print("  (Training will use CPU)")

print("\n" + "="*60)
print("✓ TensorFlow is working correctly!")
print("="*60)
