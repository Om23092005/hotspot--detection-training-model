"""Quick test to verify the model can be built."""
from unet_model import build_unet

print("="*60)
print("Model Build Test")
print("="*60)

print("\nBuilding U-Net model...")
model = build_unet()

print(f"\n✓ Model built successfully!")
print(f"  Total parameters: {model.count_params():,}")
print(f"  Model size: ~{model.count_params() * 4 / (1024**2):.1f} MB")
print(f"  Input shape: {model.input_shape}")
print(f"  Output shape: {model.output_shape}")

print("\n" + "="*60)
print("✓ Model is ready for training!")
print("="*60)
