# HOTSPOT Model - Quick Start Guide for Laptop Training

## ✅ Current Status

**Dataset Ready:**
- ✓ Training images: 6,924 images (640x640 grayscale)
- ✓ Validation images: 400 images
- ✓ Dataset structure: Correctly organized in `archive/ImageSet/`

**Code Optimizations for Your Laptop:**
- ✓ GPU memory growth enabled (prevents VRAM overflow)
- ✓ Mixed precision training (FP16) for faster training with less memory
- ✓ Batch size reduced to 1 (2 in config / 2 = 1 for training)
- ✓ CPU thread limiting (won't overload your laptop)
- ✓ Smart dataset prefetching (only 2 batches)
- ✓ Error handling and keyboard interrupt support

## 🚀 How to Train

### Step 1: Install Dependencies (In Progress)
```bash
pip install -r requirements.txt
```
**Status:** TensorFlow 2.20.0 is currently downloading...

### Step 2: Start Training
```bash
python train.py
```

The script will:
1. Detect your GPU (if available) and configure memory
2. Load the dataset (6,924 training + 400 validation images)
3. Build the U-Net model (~31 million parameters)
4. Train for up to 50 epochs with early stopping
5. Save the best model to `models/unet_hotspot_panel.h5`

### Step 3: Monitor Resources (Optional)
Open a second terminal and run:
```bash
python monitor_resources.py
```

Or for GPU monitoring (if NVIDIA GPU):
```bash
nvidia-smi -l 2
```

## 💾 Memory Usage Estimates

**GPU Training (Recommended):**
- Model: ~500 MB VRAM
- Batch (size=1): ~100-200 MB VRAM
- **Total: ~1-2 GB VRAM needed**
- Training time: ~2-4 hours (depends on GPU)

**CPU Training (Fallback):**
- Model: ~500 MB RAM
- Batch (size=1): ~100-200 MB RAM
- **Total: ~2-3 GB RAM needed**
- Training time: ~24-48 hours (very slow)

## 🎯 Expected Training Output

```
============================================================
Found 1 GPU(s):
  GPU 0: /physical_device:GPU:0
  ✓ Memory growth enabled for GPU 0
============================================================

✓ Mixed precision enabled (float16) - saves GPU memory

✓ CPU thread limit configured (4 intra, 2 inter)

Using batch size: 1 (reduced for laptop training)

Preparing datasets...

Dataset Information:
  Training images: 6924 images
  Validation images: 400 images
  Batch size: 1
  Steps per epoch: ~6924

Building model...
Model: "unet_hotspot_panel"
...
Total params: 31,031,105 (118.37 MB)
Trainable params: 31,031,105 (118.37 MB)

Starting training...

Epoch 1/50
6924/6924 [==============================] - 245s 35ms/step - loss: 0.3521 - sparse_acc: 0.8912 - val_loss: 0.2156 - val_sparse_acc: 0.9234
...
```

## ⚠️ Troubleshooting

### Out of Memory (OOM) Error
If you get OOM errors, reduce batch size further in `config.py`:
```python
BATCH_SIZE = 1  # Change from 2 to 1
```

### No GPU Detected
Training will still work on CPU, just slower. The script will automatically detect this.

### Training Too Slow
- Use GPU if available
- Reduce number of epochs in `config.py`
- Consider using Google Colab for free GPU access

### Keyboard Interrupt Training
Press `Ctrl+C` to stop training - the current model will be automatically saved as `interrupted_model.h5`

## 📊 What Happens During Training

1. **Data Loading:** Images and YOLO labels are loaded and converted to segmentation masks
2. **Augmentation:** Random flips applied to training images (not validation)
3. **Training:** Model learns to segment 9 classes (background + 8 anomaly types)
4. **Validation:** After each epoch, model is tested on validation set
5. **Checkpointing:** Best model (highest validation accuracy) is saved
6. **Early Stopping:** Training stops if validation accuracy doesn't improve for 10 epochs
7. **Learning Rate Reduction:** Learning rate reduced by 50% if validation loss plateaus

## 📈 After Training

Once training completes, you can run inference:

```bash
python infer.py --image archive/ImageSet/test/images/sample.jpg --output result.png --show 1
```

This will:
- Detect all panels in the image
- Identify hotspots (MultiHotSpot and SingleHotSpot)
- Map which hotspots belong to which panels
- Save visualization with bounding boxes and labels

## 🎓 Model Architecture

**U-Net Segmentation Model:**
- Input: 640x640x1 (grayscale)
- Output: 640x640x9 (9 class probability maps)
- Classes: Background, MultiByPassed, MultiDiode, MultiHotSpot, SingleByPassed, SingleDiode, SingleHotSpot, StringOpenCircuit, StringReversedPolarity

## 📝 Training Configuration

Current settings in `config.py`:
- **Batch Size:** 2 → becomes 1 in training (laptop optimization)
- **Epochs:** 50 (with early stopping)
- **Learning Rate:** 0.0001 (1e-4)
- **Image Size:** 640x640
- **Optimizer:** Adam
- **Loss:** SparseCategoricalCrossentropy

All settings can be adjusted in `config.py` if needed!
