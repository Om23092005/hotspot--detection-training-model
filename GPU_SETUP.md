# GPU Setup Guide for NVIDIA RTX 4060

## Your Hardware ✅
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU
- **VRAM:** 4GB
- **Status:** Detected by Windows but NOT by TensorFlow (missing CUDA)

---

## Why Training is Slow
Currently training on **CPU only** which is 10-20x slower than GPU.

**Current Speed:** ~24-48 hours for full training  
**With GPU:** ~2-4 hours for full training ⚡

---

## Option 1: Install CUDA for GPU Training (Recommended)

### Step 1: Install NVIDIA CUDA Toolkit

1. **Download CUDA 12.x:**
   - Go to: https://developer.nvidia.com/cuda-downloads
   - Select: Windows → x86_64 → 11 → exe (local)
   - Download and run the installer

2. **Download cuDNN:**
   - Go to: https://developer.nvidia.com/cudnn
   - Download cuDNN for CUDA 12.x
   - Extract and copy files to CUDA installation directory

### Step 2: Verify Installation

```bash
nvidia-smi
nvcc --version
```

### Step 3: Test TensorFlow GPU

```bash
python test_tf.py
```

Should now show: `GPU Available: True`

### Step 4: Train with GPU

```bash
python train.py
```

Training will now use GPU and be **10-20x faster**!

---

## Option 2: Fast CPU Training (No CUDA Install)

**Use the fast training script I created:**

```bash
python train_fast.py
```

**What it does:**
- ✓ Only 100 steps per epoch (vs 6,924)
- ✓ 20 epochs (vs 50)
- ✓ Larger batch size (4 vs 1)
- ✓ Higher learning rate for faster convergence
- ✓ More CPU threads (8 vs 4)
- ✓ Estimated time: **2-3 hours** instead of 24-48 hours

**Trade-off:** Less accurate model, good for testing

---

## Option 3: Cloud GPU (Free)

Use Google Colab for free GPU access:

1. Go to: https://colab.research.google.com/
2. Upload your code and data
3. Select Runtime → Change runtime type → GPU
4. Train with free GPU (T4)

---

## Comparison

| Method | Time | Accuracy | Cost |
|--------|------|----------|------|
| CPU Full | 24-48h | Best | Free |
| CPU Fast | 2-3h | Good | Free |
| **Your GPU (with CUDA)** | **2-4h** | **Best** | **Free** ⭐ |
| Google Colab | 3-5h | Best | Free (limited) |

---

## Recommended Steps

1. **Right now:** Use `python train_fast.py` for quick testing (2-3 hours)
2. **For production:** Install CUDA and use `python train.py` with GPU (2-4 hours, best accuracy)

Let me know which option you prefer!
