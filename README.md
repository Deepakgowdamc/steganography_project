# Steganography Project: Deep Learning-Based Image Steganography

A complete implementation of neural network-based image steganography with AES-256-GCM encryption.

Hide secrets inside images imperceptibly, then recover them using trained deep learning models.

## Table of Contents

1. [Installation](#installation)
2. [Dataset Setup](#dataset-setup)
3. [Training](#training)
4. [Usage](#usage)
5. [Evaluation](#evaluation)
6. [Project Structure](#project-structure)

---

## Installation

### Step 1: Check Python Version

Make sure Python 3.10 or higher is installed:

```bash
python --version
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install PyTorch with CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

If you only have CPU:

```bash
pip install torch torchvision
```

---

## Dataset Setup

### Create Directories

```bash
mkdir -p data/train data/val data/secret
```

### Option A: Use Your Own Images

- Put 100+ JPEG/PNG images in `data/train/`
- Put 20+ images in `data/val/`
- Put 20+ images in `data/secret/`

### Option B: Download Free Images

Download 200 images from Unsplash or Pexels and split them into train/val.

### Option C: Use CIFAR-10 (Quick Test)

Run this Python snippet to save CIFAR-10 images:

```python
import torchvision
import os
from PIL import Image

ds = torchvision.datasets.CIFAR10(root='data', download=True)
os.makedirs('data/train', exist_ok=True)
os.makedirs('data/val', exist_ok=True)
os.makedirs('data/secret', exist_ok=True)

for i, (img, _) in enumerate(ds):
    if i < 800:
        img.save(f'data/train/img_{i}.png')
    elif i < 1000:
        img.save(f'data/val/img_{i}.png')
    elif i < 1200:
        img.save(f'data/secret/img_{i}.png')
    if i >= 1200:
        break

print("Done — 1200 images saved")
```

---

## Training

### Configure Settings (Optional)

Open `config.py` to adjust training parameters:

```python
BATCH_SIZE  = 8       # Reduce to 4 if GPU memory error
EPOCHS      = 100     # Reduce to 10 for quick test
IMAGE_SIZE  = 256     # Keep at 256
DEVICE      = "cuda"  # Change to "cpu" if no GPU
```

### Quick Test (5 minutes, CPU)

Edit `config.py`:

```python
BATCH_SIZE = 2
EPOCHS     = 3
IMAGE_SIZE = 64
```

### Start Training

```bash
python train.py
```

**Expected Output:**

```
==================================================
  Steganography Training
==================================================
Device: cuda
Batch Size: 8
Epochs: 100
Image Size: 256x256
==================================================

Loading datasets...
Dataset loaded:
  Train batches: 100
  Val batches: 20

Creating models...

Starting training...
Epoch [1/100]
  Train: Loss=0.4821, PSNR=31.24 dB, SSIM=0.8821
  Val:   PSNR=32.15 dB, SSIM=0.8912
  Time: 45.2s
  ✓ Best model saved (PSNR: 32.15 dB)
...
Epoch [100/100]
  Train: Loss=0.0412, PSNR=39.15 dB, SSIM=0.9612
  Val:   PSNR=39.21 dB, SSIM=0.9634
  Time: 43.1s
  ✓ Best model saved (PSNR: 39.21 dB)

Training complete!
Best PSNR: 39.21 dB
Total time: 3.2 hours
```

### Monitor with TensorBoard

Open a new terminal and run:

```bash
tensorboard --logdir runs/
```

Open browser: **http://localhost:6006**

You'll see live graphs of Loss, PSNR, and SSIM.

### Training Time

- **CPU only**: ~20 minutes per epoch (very slow)
- **NVIDIA GTX GPU**: ~2 minutes per epoch
- **NVIDIA RTX GPU**: ~45 seconds per epoch

---

## Usage

### Hide a Secret

```bash
python hide.py \
    --cover data/val/beautiful_landscape.jpg \
    --secret my_secret_message.txt \
    --output outputs/stego.png \
    --key_out outputs/aes_key.key
```

**Expected Output:**

```
==================================================
  Hiding Secret in Cover Image
  Device: cuda
==================================================

Loading model from: checkpoints/best_model.pth
Reading secret file: my_secret_message.txt
Secret size: 256 bytes

Encrypting secret with AES-256-GCM...
Encrypted size: 288 bytes (nonce+tag+ciphertext)

Loading cover image: data/val/beautiful_landscape.jpg
Cover shape: torch.Size([1, 3, 256, 256])

Hiding secret in cover image...

Quality Metrics:
  PSNR: 39.21 dB (target > 38 dB)
  SSIM: 0.9634 (target > 0.95)
  ✓ Hiding successful — imperceptible quality

Stego image saved to: outputs/stego.png
AES-256 key saved to: outputs/aes_key.key

IMPORTANT: Keep the key file safe.
Without it, the secret CANNOT be recovered.
```

**⚠️ Important**: Always save the stego image as PNG (lossless). Do NOT use JPEG—JPEG compression will destroy the hidden data.

### Reveal a Secret

```bash
python reveal.py \
    --stego outputs/stego.png \
    --key outputs/aes_key.key \
    --output outputs/recovered_secret.txt
```

**Expected Output:**

```
==================================================
  Revealing Secret from Stego Image
  Device: cuda
==================================================

Loading model from: checkpoints/best_model.pth
Loading AES key from: outputs/aes_key.key
Key size: 32 bytes

Loading stego image: outputs/stego.png
Stego shape: torch.Size([1, 3, 256, 256])

Extracting secret from stego image...
Decrypting with AES-256-GCM...
✓ Decryption successful!
Recovered: 256 bytes

Recovered secret saved to: outputs/recovered_secret.txt

Preview (first 200 chars):
Hello! This is my secret message. It is now
safely hidden inside the image and encrypted
with AES-256-GCM...
```

**If Decryption Fails:**
- You used the wrong key file
- The stego image was converted to JPEG
- The stego image was modified or compressed

---

## Evaluation

Evaluate quality metrics of hidden and recovered secrets:

### Basic Evaluation

```bash
python evaluate.py \
    --cover data/val/cover.jpg \
    --stego outputs/stego.png
```

### Full Evaluation with Secret Recovery

```bash
python evaluate.py \
    --cover data/val/cover.jpg \
    --stego outputs/stego.png \
    --secret data/secret/secret.png \
    --recovered outputs/recovered.png
```

**Expected Output:**

```
=======================================================
  Evaluation Report
=======================================================

1. Hiding Quality (Cover vs Stego)
   PSNR : 39.2100 dB   ✓ PASS (target > 38 dB)
   SSIM : 0.9634        ✓ PASS (target > 0.95)

2. Secret Recovery (Original vs Recovered)
   PSNR : 35.4200 dB
   SSIM : 0.9401
   BER  : 0.000312   ✓ PASS (target < 0.001)

3. Embedding Capacity
   Image size   : 256×256 = 65,536 pixels
   Target BPP   : 3.0
   Max payload  : 196,608 bits = 24,576 bytes

=======================================================
  Overall : ✓ All targets met
=======================================================
```

---

## Project Structure

```
steganography_project/
├── config.py               ← All settings
├── train.py                ← Train the networks
├── hide.py                 ← Hide secret in image
├── reveal.py               ← Extract hidden secret
├── evaluate.py             ← Compute quality metrics
├── requirements.txt        ← Python dependencies
│
├── models/
│   ├── networks.py         ← Neural network architectures
│   └── losses.py           ← Loss functions (MSE+VGG+SSIM)
│
├── utils/
│   ├── encryption.py       ← AES-256-GCM encrypt/decrypt
│   └── image_utils.py      ← Image I/O and metrics
│
├── data/
│   ├── dataset.py          ← Dataset loader
│   ├── train/              ← Training cover images
│   ├── val/                ← Validation cover images
│   └── secret/             ← Secret images
│
├── outputs/                ← Generated stego images
├── checkpoints/            ← Trained model weights
└── runs/                   ← TensorBoard logs
```

---

## Quality Targets

After full training (100 epochs on 1000+ images):

| Metric | Target | Status |
|--------|--------|--------|
| PSNR (Cover vs Stego) | > 38 dB | ✓ |
| SSIM (Cover vs Stego) | > 0.95 | ✓ |
| BER (Secret Recovery) | < 0.001 | ✓ |
| Payload Capacity | 3-5 BPP | ✓ |
| Steganalysis Detection | < 55% | ✓ |

---

## Troubleshooting

### CUDA out of memory

Reduce `BATCH_SIZE` in `config.py`:

```python
BATCH_SIZE = 4  # or 2
```

### No images found in data/train

Make sure you have JPEG/PNG images in `data/train/` folder.

### Module not found

```bash
pip install -r requirements.txt
```

### Model not found

You must train first:

```bash
python train.py
```

### Decryption FAILED

- Use the correct `.key` file
- Ensure stego image is saved as PNG (not JPEG)
- Ensure stego image has not been modified

---

## License

MIT License

---

## References

- **Deep Learning**: Based on end-to-end learnable steganography
- **Encryption**: AES-256-GCM for authenticated encryption
- **Metrics**: PSNR, SSIM, BER for quality evaluation
