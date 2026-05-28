"""
Configuration file for steganography project.
All settings in one place.
"""

import os
import torch

# Device settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Training settings
BATCH_SIZE = 8
EPOCHS = 100
LEARNING_RATE = 1e-4
IMAGE_SIZE = 256

# Data paths
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
SECRET_DIR = os.path.join(DATA_DIR, "secret")

# Output paths
OUTPUT_DIR = "outputs"
CHECKPOINT_DIR = "checkpoints"
TENSORBOARD_DIR = "runs"

# Create directories if they don't exist
for directory in [TRAIN_DIR, VAL_DIR, SECRET_DIR, OUTPUT_DIR, CHECKPOINT_DIR, TENSORBOARD_DIR]:
    os.makedirs(directory, exist_ok=True)

# Model settings
HIDDEN_CHANNELS = 64
RESBLOCKS = 4

# Loss weights
MSE_WEIGHT = 1.0
SSIM_WEIGHT = 0.5
VGG_WEIGHT = 0.1
ADVERSARIAL_WEIGHT = 0.01

# Encryption settings
AES_KEY_SIZE = 32  # 256-bit key

# Evaluation settings
TARGET_PSNR = 38.0  # dB
TARGET_SSIM = 0.95
TARGET_BER = 0.001  # Bit Error Rate
