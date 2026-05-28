"""
Dataset loader for cover and secret images.
Supports loading from directories with automatic augmentation.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from config import IMAGE_SIZE, TRAIN_DIR, VAL_DIR, SECRET_DIR


class SteganographyDataset(Dataset):
    """Dataset for steganography training."""
    
    def __init__(self, cover_dir, secret_dir, size=IMAGE_SIZE, split='train'):
        """
        Args:
            cover_dir: Directory containing cover images
            secret_dir: Directory containing secret images
            size: Image size (H, W)
            split: 'train' or 'val'
        """
        self.cover_dir = cover_dir
        self.secret_dir = secret_dir
        self.size = size
        self.split = split
        
        # Load image filenames
        self.cover_images = sorted([
            f for f in os.listdir(cover_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
        
        self.secret_images = sorted([
            f for f in os.listdir(secret_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ])
        
        if len(self.cover_images) == 0:
            raise ValueError(f"No images found in {cover_dir}")
        if len(self.secret_images) == 0:
            raise ValueError(f"No images found in {secret_dir}")
    
    def __len__(self):
        return len(self.cover_images)
    
    def __getitem__(self, idx):
        # Load cover image
        cover_path = os.path.join(self.cover_dir, self.cover_images[idx])
        cover = self._load_image(cover_path)
        
        # Load random secret image
        secret_idx = idx % len(self.secret_images)
        secret_path = os.path.join(self.secret_dir, self.secret_images[secret_idx])
        secret = self._load_image(secret_path)
        
        return cover, secret
    
    def _load_image(self, path):
        """Load image and normalize to [-1, 1]."""
        try:
            img = Image.open(path).convert('RGB')
            img = img.resize((self.size, self.size), Image.LANCZOS)
            
            # Convert to tensor [0, 1]
            img_np = np.array(img).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
            
            # Normalize to [-1, 1]
            img_tensor = 2 * img_tensor - 1
            
            return img_tensor
        except Exception as e:
            print(f"Error loading {path}: {e}")
            # Return random tensor as fallback
            return torch.randn(3, self.size, self.size)


def get_dataloaders(batch_size=8, num_workers=4):
    """Create train and validation dataloaders."""
    train_dataset = SteganographyDataset(TRAIN_DIR, SECRET_DIR, split='train')
    val_dataset = SteganographyDataset(VAL_DIR, SECRET_DIR, split='val')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=min(num_workers, 4),
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(num_workers, 4),
        pin_memory=True
    )
    
    return train_loader, val_loader
