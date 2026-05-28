"""
Image loading, saving, and metric computation utilities.
Includes: PSNR, SSIM, and image I/O functions.
"""

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import os


class ImageUtils:
    """Utilities for image processing and metrics."""
    
    @staticmethod
    def load_image(image_path, size=(256, 256), device='cpu'):
        """
        Load image and convert to tensor [-1, 1].
        
        Args:
            image_path: Path to image file
            size: Target size (H, W)
            device: torch device
        
        Returns:
            Tensor of shape (1, 3, H, W) in range [-1, 1]
        """
        img = Image.open(image_path).convert('RGB')
        img = img.resize(size, Image.LANCZOS)
        
        # Convert to tensor [0, 1]
        img_tensor = torch.from_numpy(np.array(img)).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        
        # Normalize to [-1, 1]
        img_tensor = 2 * img_tensor - 1
        
        return img_tensor.to(device)
    
    @staticmethod
    def save_image(tensor, output_path):
        """
        Save tensor as image file.
        
        Args:
            tensor: Tensor of shape (B, 3, H, W) in range [-1, 1]
            output_path: Path to save image
        """
        # Denormalize from [-1, 1] to [0, 1]
        tensor = (tensor + 1) / 2
        tensor = torch.clamp(tensor, 0, 1)
        
        # Convert to numpy
        img_np = tensor[0].permute(1, 2, 0).cpu().detach().numpy()
        img_np = (img_np * 255).astype(np.uint8)
        
        # Save
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(img_np).save(output_path)
    
    @staticmethod
    def psnr(img1, img2, max_val=2.0):  # [-1, 1] range
        """
        Compute Peak Signal-to-Noise Ratio (PSNR).
        
        Args:
            img1, img2: Tensors in range [-1, 1]
            max_val: Maximum value (2.0 for [-1, 1] range)
        
        Returns:
            PSNR in dB
        """
        mse = torch.mean((img1 - img2) ** 2)
        if mse == 0:
            return 100.0
        return 20 * torch.log10(max_val / torch.sqrt(mse)).item()
    
    @staticmethod
    def ssim(img1, img2, window_size=11, sigma=1.5):
        """
        Compute Structural Similarity Index (SSIM).
        
        Args:
            img1, img2: Tensors in range [-1, 1]
            window_size: Size of Gaussian window
            sigma: Standard deviation of Gaussian
        
        Returns:
            SSIM in range [0, 1]
        """
        # Normalize to [0, 1]
        img1 = (img1 + 1) / 2
        img2 = (img2 + 1) / 2
        
        # Create Gaussian window
        x = torch.arange(window_size).float() - window_size // 2
        gauss = torch.exp(-x.pow(2.0) / (2 * sigma ** 2))
        window = gauss / gauss.sum()
        
        # Expand for 2D convolution
        window = window.view(1, 1, -1, 1) * window.view(1, 1, 1, -1)
        window = window.repeat(img1.size(1), 1, 1, 1).to(img1.device)
        
        mu_x = F.conv2d(img1, window, padding=window_size // 2, groups=img1.size(1))
        mu_y = F.conv2d(img2, window, padding=window_size // 2, groups=img2.size(1))
        
        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y
        
        sigma_x_sq = F.conv2d(img1 ** 2, window, padding=window_size // 2, groups=img1.size(1)) - mu_x_sq
        sigma_y_sq = F.conv2d(img2 ** 2, window, padding=window_size // 2, groups=img2.size(1)) - mu_y_sq
        sigma_xy = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=img1.size(1)) - mu_xy
        
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        ssim_map = (2 * mu_xy + c2) / (mu_x_sq + mu_y_sq + c2) * (2 * sigma_xy + c2) / (sigma_x_sq + sigma_y_sq + c2)
        return ssim_map.mean().item()
    
    @staticmethod
    def ber(data1, data2):
        """
        Compute Bit Error Rate (BER).
        
        Args:
            data1, data2: Binary data or tensors
        
        Returns:
            BER (ratio of errors to total bits)
        """
        if isinstance(data1, torch.Tensor):
            data1 = data1.cpu().detach().numpy()
        if isinstance(data2, torch.Tensor):
            data2 = data2.cpu().detach().numpy()
        
        # Convert to binary
        data1_binary = (data1 > 0).astype(int)
        data2_binary = (data2 > 0).astype(int)
        
        errors = np.sum(data1_binary != data2_binary)
        total_bits = data1_binary.size
        
        return errors / total_bits if total_bits > 0 else 0
