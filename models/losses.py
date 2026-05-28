"""
Loss functions for steganography training.
Includes: MSE, SSIM, VGG perceptual loss, and adversarial loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from config import MSE_WEIGHT, SSIM_WEIGHT, VGG_WEIGHT, ADVERSARIAL_WEIGHT


class SSIMLoss(nn.Module):
    """Structural Similarity Index (SSIM) Loss."""
    def __init__(self, window_size=11, sigma=1.5):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.sigma = sigma
        
        # Create Gaussian window
        x = torch.arange(window_size).float() - window_size // 2
        gauss = torch.exp(-x.pow(2.0) / (2 * sigma ** 2))
        self.window = gauss / gauss.sum()

    def forward(self, x, y):
        # Expand for 2D convolution
        window = self.window.view(1, 1, -1, 1) * self.window.view(1, 1, 1, -1)
        window = window.repeat(x.size(1), 1, 1, 1).to(x.device)
        
        mu_x = F.conv2d(x, window, padding=self.window_size // 2, groups=x.size(1))
        mu_y = F.conv2d(y, window, padding=self.window_size // 2, groups=y.size(1))
        
        mu_x_sq = mu_x ** 2
        mu_y_sq = mu_y ** 2
        mu_xy = mu_x * mu_y
        
        sigma_x_sq = F.conv2d(x ** 2, window, padding=self.window_size // 2, groups=x.size(1)) - mu_x_sq
        sigma_y_sq = F.conv2d(y ** 2, window, padding=self.window_size // 2, groups=y.size(1)) - mu_y_sq
        sigma_xy = F.conv2d(x * y, window, padding=self.window_size // 2, groups=x.size(1)) - mu_xy
        
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        
        ssim = (2 * mu_xy + c2) / (mu_x_sq + mu_y_sq + c2) * (2 * sigma_xy + c2) / (sigma_x_sq + sigma_y_sq + c2)
        return 1 - ssim.mean()


class VGGPerceptualLoss(nn.Module):
    """VGG19 Perceptual Loss for high-level feature matching."""
    def __init__(self, layer='relu5_4'):
        super(VGGPerceptualLoss, self).__init__()
        vgg = models.vgg19(pretrained=True)
        
        # Layer mapping
        layer_name_mapping = {
            'relu1_2': 3,
            'relu2_2': 8,
            'relu3_4': 17,
            'relu4_4': 26,
            'relu5_4': 35
        }
        
        max_layer = layer_name_mapping.get(layer, 35)
        self.features = nn.Sequential(*list(vgg.features.children())[:max_layer])
        
        # Freeze parameters
        for param in self.features.parameters():
            param.requires_grad = False
    
    def forward(self, x, y):
        # Normalize for VGG
        x = (x + 1) / 2  # [-1, 1] -> [0, 1]
        y = (y + 1) / 2
        
        x_feat = self.features(x)
        y_feat = self.features(y)
        
        return F.mse_loss(x_feat, y_feat)


class JointLoss(nn.Module):
    """Combined loss function: MSE + SSIM + VGG + Adversarial."""
    def __init__(self):
        super(JointLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.ssim_loss = SSIMLoss()
        self.vgg_loss = VGGPerceptualLoss()
        self.bce_loss = nn.BCELoss()
    
    def hiding_loss(self, cover, stego, secret, revealed, discriminator, real_label=1.0):
        """
        Compute loss for hiding network:
        L = w_mse * MSE(cover, stego) + w_ssim * SSIM(cover, stego) +
            w_vgg * VGG(cover, stego) + w_adv * BCE(D(stego), 1)
        """
        # Reconstruction loss
        mse = self.mse_loss(cover, stego)
        ssim = self.ssim_loss(cover, stego)
        vgg = self.vgg_loss(cover, stego)
        
        # Adversarial loss
        d_output = discriminator(stego)
        real_labels = torch.ones_like(d_output) * real_label
        adv = self.bce_loss(d_output, real_labels)
        
        # Secret recovery loss
        secret_mse = self.mse_loss(secret, revealed)
        
        total_loss = (MSE_WEIGHT * mse + 
                     SSIM_WEIGHT * ssim + 
                     VGG_WEIGHT * vgg + 
                     ADVERSARIAL_WEIGHT * adv + 
                     0.5 * secret_mse)
        
        return total_loss, mse.item(), ssim.item()
    
    def discriminator_loss(self, cover, stego, real_label=1.0, fake_label=0.0):
        """
        Compute loss for discriminator:
        L = BCE(D(cover), 1) + BCE(D(stego), 0)
        """
        # Real images
        d_real = discriminator(cover)
        real_labels = torch.ones_like(d_real) * real_label
        loss_real = self.bce_loss(d_real, real_labels)
        
        # Fake images
        d_fake = discriminator(stego.detach())
        fake_labels = torch.zeros_like(d_fake) * fake_label
        loss_fake = self.bce_loss(d_fake, fake_labels)
        
        return loss_real + loss_fake
