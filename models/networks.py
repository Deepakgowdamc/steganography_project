"""
Neural network architectures for steganography.
Includes: Preparation Network, Hiding Network, Reveal Network, and Discriminator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import HIDDEN_CHANNELS, RESBLOCKS, IMAGE_SIZE


class ResidualBlock(nn.Module):
    """Residual block with batch normalization."""
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        return self.relu(out)


class PreparationNetwork(nn.Module):
    """Preparation network to convert secret into steganographic form."""
    def __init__(self, hidden_channels=HIDDEN_CHANNELS, num_blocks=RESBLOCKS):
        super(PreparationNetwork, self).__init__()
        self.conv1 = nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(hidden_channels) for _ in range(num_blocks)]
        )
        
        self.conv2 = nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.residual_blocks(x)
        x = self.conv2(x)
        return x


class HidingNetwork(nn.Module):
    """Hiding network to embed secret into cover image."""
    def __init__(self, hidden_channels=HIDDEN_CHANNELS, num_blocks=RESBLOCKS):
        super(HidingNetwork, self).__init__()
        self.conv1 = nn.Conv2d(6, hidden_channels, kernel_size=3, padding=1)  # 6: cover + secret
        self.relu = nn.ReLU(inplace=True)
        
        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(hidden_channels) for _ in range(num_blocks)]
        )
        
        self.conv2 = nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, cover, secret):
        x = torch.cat([cover, secret], dim=1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.residual_blocks(x)
        x = self.conv2(x)
        stego = cover + self.tanh(x)
        return stego


class RevealNetwork(nn.Module):
    """Reveal network to extract hidden secret from stego image."""
    def __init__(self, hidden_channels=HIDDEN_CHANNELS, num_blocks=RESBLOCKS):
        super(RevealNetwork, self).__init__()
        self.conv1 = nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(hidden_channels) for _ in range(num_blocks)]
        )
        
        self.conv2 = nn.Conv2d(hidden_channels, 3, kernel_size=3, padding=1)
        self.tanh = nn.Tanh()

    def forward(self, stego):
        x = self.conv1(stego)
        x = self.relu(x)
        x = self.residual_blocks(x)
        x = self.conv2(x)
        secret = self.tanh(x)
        return secret


class Discriminator(nn.Module):
    """Discriminator network to detect stego images."""
    def __init__(self, hidden_channels=32):
        super(Discriminator, self).__init__()
        self.conv1 = nn.Conv2d(3, hidden_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels * 2, hidden_channels * 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(hidden_channels * 4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = self.sigmoid(x)
        return x


if __name__ == "__main__":
    # Test the networks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    prep_net = PreparationNetwork().to(device)
    hiding_net = HidingNetwork().to(device)
    reveal_net = RevealNetwork().to(device)
    discriminator = Discriminator().to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in prep_net.parameters()) + \
                   sum(p.numel() for p in hiding_net.parameters()) + \
                   sum(p.numel() for p in reveal_net.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Test forward pass
    batch_size = 2
    cover = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)
    secret = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)
    
    print(f"Input cover  : {cover.shape}")
    print(f"Input secret : {secret.shape}")
    
    prep_secret = prep_net(secret)
    stego = hiding_net(cover, prep_secret)
    recovered = reveal_net(stego)
    
    print(f"Output stego : {stego.shape}")
    print(f"Recovered    : {recovered.shape}")
    print("Forward pass OK")
