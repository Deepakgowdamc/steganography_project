"""
Training script for steganography networks.
Trains: Preparation Network, Hiding Network, Reveal Network, and Discriminator.
"""

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import time
import os

from config import (
    DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, IMAGE_SIZE,
    CHECKPOINT_DIR, TENSORBOARD_DIR, TARGET_PSNR, TARGET_SSIM
)
from models.networks import PreparationNetwork, HidingNetwork, RevealNetwork, Discriminator
from models.losses import JointLoss
from data.dataset import get_dataloaders
from utils.image_utils import ImageUtils


def train_epoch(train_loader, prep_net, hiding_net, reveal_net, discriminator,
               joint_loss, opt_gen, opt_dis, epoch, writer):
    """Train for one epoch."""
    prep_net.train()
    hiding_net.train()
    reveal_net.train()
    discriminator.train()
    
    total_loss = 0
    total_psnr = 0
    total_ssim = 0
    num_batches = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{EPOCHS}]")
    
    for batch_idx, (cover, secret) in enumerate(progress_bar):
        cover = cover.to(DEVICE)
        secret = secret.to(DEVICE)
        
        # Forward pass
        prep_secret = prep_net(secret)
        stego = hiding_net(cover, prep_secret)
        revealed = reveal_net(stego)
        
        # Generator loss
        gen_loss, mse, ssim = joint_loss.hiding_loss(cover, stego, secret, revealed, discriminator)
        
        opt_gen.zero_grad()
        gen_loss.backward()
        opt_gen.step()
        
        # Discriminator loss
        dis_loss = joint_loss.discriminator_loss(cover, stego)
        
        opt_dis.zero_grad()
        dis_loss.backward()
        opt_dis.step()
        
        # Compute PSNR
        psnr = ImageUtils.psnr(cover, stego)
        
        total_loss += gen_loss.item()
        total_psnr += psnr
        total_ssim += ssim
        num_batches += 1
        
        # Update progress bar
        progress_bar.set_postfix({
            'Loss': f"{gen_loss.item():.4f}",
            'PSNR': f"{psnr:.2f} dB",
            'SSIM': f"{ssim:.4f}"
        })
        
        # Log to tensorboard
        if batch_idx % 10 == 0:
            writer.add_scalar('Train/Gen_Loss', gen_loss.item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Train/Dis_Loss', dis_loss.item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Train/PSNR', psnr, epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Train/SSIM', ssim, epoch * len(train_loader) + batch_idx)
    
    avg_loss = total_loss / num_batches
    avg_psnr = total_psnr / num_batches
    avg_ssim = total_ssim / num_batches
    
    return avg_loss, avg_psnr, avg_ssim


def validate(val_loader, prep_net, hiding_net, reveal_net, epoch, writer):
    """Validate the model."""
    prep_net.eval()
    hiding_net.eval()
    reveal_net.eval()
    
    total_psnr = 0
    total_ssim = 0
    num_batches = 0
    
    with torch.no_grad():
        for cover, secret in val_loader:
            cover = cover.to(DEVICE)
            secret = secret.to(DEVICE)
            
            prep_secret = prep_net(secret)
            stego = hiding_net(cover, prep_secret)
            revealed = reveal_net(stego)
            
            psnr = ImageUtils.psnr(cover, stego)
            ssim = ImageUtils.ssim(cover, stego)
            
            total_psnr += psnr
            total_ssim += ssim
            num_batches += 1
    
    avg_psnr = total_psnr / num_batches
    avg_ssim = total_ssim / num_batches
    
    writer.add_scalar('Val/PSNR', avg_psnr, epoch)
    writer.add_scalar('Val/SSIM', avg_ssim, epoch)
    
    return avg_psnr, avg_ssim


def main():
    """Main training loop."""
    print("="*50)
    print("  Steganography Training")
    print("="*50)
    print(f"Device: {DEVICE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print("="*50)
    
    # Load data
    print("\nLoading datasets...")
    train_loader, val_loader = get_dataloaders(batch_size=BATCH_SIZE)
    print(f"Dataset loaded:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Create models
    print("\nCreating models...")
    prep_net = PreparationNetwork().to(DEVICE)
    hiding_net = HidingNetwork().to(DEVICE)
    reveal_net = RevealNetwork().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    
    # Loss and optimizer
    joint_loss = JointLoss()
    opt_gen = optim.Adam(
        list(prep_net.parameters()) + list(hiding_net.parameters()) + list(reveal_net.parameters()),
        lr=LEARNING_RATE
    )
    opt_dis = optim.Adam(discriminator.parameters(), lr=LEARNING_RATE)
    
    # TensorBoard
    writer = SummaryWriter(TENSORBOARD_DIR)
    
    best_psnr = 0
    
    print("\nStarting training...")
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        epoch_start = time.time()
        
        # Train
        avg_loss, avg_psnr, avg_ssim = train_epoch(
            train_loader, prep_net, hiding_net, reveal_net, discriminator,
            joint_loss, opt_gen, opt_dis, epoch, writer
        )
        
        # Validate
        val_psnr, val_ssim = validate(val_loader, prep_net, hiding_net, reveal_net, epoch, writer)
        
        epoch_time = time.time() - epoch_start
        
        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
        print(f"  Train: Loss={avg_loss:.4f}, PSNR={avg_psnr:.2f} dB, SSIM={avg_ssim:.4f}")
        print(f"  Val:   PSNR={val_psnr:.2f} dB, SSIM={val_ssim:.4f}")
        print(f"  Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            checkpoint = {
                'prep_net': prep_net.state_dict(),
                'hiding_net': hiding_net.state_dict(),
                'reveal_net': reveal_net.state_dict(),
                'discriminator': discriminator.state_dict(),
                'epoch': epoch,
                'psnr': val_psnr,
                'ssim': val_ssim
            }
            os.makedirs(CHECKPOINT_DIR, exist_ok=True)
            torch.save(checkpoint, os.path.join(CHECKPOINT_DIR, 'best_model.pth'))
            print(f"  ✓ Best model saved (PSNR: {val_psnr:.2f} dB)")
    
    total_time = time.time() - start_time
    print(f"\nTraining complete!")
    print(f"Best PSNR: {best_psnr:.2f} dB")
    print(f"Total time: {total_time/3600:.1f} hours")
    writer.close()


if __name__ == "__main__":
    main()
