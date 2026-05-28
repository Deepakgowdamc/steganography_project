"""
Hide a secret inside a cover image using trained neural networks.

Usage:
    python hide.py --cover path/to/cover.jpg \
                   --secret path/to/secret.txt \
                   --output path/to/stego.png \
                   --key_out path/to/key.key
"""

import torch
import argparse
import os

from config import DEVICE, IMAGE_SIZE, CHECKPOINT_DIR
from models.networks import PreparationNetwork, HidingNetwork, RevealNetwork
from utils.encryption import AESEncryption
from utils.image_utils import ImageUtils


def main():
    parser = argparse.ArgumentParser(description="Hide secret in cover image")
    parser.add_argument('--cover', required=True, help='Path to cover image')
    parser.add_argument('--secret', required=True, help='Path to secret file')
    parser.add_argument('--output', required=True, help='Output stego image path')
    parser.add_argument('--key_out', required=True, help='Output AES key path')
    parser.add_argument('--checkpoint', default=os.path.join(CHECKPOINT_DIR, 'best_model.pth'),
                       help='Path to checkpoint')
    
    args = parser.parse_args()
    
    print("="*50)
    print("  Hiding Secret in Cover Image")
    print(f"  Device: {DEVICE}")
    print("="*50)
    
    # Load models
    print(f"\nLoading model from: {args.checkpoint}")
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found at {args.checkpoint}")
        print("Please train the model first: python train.py")
        return
    
    checkpoint = torch.load(args.checkpoint, map_location=DEVICE)
    prep_net = PreparationNetwork().to(DEVICE)
    hiding_net = HidingNetwork().to(DEVICE)
    reveal_net = RevealNetwork().to(DEVICE)
    
    prep_net.load_state_dict(checkpoint['prep_net'])
    hiding_net.load_state_dict(checkpoint['hiding_net'])
    reveal_net.load_state_dict(checkpoint['reveal_net'])
    
    prep_net.eval()
    hiding_net.eval()
    reveal_net.eval()
    
    # Read secret
    print(f"\nReading secret file: {args.secret}")
    with open(args.secret, 'rb') as f:
        secret_data = f.read()
    print(f"Secret size: {len(secret_data)} bytes")
    
    # Encrypt secret
    print("\nEncrypting secret with AES-256-GCM...")
    key = AESEncryption.generate_key()
    encrypted_data = AESEncryption.encrypt(secret_data, key)
    print(f"Encrypted size: {len(encrypted_data)} bytes (nonce+tag+ciphertext)")
    
    # Load cover image
    print(f"\nLoading cover image: {args.cover}")
    cover = ImageUtils.load_image(args.cover, size=(IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
    print(f"Cover shape: {cover.shape}")
    
    # Convert encrypted data to tensor
    # Pad to match image size
    max_bytes = IMAGE_SIZE * IMAGE_SIZE * 3 // 8  # Max bytes that can fit
    if len(encrypted_data) > max_bytes:
        print(f"WARNING: Encrypted data ({len(encrypted_data)}B) exceeds capacity ({max_bytes}B)")
        print("Using truncated secret...")
        encrypted_data = encrypted_data[:max_bytes]
    
    # Pad encrypted data
    padded_data = encrypted_data + b'\x00' * (max_bytes - len(encrypted_data))
    
    # Convert to tensor
    secret_np = np.frombuffer(padded_data, dtype=np.uint8).astype(np.float32) / 255.0
    secret_np = 2 * secret_np - 1  # [-1, 1]
    secret_tensor = torch.from_numpy(secret_np).reshape(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(DEVICE)
    
    # Hide secret
    print("\nHiding secret in cover image...")
    with torch.no_grad():
        prep_secret = prep_net(secret_tensor)
        stego = hiding_net(cover, prep_secret)
        revealed = reveal_net(stego)
    
    # Compute quality metrics
    psnr = ImageUtils.psnr(cover, stego)
    ssim = ImageUtils.ssim(cover, stego)
    
    print(f"\nQuality Metrics:")
    print(f"  PSNR: {psnr:.2f} dB (target > 38 dB)")
    print(f"  SSIM: {ssim:.4f} (target > 0.95)")
    
    if psnr >= 38 and ssim >= 0.95:
        print(f"  ✓ Hiding successful — imperceptible quality")
    else:
        print(f"  ⚠ Warning: Quality metrics below target")
    
    # Save stego image
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    ImageUtils.save_image(stego, args.output)
    print(f"\nStego image saved to: {args.output}")
    
    # Save AES key
    os.makedirs(os.path.dirname(args.key_out), exist_ok=True)
    with open(args.key_out, 'wb') as f:
        f.write(key)
    print(f"AES-256 key saved to: {args.key_out}")
    print(f"\nIMPORTANT: Keep the key file safe.")
    print(f"Without it, the secret CANNOT be recovered.")


if __name__ == "__main__":
    import numpy as np
    main()
