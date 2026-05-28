"""
Extract hidden secret from stego image using trained neural networks.

Usage:
    python reveal.py --stego path/to/stego.png \
                     --key path/to/key.key \
                     --output path/to/recovered_secret.txt
"""

import torch
import argparse
import os
import numpy as np

from config import DEVICE, IMAGE_SIZE, CHECKPOINT_DIR
from models.networks import PreparationNetwork, HidingNetwork, RevealNetwork
from utils.encryption import AESEncryption
from utils.image_utils import ImageUtils


def main():
    parser = argparse.ArgumentParser(description="Reveal secret from stego image")
    parser.add_argument('--stego', required=True, help='Path to stego image')
    parser.add_argument('--key', required=True, help='Path to AES key file')
    parser.add_argument('--output', required=True, help='Output recovered secret path')
    parser.add_argument('--checkpoint', default=os.path.join(CHECKPOINT_DIR, 'best_model.pth'),
                       help='Path to checkpoint')
    
    args = parser.parse_args()
    
    print("="*50)
    print("  Revealing Secret from Stego Image")
    print(f"  Device: {DEVICE}")
    print("="*50)
    
    # Load models
    print(f"\nLoading model from: {args.checkpoint}")
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found at {args.checkpoint}")
        print("Please train the model first: python train.py")
        return
    
    checkpoint = torch.load(args.checkpoint, map_location=DEVICE)
    reveal_net = RevealNetwork().to(DEVICE)
    reveal_net.load_state_dict(checkpoint['reveal_net'])
    reveal_net.eval()
    
    # Load AES key
    print(f"\nLoading AES key from: {args.key}")
    if not os.path.exists(args.key):
        print(f"ERROR: Key file not found at {args.key}")
        return
    
    with open(args.key, 'rb') as f:
        key = f.read()
    print(f"Key size: {len(key)} bytes")
    
    # Load stego image
    print(f"\nLoading stego image: {args.stego}")
    stego = ImageUtils.load_image(args.stego, size=(IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
    print(f"Stego shape: {stego.shape}")
    
    # Extract secret
    print("\nExtracting secret from stego image...")
    with torch.no_grad():
        revealed = reveal_net(stego)
    
    # Convert tensor to bytes
    revealed_np = revealed[0].permute(1, 2, 0).cpu().detach().numpy()
    revealed_np = (revealed_np + 1) / 2  # [-1, 1] -> [0, 1]
    revealed_np = np.clip(revealed_np * 255, 0, 255).astype(np.uint8)
    recovered_bytes = revealed_np.flatten().tobytes()
    
    # Decrypt
    print("\nDecrypting with AES-256-GCM...")
    try:
        secret_data = AESEncryption.decrypt(recovered_bytes, key)
        print(f"✓ Decryption successful!")
        print(f"Recovered: {len(secret_data)} bytes")
    except Exception as e:
        print(f"✗ Decryption FAILED: {e}")
        return
    
    # Save recovered secret
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'wb') as f:
        f.write(secret_data)
    print(f"\nRecovered secret saved to: {args.output}")
    
    # Show preview
    try:
        preview = secret_data.decode('utf-8', errors='ignore')[:200]
        print(f"\nPreview (first 200 chars):")
        print(preview)
    except:
        pass


if __name__ == "__main__":
    main()
