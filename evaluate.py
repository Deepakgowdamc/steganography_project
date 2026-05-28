"""
Evaluate quality metrics of steganography system.

Usage:
    # Basic evaluation
    python evaluate.py --cover data/val/cover.jpg --stego outputs/stego.png
    
    # Full evaluation with secret recovery
    python evaluate.py --cover data/val/cover.jpg \
                       --stego outputs/stego.png \
                       --secret data/secret/secret.png \
                       --recovered outputs/recovered.png
"""

import torch
import argparse
import os

from config import DEVICE, IMAGE_SIZE, TARGET_PSNR, TARGET_SSIM, TARGET_BER
from utils.image_utils import ImageUtils


def main():
    parser = argparse.ArgumentParser(description="Evaluate steganography quality")
    parser.add_argument('--cover', required=True, help='Path to cover image')
    parser.add_argument('--stego', required=True, help='Path to stego image')
    parser.add_argument('--secret', default=None, help='Path to original secret image')
    parser.add_argument('--recovered', default=None, help='Path to recovered secret image')
    
    args = parser.parse_args()
    
    print("="*55)
    print("  Evaluation Report")
    print("="*55)
    
    # Load images
    print("\nLoading images...")
    cover = ImageUtils.load_image(args.cover, size=(IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
    stego = ImageUtils.load_image(args.stego, size=(IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
    
    print(f"Cover shape: {cover.shape}")
    print(f"Stego shape: {stego.shape}")
    
    # Evaluate hiding quality
    print("\n1. Hiding Quality (Cover vs Stego)")
    psnr = ImageUtils.psnr(cover, stego)
    ssim = ImageUtils.ssim(cover, stego)
    
    psnr_pass = "✓ PASS" if psnr >= TARGET_PSNR else "✗ FAIL"
    ssim_pass = "✓ PASS" if ssim >= TARGET_SSIM else "✗ FAIL"
    
    print(f"   PSNR : {psnr:.4f} dB   {psnr_pass} (target > {TARGET_PSNR} dB)")
    print(f"   SSIM : {ssim:.4f}        {ssim_pass} (target > {TARGET_SSIM})")
    
    # Evaluate secret recovery if provided
    if args.secret and args.recovered:
        print("\n2. Secret Recovery (Original vs Recovered)")
        secret = ImageUtils.load_image(args.secret, size=(IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
        recovered = ImageUtils.load_image(args.recovered, size=(IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)
        
        secret_psnr = ImageUtils.psnr(secret, recovered)
        secret_ssim = ImageUtils.ssim(secret, recovered)
        ber = ImageUtils.ber(secret, recovered)
        
        ber_pass = "✓ PASS" if ber <= TARGET_BER else "✗ FAIL"
        
        print(f"   PSNR : {secret_psnr:.4f} dB")
        print(f"   SSIM : {secret_ssim:.4f}")
        print(f"   BER  : {ber:.6f}   {ber_pass} (target < {TARGET_BER})")
    
    # Capacity analysis
    print("\n3. Embedding Capacity")
    pixels = IMAGE_SIZE * IMAGE_SIZE
    bpp_target = 3.0  # bits per pixel
    max_payload_bits = int(pixels * bpp_target)
    max_payload_bytes = max_payload_bits // 8
    
    print(f"   Image size    : {IMAGE_SIZE}×{IMAGE_SIZE} = {pixels:,} pixels")
    print(f"   Target BPP    : {bpp_target}")
    print(f"   Max payload   : {max_payload_bits:,} bits = {max_payload_bytes:,} bytes")
    
    # Overall assessment
    print("\n" + "="*55)
    
    hiding_pass = (psnr >= TARGET_PSNR) and (ssim >= TARGET_SSIM)
    
    if args.secret and args.recovered:
        recovery_pass = ber <= TARGET_BER
        overall_pass = hiding_pass and recovery_pass
    else:
        overall_pass = hiding_pass
    
    if overall_pass:
        print("  Overall : ✓ All targets met")
    else:
        print("  Overall : ⚠ Some targets not met")
    
    print("="*55)


if __name__ == "__main__":
    main()
