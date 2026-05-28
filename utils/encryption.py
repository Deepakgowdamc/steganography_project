"""
AES-256-GCM encryption and decryption utilities.
Provides secure encryption for hiding secrets inside images.
"""

from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import os


class AESEncryption:
    """AES-256-GCM encryption/decryption handler."""
    
    @staticmethod
    def generate_key():
        """Generate a 256-bit (32-byte) AES key."""
        return get_random_bytes(32)
    
    @staticmethod
    def encrypt(data, key):
        """
        Encrypt data using AES-256-GCM.
        
        Returns: nonce (16 bytes) + tag (16 bytes) + ciphertext
        """
        cipher = AES.new(key, AES.MODE_GCM)
        nonce = cipher.nonce  # 16 bytes
        ciphertext, tag = cipher.encrypt_and_digest(data)
        
        # Return nonce + tag + ciphertext
        return nonce + tag + ciphertext
    
    @staticmethod
    def decrypt(encrypted_data, key):
        """
        Decrypt data using AES-256-GCM.
        
        Expected format: nonce (16 bytes) + tag (16 bytes) + ciphertext
        """
        nonce = encrypted_data[:16]
        tag = encrypted_data[16:32]
        ciphertext = encrypted_data[32:]
        
        cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
        try:
            data = cipher.decrypt_and_verify(ciphertext, tag)
            return data
        except ValueError:
            raise Exception("Decryption FAILED: Incorrect key or corrupted data")


if __name__ == "__main__":
    # Test encryption
    print("AES-256-GCM Test")
    
    key = AESEncryption.generate_key()
    print(f"Key (hex): {key.hex()}")
    
    original = b"Hello! This is a secret message from Vandana."
    print(f"Original  : {original}")
    
    encrypted = AESEncryption.encrypt(original, key)
    print(f"Encrypted : {len(encrypted)} bytes")
    print(f"  - Nonce (16B) | Tag (16B) | Ciphertext ({len(encrypted)-32}B)")
    
    decrypted = AESEncryption.decrypt(encrypted, key)
    print(f"Decrypted : {decrypted}")
    
    if original == decrypted:
        print("\nAES-256-GCM Test PASSED ✓")
    else:
        print("\nAES-256-GCM Test FAILED ✗")
