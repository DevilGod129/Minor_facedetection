"""
Data augmentation for face samples to improve recognition accuracy.
Generates variations of face images to expand training dataset.
"""

import cv2
import numpy as np
from typing import List


class FaceAugmenter:
    """Augment face samples with variations."""
    
    def __init__(self, enable_brightness=True, enable_rotation=True, 
                 enable_flip=False, enable_noise=True):
        """
        Initialize augmenter.
        
        Args:
            enable_brightness: Add brightness variations
            enable_rotation: Add slight rotations
            enable_flip: Add horizontal flip (use with caution)
            enable_noise: Add subtle noise
        """
        self.enable_brightness = enable_brightness
        self.enable_rotation = enable_rotation
        self.enable_flip = enable_flip
        self.enable_noise = enable_noise
    
    def augment(self, image: np.ndarray, num_variations: int = 5) -> List[np.ndarray]:
        """
        Generate augmented variations of face sample.
        
        Args:
            image: Original face image (numpy array)
            num_variations: Number of variations to generate (max 6)
            
        Returns:
            List of augmented images including original
        """
        # Ensure input is numpy array
        if not isinstance(image, np.ndarray):
            # Try to convert if it's a list or other type
            try:
                image = np.array(image)
            except Exception as e:
                print(f"Warning: Could not convert input to numpy array: {e}")
                return [image]  # Return original as-is
        
        # Make a proper copy
        image = image.copy()
        augmented = [image.copy()]  # Always include original
        
        if num_variations < 1:
            return augmented
        
        count = 1
        
        # Brightness variations
        if self.enable_brightness and count < num_variations:
            # Brighter (gentler: +5% vs +15%)
            brighter = cv2.convertScaleAbs(image, alpha=1.05, beta=5)
            augmented.append(brighter)
            count += 1
            
            if count < num_variations:
                # Darker (gentler: -5% vs -15%)
                darker = cv2.convertScaleAbs(image, alpha=0.95, beta=-5)
                augmented.append(darker)
                count += 1
        
        # Rotation variations
        if self.enable_rotation and count < num_variations:
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            
            # Slight left rotation
            if count < num_variations:
                M = cv2.getRotationMatrix2D(center, -3, 1.0)
                rotated_left = cv2.warpAffine(image, M, (w, h))
                augmented.append(rotated_left)
                count += 1
            
            # Slight right rotation
            if count < num_variations:
                M = cv2.getRotationMatrix2D(center, 3, 1.0)
                rotated_right = cv2.warpAffine(image, M, (w, h))
                augmented.append(rotated_right)
                count += 1
        
        # Subtle noise (reduced from 3 to 1.5)
        if self.enable_noise and count < num_variations:
            noise = np.random.normal(0, 1.5, image.shape).astype(np.uint8)
            noisy = cv2.add(image, noise)
            augmented.append(noisy)
            count += 1
        
        # Horizontal flip (use carefully - can confuse asymmetric features)
        if self.enable_flip and count < num_variations:
            flipped = cv2.flip(image, 1)
            augmented.append(flipped)
            count += 1
        
        return augmented[:num_variations + 1]  # +1 for original
    
    def augment_batch(self, images: List[np.ndarray], 
                      variations_per_image: int = 2) -> List[np.ndarray]:
        """
        Augment a batch of images.
        
        Args:
            images: List of face images
            variations_per_image: Variations to generate per image
            
        Returns:
            Expanded list with augmented samples
        """
        augmented_batch = []
        
        for image in images:
            augmented_batch.extend(self.augment(image, variations_per_image))
        
        return augmented_batch


def augment_face_sample(face_img: np.ndarray, num_variations: int = 3) -> List[np.ndarray]:
    """
    Quick function to augment a single face sample.
    
    Args:
        face_img: Face image to augment
        num_variations: Number of variations (default 3)
        
    Returns:
        List of augmented images
    """
    augmenter = FaceAugmenter(
        enable_brightness=True,
        enable_rotation=True,
        enable_flip=False,  # Disabled by default for faces
        enable_noise=True
    )
    return augmenter.augment(face_img, num_variations)
