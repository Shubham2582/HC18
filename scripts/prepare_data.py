# prepare_data.py
import os
import shutil
import numpy as np
import cv2
from pathlib import Path
import sys
import pandas as pd

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from configs.config import *

def main():
    """
    Prepare data for training and testing.
    """
    # Create directories
    print("Creating directories...")
    os.makedirs(RAW_DATA_DIR / "training/images", exist_ok=True)
    os.makedirs(RAW_DATA_DIR / "training/masks", exist_ok=True)
    os.makedirs(RAW_DATA_DIR / "testing/images", exist_ok=True)
    os.makedirs(RAW_DATA_DIR / "csv", exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Print the actual paths being searched
    print(f"Training images path: {TRAINING_IMAGES_DIR}")
    print(f"Training masks path: {TRAINING_MASKS_DIR}")
    print(f"Testing images path: {TESTING_IMAGES_DIR}")
    
    # Check if required CSV files exist
    training_csv_exists = os.path.exists(TRAINING_CSV)
    testing_csv_exists = os.path.exists(TESTING_CSV)
    
    if not training_csv_exists or not testing_csv_exists:
        print("Missing CSV files. Please ensure the following files exist:")
        if not training_csv_exists:
            print(f"  - {TRAINING_CSV}")
        if not testing_csv_exists:
            print(f"  - {TESTING_CSV}")
    
    # Check if image directories have content - ADJUST PATTERNS TO MATCH YOUR FILES
    train_images = list(TRAINING_IMAGES_DIR.glob("*_HC.png"))
    # Use the same pattern for masks as they have the same naming convention
    train_masks = list(TRAINING_MASKS_DIR.glob("*_HC.png"))
    test_images = list(TESTING_IMAGES_DIR.glob("*_HC.png"))
    
    print(f"Found {len(train_images)} training images")
    print(f"Found {len(train_masks)} training masks")
    print(f"Found {len(test_images)} test images")
    
    if len(train_images) == 0 or len(train_masks) == 0 or len(test_images) == 0:
        print("Missing image files. Please check your dataset directory structure.")
        return
    
    # Create solid masks (since your masks are already solid, we'll create copies as _HC_Solid.png)
    print("Creating solid masks...")
    solid_masks_created = 0
    
    for mask_path in train_masks:
        # Determine solid mask path
        solid_path = mask_path.parent / mask_path.name.replace("_HC.png", "_HC_Solid.png")
        
        # Skip if solid mask already exists
        if solid_path.exists():
            continue
        
        # Copy existing mask as solid mask
        shutil.copy2(mask_path, solid_path)
        solid_masks_created += 1
    
    print(f"Created {solid_masks_created} solid masks")
    
    # Analyze dataset if CSV files exist
    if training_csv_exists and testing_csv_exists:
        print("Analyzing dataset...")
        train_csv = pd.read_csv(TRAINING_CSV)
        test_csv = pd.read_csv(TESTING_CSV)
        
        # Print statistics
        print("Dataset Statistics:")
        print(f"  Training Images: {len(train_images)}")
        print(f"  Testing Images: {len(test_images)}")
        print(f"  Training Pixel Size Range: {train_csv['pixel size (mm)'].min():.3f} - {train_csv['pixel size (mm)'].max():.3f} mm")
        print(f"  Testing Pixel Size Range: {test_csv['pixel size (mm)'].min():.3f} - {test_csv['pixel size (mm)'].max():.3f} mm")
        
        if 'head circumference (mm)' in train_csv.columns:
            print(f"  Head Circumference Range: {train_csv['head circumference (mm)'].min():.1f} - {train_csv['head circumference (mm)'].max():.1f} mm")
            print(f"  Mean Head Circumference: {train_csv['head circumference (mm)'].mean():.1f} mm")
        
        # Determine gestational age distribution (estimated)
        pixel_size_bins = [0, 0.13, 0.25, 0.4]  # Approximate boundaries for trimesters
        train_trimester_counts = pd.cut(train_csv['pixel size (mm)'], pixel_size_bins, labels=['3rd', '2nd', '1st']).value_counts()
        test_trimester_counts = pd.cut(test_csv['pixel size (mm)'], pixel_size_bins, labels=['3rd', '2nd', '1st']).value_counts()
        
        print("\nEstimated Trimester Distribution:")
        print("  Training Set:")
        for trimester, count in train_trimester_counts.items():
            print(f"    {trimester} Trimester: {count} ({count/len(train_csv)*100:.1f}%)")
        
        print("  Testing Set:")
        for trimester, count in test_trimester_counts.items():
            print(f"    {trimester} Trimester: {count} ({count/len(test_csv)*100:.1f}%)")
    
    print("Data preparation completed!")

if __name__ == "__main__":
    main()