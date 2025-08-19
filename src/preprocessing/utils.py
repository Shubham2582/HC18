# src/preprocessing/utils.py
import os
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from configs.config import *

# Import C++ module
try:
    from preprocessing import create_solid_mask
except ImportError:
    print("WARNING: C++ preprocessing module not found. Using Python fallback.")
    
    # Python fallback for creating solid masks
    def create_solid_mask(outline):
        # Convert to binary
        _, binary = cv2.threshold(outline, 10, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create filled mask
        solid_mask = np.zeros_like(outline)
        
        # Fill the largest contour
        if contours:
            # Find largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            cv2.drawContours(solid_mask, [largest_contour], 0, 255, cv2.FILLED)
        
        return solid_mask

def prepare_solid_masks():
    """
    Create solid masks from annotation masks if they don't exist.
    """
    # Get all annotation masks
    annotation_files = [f for f in os.listdir(TRAINING_MASKS_DIR) if f.endswith('_HC_Annotation.png')]
    
    # Create solid masks
    for annotation_file in annotation_files:
        solid_file = annotation_file.replace('_HC_Annotation.png', '_HC_Solid.png')
        solid_path = os.path.join(TRAINING_MASKS_DIR, solid_file)
        
        # Check if solid mask already exists
        if os.path.exists(solid_path):
            continue
        
        # Load annotation mask
        annotation_path = os.path.join(TRAINING_MASKS_DIR, annotation_file)
        annotation = cv2.imread(annotation_path, cv2.IMREAD_GRAYSCALE)
        
        # Create solid mask
        solid_mask = create_solid_mask(annotation)
        
        # Save solid mask
        cv2.imwrite(solid_path, solid_mask)
    
    print(f"Created solid masks for {len(annotation_files)} images")

def analyze_dataset():
    """
    Analyze the dataset and print statistics.
    """
    # Load CSV files
    train_csv = pd.read_csv(TRAINING_CSV)
    test_csv = pd.read_csv(TESTING_CSV)
    
    # Count images
    train_images = len([f for f in os.listdir(TRAINING_IMAGES_DIR) if f.endswith('_HC.png')])
    test_images = len([f for f in os.listdir(TESTING_IMAGES_DIR) if f.endswith('_HC.png')])
    
    # Print statistics
    print("Dataset Statistics:")
    print(f"  Training Images: {train_images}")
    print(f"  Testing Images: {test_images}")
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

if __name__ == "__main__":
    prepare_solid_masks()
    analyze_dataset()