import os
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from src.postprocessing.ellipse_fitting import (
    fit_ellipse, robust_ellipse_fitting, multi_scale_ellipse_fitting, 
    trimester_aware_ellipse_fitting
)
from configs.config import *

def visualize_ellipse_fitting(image_path, mask_path, pixel_size, methods=['standard', 'robust', 'multi_scale', 'trimester']):
    """Visualize different ellipse fitting methods on a single image"""
    # Load image and mask
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None:
        print(f"Failed to load image: {image_path}")
        return
    if mask is None:
        print(f"Failed to load mask: {mask_path}")
        return
    
    # Convert to binary mask
    binary_mask = (mask > 128).astype(np.uint8)
    
    # Create RGB image for visualization
    vis_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Get ground truth ellipse parameters from filename
    filename = os.path.basename(image_path)
    train_csv = pd.read_csv(TRAINING_CSV)
    gt_row = train_csv[train_csv['filename'] == filename]
    
    if not gt_row.empty:
        # Extract head circumference value if available
        hc_mm = gt_row['head circumference (mm)'].values[0] if 'head circumference (mm)' in gt_row.columns else None
        
        # Draw ground truth ellipse if available
        if hc_mm is not None:
            print(f"Ground Truth Head Circumference: {hc_mm:.2f} mm")
    
    # Apply different fitting methods
    results = {}
    colors = {
        'standard': (0, 255, 0),     # Green
        'robust': (255, 0, 0),       # Red
        'multi_scale': (0, 0, 255),  # Blue
        'trimester': (255, 255, 0)   # Yellow
    }
    
    for method in methods:
        # Apply ellipse fitting
        if method == 'standard':
            params = fit_ellipse(binary_mask, pixel_size)
        elif method == 'robust':
            params = robust_ellipse_fitting(binary_mask, pixel_size)
        elif method == 'multi_scale':
            params = multi_scale_ellipse_fitting(binary_mask, pixel_size)
        elif method == 'trimester':
            params = trimester_aware_ellipse_fitting(binary_mask, pixel_size, binary_mask.shape)
        
        # Skip if fitting failed
        if params['semi_axes_a_mm'] <= 0 or params['semi_axes_b_mm'] <= 0:
            print(f"{method.capitalize()} Method - Fitting failed")
            continue
        
        # Calculate head circumference
        a = params['semi_axes_a_mm']
        b = params['semi_axes_b_mm']
        h = ((a - b) / (a + b))**2
        hc = np.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))
        
        # Store results
        results[method] = {
            'params': params,
            'hc': hc
        }
        
        # Draw ellipse on image
        center = (
            int(params['center_x_mm'] / pixel_size),
            int(params['center_y_mm'] / pixel_size)
        )
        axes = (
            int(params['semi_axes_a_mm'] / pixel_size),
            int(params['semi_axes_b_mm'] / pixel_size)
        )
        angle_deg = params['angle_rad'] * 180.0 / np.pi
        
        cv2.ellipse(vis_img, center, axes, angle_deg, 0, 360, colors[method], 2)
        
        # Print head circumference
        print(f"{method.capitalize()} Method - Head Circumference: {hc:.2f} mm")
    
    # Display the image with ellipses
    plt.figure(figsize=(12, 10))
    plt.imshow(vis_img)
    plt.title(f"Ellipse Fitting Methods - {filename}")
    
    # Add legend
    for method, color in colors.items():
        if method in methods and method in results:
            # Convert BGR to RGB for matplotlib
            rgb_color = (color[2]/255, color[1]/255, color[0]/255)
            plt.plot([], [], color=rgb_color, linewidth=2, label=f"{method.capitalize()} (HC: {results[method]['hc']:.2f} mm)")
    
    plt.legend()
    plt.tight_layout()
    
    # Create output directory if it doesn't exist
    output_dir = "ellipse_visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save figure
    output_path = os.path.join(output_dir, f"ellipse_fitting_{os.path.splitext(filename)[0]}.png")
    plt.savefig(output_path)
    print(f"Saved visualization to {output_path}")
    plt.close()

def main():
    # Define paths to training CSV, images, and masks
    training_csv = TRAINING_CSV
    training_images_dir = TRAINING_IMAGES_DIR
    training_masks_dir = TRAINING_MASKS_DIR
    
    # Load training CSV
    train_csv = pd.read_csv(training_csv)
    
    # Select a few examples from each trimester
    # Group by trimester (estimated using pixel size)
    train_csv['trimester'] = 3  # Default to 3rd trimester
    train_csv.loc[train_csv['pixel size (mm)'] > 0.13, 'trimester'] = 2
    train_csv.loc[train_csv['pixel size (mm)'] > 0.25, 'trimester'] = 1
    
    # Sample 2 images from each trimester
    np.random.seed(42)  # For reproducibility
    samples = []
    for trimester in [1, 2, 3]:
        trimester_examples = train_csv[train_csv['trimester'] == trimester]
        samples.extend(trimester_examples.sample(min(2, len(trimester_examples))).to_dict('records'))
    
    for sample in samples:
        filename = sample['filename']
        pixel_size = sample['pixel size (mm)']
        
        # Paths to image and mask
        image_path = os.path.join(training_images_dir, filename)
        
        # Try different mask naming conventions
        mask_candidates = [
            os.path.join(training_masks_dir, filename),
            os.path.join(training_masks_dir, filename.replace('_HC.png', '_HC_Solid.png')),
            os.path.join(training_masks_dir, filename.replace('_HC.png', '_HC_Annotation.png'))
        ]
        
        # Find first existing mask
        mask_path = next((path for path in mask_candidates if os.path.exists(path)), None)
        
        if mask_path:
            print(f"\nProcessing {filename} (Pixel Size: {pixel_size:.4f} mm, Trimester: {sample['trimester']})")
            
            # Visualize ellipse fitting
            visualize_ellipse_fitting(image_path, mask_path, pixel_size)
        else:
            print(f"No mask found for {filename}")

if __name__ == "__main__":
    main()