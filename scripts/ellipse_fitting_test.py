import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from pathlib import Path
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from src.postprocessing.ellipse_fitting import (
    fit_ellipse, robust_ellipse_fitting, multi_scale_ellipse_fitting, 
    trimester_aware_ellipse_fitting, calculate_head_circumference
)
from configs.config import *

def compare_ellipse_methods_on_case(image_path, mask_path, gt_hc, pixel_size, trimester=None):
    """
    Compare different ellipse fitting methods on a single case and visualize the results
    
    Args:
        image_path: Path to ultrasound image
        mask_path: Path to ground truth mask
        gt_hc: Ground truth head circumference in mm
        pixel_size: Pixel size in mm
        trimester: Estimated trimester (1, 2, or 3)
    """
    # Load image and mask
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    if image is None or mask is None:
        print(f"Failed to load image or mask: {image_path}")
        return None
    
    # Convert to binary mask
    binary_mask = (mask > 128).astype(np.uint8)
    
    # Create RGB image for visualization
    vis_img = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Apply different fitting methods
    methods = {
        'Standard': fit_ellipse(binary_mask, pixel_size),
        'Robust': robust_ellipse_fitting(binary_mask, pixel_size),
        'Multi-scale': multi_scale_ellipse_fitting(binary_mask, pixel_size),
        'Trimester-aware': trimester_aware_ellipse_fitting(binary_mask, pixel_size, binary_mask.shape)
    }
    
    # Calculate HC and errors
    results = {}
    
    for method_name, params in methods.items():
        # Calculate head circumference
        hc = calculate_head_circumference(params)
        
        # Calculate error
        error = abs(hc - gt_hc)
        
        # Store results
        results[method_name] = {
            'params': params,
            'hc': hc,
            'error': error
        }
    
    return results

def generate_method_comparison_plots():
    """Generate comprehensive comparison of ellipse fitting methods"""
    # Create output directory
    output_dir = 'paper_figures'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load training dataset CSV
    train_csv = pd.read_csv(TRAINING_CSV)
    
    # Estimate trimester based on pixel size
    train_csv['trimester'] = 3  # Default to 3rd trimester
    train_csv.loc[train_csv['pixel size (mm)'] > 0.13, 'trimester'] = 2
    train_csv.loc[train_csv['pixel size (mm)'] > 0.25, 'trimester'] = 1
    
    # Select sample images from each trimester
    np.random.seed(42)  # For reproducibility
    sample_size = min(20, len(train_csv) // 3)  # Up to 20 samples per trimester
    samples = []
    
    for trimester in [1, 2, 3]:
        trimester_examples = train_csv[train_csv['trimester'] == trimester]
        if len(trimester_examples) > 0:
            samples.extend(trimester_examples.sample(min(sample_size, len(trimester_examples))).to_dict('records'))
    
    # Process each sample
    all_results = []
    
    for sample in samples:
        filename = sample['filename']
        pixel_size = sample['pixel size (mm)']
        gt_hc = sample['head circumference (mm)']
        trimester = sample['trimester']
        
        # Paths to image and mask
        image_path = os.path.join(TRAINING_IMAGES_DIR, filename)
        
        # Try different mask naming conventions
        mask_candidates = [
            os.path.join(TRAINING_MASKS_DIR, filename),
            os.path.join(TRAINING_MASKS_DIR, filename.replace('_HC.png', '_HC_Solid.png')),
            os.path.join(TRAINING_MASKS_DIR, filename.replace('_HC.png', '_HC_Annotation.png'))
        ]
        
        # Find first existing mask
        mask_path = next((path for path in mask_candidates if os.path.exists(path)), None)
        
        if mask_path:
            results = compare_ellipse_methods_on_case(
                image_path, mask_path, gt_hc, pixel_size, trimester
            )
            
            if results:
                # Add sample info
                for method, result in results.items():
                    all_results.append({
                        'filename': filename,
                        'pixel_size': pixel_size,
                        'gt_hc': gt_hc,
                        'trimester': trimester,
                        'method': method,
                        'pred_hc': result['hc'],
                        'error': result['error']
                    })
    
    # Convert to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Save raw results
    results_df.to_csv(os.path.join(output_dir, 'ellipse_methods_comparison.csv'), index=False)
    
    # Create plots
    sns.set_style('whitegrid')
    sns.set_palette('viridis')
    
    # 1. Overall error by method
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=results_df, x='method', y='error')
    plt.title('HC Measurement Error by Method')
    plt.xlabel('Method')
    plt.ylabel('Absolute Error (mm)')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'method_error_boxplot.png'), dpi=300)
    
    # 2. Error by method and trimester
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=results_df, x='method', y='error', hue='trimester')
    plt.title('HC Measurement Error by Method and Trimester')
    plt.xlabel('Method')
    plt.ylabel('Absolute Error (mm)')
    plt.xticks(rotation=15)
    plt.legend(title='Trimester')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'method_error_by_trimester.png'), dpi=300)
    
    # 3. Create summary table
    summary = results_df.groupby(['method', 'trimester'])['error'].agg(['mean', 'std']).reset_index()
    
    # Create a heatmap-style table
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Pivot the data
    pivot_data = summary.pivot_table(
        index='method',
        columns='trimester',
        values=['mean', 'std']
    )
    
    # Format the data for display
    formatted_data = np.zeros((len(pivot_data), 3), dtype=object)
    for i, method in enumerate(pivot_data.index):
        for j, trimester in enumerate([1, 2, 3]):
            if (method, trimester) in zip(summary['method'], summary['trimester']):
                row = summary[(summary['method'] == method) & (summary['trimester'] == trimester)]
                mean = row['mean'].values[0]
                std = row['std'].values[0]
                formatted_data[i, j] = f"{mean:.2f} ± {std:.2f}"
            else:
                formatted_data[i, j] = "N/A"
    
    # Create the table
    table = ax.table(
        cellText=formatted_data,
        rowLabels=pivot_data.index,
        colLabels=['1st Trimester', '2nd Trimester', '3rd Trimester'],
        cellLoc='center',
        loc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    ax.axis('off')
    plt.title('Mean Absolute Error (mm) by Method and Trimester')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'method_error_table.png'), dpi=300)
    
    # 4. Error distribution plot
    plt.figure(figsize=(12, 6))
    
    # Create trimester-specific error plot with KDE
    for i, trimester in enumerate([1, 2, 3]):
        plt.subplot(1, 3, i+1)
        for method in results_df['method'].unique():
            data = results_df[(results_df['trimester'] == trimester) & (results_df['method'] == method)]
            if len(data) > 0:
                # Clip extremely large errors for better visualization
                errors = np.clip(data['error'].values, 0, 5)
                sns.kdeplot(errors, label=method)
        
        plt.title(f'Trimester {trimester} Error Distribution')
        plt.xlabel('Absolute Error (mm)')
        plt.ylabel('Density')
        plt.legend()
        plt.xlim(0, 5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'error_distribution_by_trimester.png'), dpi=300)
    
    # 5. Measurement vs. Ground Truth Scatter Plot
    plt.figure(figsize=(10, 8))
    
    # Create scatter plot with different colors for methods and shapes for trimesters
    for method in results_df['method'].unique():
        for trimester in results_df['trimester'].unique():
            data = results_df[(results_df['method'] == method) & (results_df['trimester'] == trimester)]
            
            marker = 'o' if trimester == 1 else ('s' if trimester == 2 else '^')
            
            plt.scatter(
                data['gt_hc'], 
                data['pred_hc'],
                label=f'{method} (T{trimester})',
                marker=marker,
                alpha=0.7
            )
    
    # Add identity line
    min_val = results_df['gt_hc'].min()
    max_val = results_df['gt_hc'].max()
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5)
    
    plt.xlabel('Ground Truth HC (mm)')
    plt.ylabel('Predicted HC (mm)')
    plt.title('Measurement vs. Ground Truth')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'measurement_vs_groundtruth.png'), dpi=300)
    
    print(f"Generated ellipse method comparison plots in {output_dir}")
    
    return results_df

if __name__ == "__main__":
    generate_method_comparison_plots()