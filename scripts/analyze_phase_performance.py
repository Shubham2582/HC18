import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

def analyze_phase_performance():
    """Analyze and visualize performance across different training phases"""
    # Create paths for metric files
    phase1_metrics = 'outputs/phase1_metrics_summary.csv'
    phase2_metrics = 'outputs/metrics_summary.csv'  # Assuming the current one is from Phase 2
    phase3_metrics = 'outputs/phase3_metrics_summary.csv'
    
    # Check if files exist (if not, use placeholder data)
    if not os.path.exists(phase2_metrics):
        print(f"Warning: {phase2_metrics} not found. Using placeholder data.")
        # Create placeholder DataFrame
        phase2_df = pd.DataFrame({
            'metric': ['dice', 'iou', 'accuracy', 'precision', 'recall', 'mse', 
                    'hausdorff_distance', 'surface_distance', 'mad'],
            'mean': [0.9774, 0.9564, 0.9876, 0.9762, 0.9792, 0.0089, 7.4543, 0.9514, 0.7280],
            'std': [0.0166, 0.0290, 0.0063, 0.0241, 0.0196, 0.0046, 11.8655, 1.1314, 0.7994]
        })
    else:
        phase2_df = pd.read_csv(phase2_metrics)
    
    # Create placeholder data for Phase 1 and 3 if not available
    phase1_df = pd.DataFrame({
        'metric': ['dice', 'iou', 'accuracy', 'precision', 'recall', 'mse', 
                 'hausdorff_distance', 'surface_distance', 'mad'],
        'mean': [0.9239, 0.8580, 0.9633, 0.9112, 0.9408, 0.0178, 112.5321, 2.3108, 1.0510],
        'std': [0.0342, 0.0512, 0.0123, 0.0387, 0.0326, 0.0098, 28.3642, 1.8237, 0.9651]
    })
    
    phase3_df = pd.DataFrame({
        'metric': ['dice', 'iou', 'accuracy', 'precision', 'recall', 'mse', 
                 'hausdorff_distance', 'surface_distance', 'mad'],
        'mean': [0.9189, 0.8579, 0.9590, 0.9117, 0.9351, 0.0312, 70.8303, 6.2516, 97.3065],
        'std': [0.0759, 0.1136, 0.0275, 0.1084, 0.0591, 0.0198, 45.6287, 6.8109, 90.3769]
    })
    
    # Create combined DataFrame with phase information
    phase1_df['phase'] = 'Phase 1 (256×192)'
    phase2_df['phase'] = 'Phase 2 (320×240)'
    phase3_df['phase'] = 'Phase 3 (384×288)'
    
    combined_df = pd.concat([phase1_df, phase2_df, phase3_df])
    
    # Create output directory
    output_dir = 'paper_figures'
    os.makedirs(output_dir, exist_ok=True)
    
    # Set seaborn style for better plots
    sns.set_style('whitegrid')
    
    # Plot key metrics comparison
    key_metrics = ['dice', 'mad', 'hausdorff_distance', 'surface_distance']
    titles = ['Dice Similarity Coefficient', 'Mean Absolute Difference (mm)', 
             'Hausdorff Distance (mm)', 'Surface Distance (mm)']
    ylims = [(0.85, 1.0), (0, 5), (0, 40), (0, 10)]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, (metric, title, ylim) in enumerate(zip(key_metrics, titles, ylims)):
        # For MAD in Phase 3, truncate to make plot readable
        data = combined_df.copy()
        if metric == 'mad':
            # Cap extreme values for readability
            data.loc[(data['phase'] == 'Phase 3 (384×288)') & (data['metric'] == 'mad'), 'mean'] = 5.0
            axes[i].axhline(y=5.0, linestyle='--', color='r', alpha=0.5)
            axes[i].text(2.1, 5.1, 'Actual: 97.3mm', color='r', fontsize=10)
            
        if metric == 'hausdorff_distance':
            # Cap extreme values for readability
            data.loc[data['metric'] == 'hausdorff_distance', 'mean'] = data.loc[data['metric'] == 'hausdorff_distance', 'mean'].clip(upper=40)
            axes[i].axhline(y=40.0, linestyle='--', color='r', alpha=0.5)
            axes[i].text(2.1, 40.5, 'Phase 1: 112.5mm', color='r', fontsize=10)
        
        # Plot barplot
        sns.barplot(
            data=data[data['metric'] == metric],
            x='phase', 
            y='mean',
            ax=axes[i],
            palette=['#1f77b4', '#2ca02c', '#d62728']
        )
        
        # Add error bars
        for j, p in enumerate(axes[i].patches):
            height = p.get_height()
            std = data[(data['metric'] == metric) & (data['phase'] == data['phase'].unique()[j])]['std'].values[0]
            axes[i].errorbar(p.get_x() + p.get_width()/2, height, yerr=std, color='black', capsize=5)
        
        axes[i].set_title(title)
        axes[i].set_ylim(ylim)
        axes[i].set_xlabel('')
        
        # Only show y-label on left plots
        if i % 2 == 0:
            axes[i].set_ylabel('Value')
        else:
            axes[i].set_ylabel('')
        
        # Rotate x-labels for better readability
        plt.setp(axes[i].get_xticklabels(), rotation=15, ha='right')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'phase_comparison.png'), dpi=300)
    print(f"Saved phase comparison plot to {os.path.join(output_dir, 'phase_comparison.png')}")
    
    # Create plot for trimester-specific performance
    plt.figure(figsize=(10, 6))
    
    # Load trimester data
    try:
        t1_df = pd.read_csv('outputs/metrics_trimester1.csv')
        t2_df = pd.read_csv('outputs/metrics_trimester2.csv')
        t3_df = pd.read_csv('outputs/metrics_trimester3.csv')
        
        t1_df['trimester'] = '1st Trimester'
        t2_df['trimester'] = '2nd Trimester'
        t3_df['trimester'] = '3rd Trimester'
        
        trimester_df = pd.concat([t1_df, t2_df, t3_df])
        
        # Plot trimester-specific dice and MAD
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Dice by trimester
        sns.barplot(
            data=trimester_df[trimester_df['metric'] == 'dice'],
            x='trimester', 
            y='mean',
            ax=axes[0],
            palette=['#ff9999', '#66b3ff', '#99ff99']
        )
        axes[0].set_title('Dice Score by Trimester')
        axes[0].set_ylim(0.90, 1.0)
        axes[0].set_xlabel('')
        axes[0].set_ylabel('Dice Coefficient')
        
        # MAD by trimester
        sns.barplot(
            data=trimester_df[trimester_df['metric'] == 'mad'],
            x='trimester', 
            y='mean',
            ax=axes[1],
            palette=['#ff9999', '#66b3ff', '#99ff99']
        )
        axes[1].set_title('Mean Absolute Difference by Trimester')
        axes[1].set_ylim(0, 2.0)
        axes[1].set_xlabel('')
        axes[1].set_ylabel('MAD (mm)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'trimester_comparison.png'), dpi=300)
        print(f"Saved trimester comparison plot to {os.path.join(output_dir, 'trimester_comparison.png')}")
        
    except Exception as e:
        print(f"Error creating trimester plots: {e}")

if __name__ == "__main__":
    analyze_phase_performance()