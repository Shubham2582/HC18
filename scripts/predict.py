# predict.py
import os
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import sys
import cv2
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from configs.config import *
from src.preprocessing.dataset import HC18Dataset
from src.model.nnunet import MemoryEfficientUNet
from src.postprocessing.ellipse_fitting import (
    fit_ellipse, refine_ellipse, calculate_head_circumference,
    robust_ellipse_fitting, multi_scale_ellipse_fitting, trimester_aware_ellipse_fitting,
    calculate_hausdorff_distance, calculate_surface_distance, calculate_relative_volume_difference,
    ensemble_ellipse_fitting
)

def calculate_metrics(pred, target, params=None, gt_params=None, pixel_size=None):
    """
    Calculate comprehensive metrics between prediction and ground truth.
    
    Args:
        pred: Predicted binary mask
        target: Ground truth binary mask
        params: Predicted ellipse parameters (optional)
        gt_params: Ground truth ellipse parameters (optional)
        pixel_size: Pixel size in mm (optional)
        
    Returns:
        Dictionary with all metrics
    """
    metrics = {}
    
    # Convert to numpy if tensors
    if torch.is_tensor(pred):
        pred = pred.detach().cpu().numpy()
    if torch.is_tensor(target):
        target = target.detach().cpu().numpy()
    
    # Ensure binary
    pred_binary = (pred > 0.5).astype(np.float32)
    target_binary = (target > 0.5).astype(np.float32)
    
    # Segmentation metrics
    # 1. Dice Similarity Coefficient (DSC)
    intersection = np.sum(pred_binary * target_binary)
    dice_coef = (2. * intersection) / (np.sum(pred_binary) + np.sum(target_binary) + 1e-8)
    metrics['dice'] = dice_coef
    
    # 2. Intersection over Union (IoU)
    union = np.sum(pred_binary) + np.sum(target_binary) - intersection
    iou = intersection / (union + 1e-8)
    metrics['iou'] = iou
    
    # 3. Accuracy (ACC)
    accuracy = np.mean((pred_binary == target_binary).astype(np.float32))
    metrics['accuracy'] = accuracy
    
    # 4. Precision
    true_positive = np.sum(pred_binary * target_binary)
    false_positive = np.sum(pred_binary) - true_positive
    precision = true_positive / (true_positive + false_positive + 1e-8)
    metrics['precision'] = precision
    
    # 5. Recall
    false_negative = np.sum(target_binary) - true_positive
    recall = true_positive / (true_positive + false_negative + 1e-8)
    metrics['recall'] = recall
    
    # 6. Mean Squared Error (MSE)
    mse = np.mean((pred - target) ** 2)
    metrics['mse'] = mse
    
    # 7. Area Under Curve (AUC) - approximation for binary masks
    auc = (precision + recall) / 2  # Simplified approximation
    metrics['auc'] = auc
    
    # 8. Mean Pixel Accuracy (mPA)
    metrics['mean_pixel_accuracy'] = accuracy  # Same as accuracy for binary case
    
    # Post-processing metrics (if masks provided)
    if np.sum(pred_binary) > 0 and np.sum(target_binary) > 0:
        # 9. Mean Hausdorff Distance (mHD) - using the improved 95th percentile version
        mhd = calculate_hausdorff_distance(pred_binary, target_binary, percentile=95)
        metrics['hausdorff_distance'] = mhd
        
        # 10. Mean Surface Distance (MSD)
        msd = calculate_surface_distance(pred_binary, target_binary)
        metrics['surface_distance'] = msd
        
        # 11. Relative Volume Difference (RVD)
        rvd = calculate_relative_volume_difference(pred_binary, target_binary)
        metrics['relative_volume_difference'] = rvd
        
        # 12. Structural Similarity Index (SSIM)
        ssim = structural_similarity(target_binary, pred_binary, data_range=1.0)
        metrics['ssim'] = ssim
        
        # 13. Peak Signal-to-Noise Ratio (PSNR)
        psnr = peak_signal_noise_ratio(target_binary, pred_binary, data_range=1.0)
        metrics['psnr'] = psnr
    
    # Measurement metrics (if parameters provided)
    if params is not None and gt_params is not None and pixel_size is not None:
        # 14. Mean Absolute Difference (MAD) of head circumference
        pred_hc = calculate_head_circumference(params)
        gt_hc = calculate_head_circumference(gt_params)
        mad = abs(pred_hc - gt_hc)
        metrics['mad'] = mad
        
        # 15. Parameter differences
        for key in ['center_x_mm', 'center_y_mm', 'semi_axes_a_mm', 'semi_axes_b_mm', 'angle_rad']:
            if key in params and key in gt_params:
                metrics[f'diff_{key}'] = abs(params[key] - gt_params[key])
    
    return metrics

def ensemble_predictions(model_paths, phase, batch, device, fitting_method='ensemble'):
    """
    Generate ensemble predictions from multiple models
    
    Args:
        model_paths: List of model checkpoint paths
        phase: Training phase
        batch: Input batch
        device: Device to run predictions on
        fitting_method: Ellipse fitting method
        
    Returns:
        Dictionary with ensemble results
    """
    images = batch['image'].to(device)
    filenames = batch['filename']
    pixel_sizes = batch['pixel_size']
    
    # Storage for ensemble predictions
    ensemble_preds = torch.zeros((images.size(0), 1, images.size(2), images.size(3)), 
                               device=device)
    
    # Generate predictions from each model
    for model_path in model_paths:
        # Load model
        model = MemoryEfficientUNet(
            in_channels=1, 
            out_channels=1, 
            init_features=PHASE_CONFIGS[phase]['features'],
            depth=PHASE_CONFIGS[phase]['depth']
        )
        
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        # Generate predictions
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                outputs = model(images)
                preds = torch.sigmoid(outputs)
        
        # Add to ensemble (weighted sum)
        ensemble_preds += preds * (1.0 / len(model_paths))
    
    # Process ensemble predictions
    ensemble_results = []
    
    for i in range(len(filenames)):
        filename = filenames[i]
        pixel_size = pixel_sizes[i].item()
        pred = ensemble_preds[i, 0].cpu().numpy()
        
        # Create binary mask
        binary_mask = (pred > 0.5).astype(np.uint8)
        
        # Apply selected fitting method
        if fitting_method == 'ensemble':
            params = ensemble_ellipse_fitting(binary_mask, pixel_size)
        elif fitting_method == 'robust':
            params = robust_ellipse_fitting(binary_mask, pixel_size)
        elif fitting_method == 'multi_scale':
            params = multi_scale_ellipse_fitting(binary_mask, pixel_size)
        elif fitting_method == 'trimester':
            params = trimester_aware_ellipse_fitting(binary_mask, pixel_size, binary_mask.shape)
        else:
            # Default to standard method
            params = fit_ellipse(binary_mask, pixel_size)
        
        # Calculate head circumference
        circumference = calculate_head_circumference(params)
        
        # Prepare result dictionary
        result = {
            'filename': filename,
            'center_x_mm': params['center_x_mm'],
            'center_y_mm': params['center_y_mm'],
            'semi_axes_a_mm': params['semi_axes_a_mm'],
            'semi_axes_b_mm': params['semi_axes_b_mm'],
            'angle_rad': params['angle_rad'],
            'head_circumference_mm': circumference,
            'pixel_size_mm': pixel_size
        }
        
        ensemble_results.append(result)
    
    return ensemble_results

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get phase configuration
    phase_config = PHASE_CONFIGS[args.phase]
    
    # Determine if we're evaluating on training set or actual test set
    if args.evaluation_mode:
        print("Running in evaluation mode on training data with ground truth")
        dataset = HC18Dataset(
            images_dir=TRAINING_IMAGES_DIR,
            masks_dir=TRAINING_MASKS_DIR,
            csv_file=TRAINING_CSV,
            phase=args.phase,
            is_train=True,
            transform=None
        )
    else:
        print("Running in prediction mode on test data")
        dataset = HC18Dataset(
            images_dir=TESTING_IMAGES_DIR,
            masks_dir=None,  # No masks for test set
            csv_file=TESTING_CSV,
            phase=args.phase,
            is_train=False,
            transform=None
        )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Create data loader
    data_loader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=False,
        num_workers=4,
        collate_fn=custom_collate_fn
    )
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Create results dataframe
    results = []
    
    # Create metrics containers
    all_metrics = {}
    phase_metrics = {1: {}, 2: {}, 3: {}}  # For trimester-specific metrics
    
    print("Generating predictions...")
    
    if args.ensemble:
        if not args.model_paths:
            print("Error: --model_paths must be provided when using --ensemble")
            return
        
        # Generate ensemble predictions
        with torch.no_grad():
            for batch in tqdm(data_loader):
                # Generate predictions from ensemble of models
                batch_results = ensemble_predictions(
                    args.model_paths, 
                    args.phase, 
                    batch, 
                    device, 
                    args.fitting_method
                )
                
                # Add to results
                results.extend(batch_results)
                
                # Calculate metrics if in evaluation mode
                if args.evaluation_mode and 'mask' in batch:
                    # TODO: Implement metrics calculation for ensemble predictions
                    pass
    else:
        # Single model prediction
        # Create model with phase-specific configuration
        model = MemoryEfficientUNet(
            in_channels=1, 
            out_channels=1, 
            init_features=phase_config['features'],
            depth=phase_config['depth']
        )
        
        # Load checkpoint
        print(f"Loading checkpoint from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        with torch.no_grad():
            for batch in tqdm(data_loader):
                images = batch['image'].to(device)
                filenames = batch['filename']
                pixel_sizes = batch['pixel_size']
                
                # Forward pass
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                
                # Process predictions
                preds = torch.sigmoid(outputs).cpu().numpy()
                
                # Process ground truth masks if available (evaluation mode)
                if args.evaluation_mode and 'mask' in batch:
                    masks = batch['mask'].cpu().numpy()
                
                # Process each image in the batch
                for i in range(len(filenames)):
                    filename = filenames[i]
                    pixel_size = pixel_sizes[i].item()
                    pred = preds[i, 0]  # Remove channel dimension
                    
                    # Create binary mask
                    binary_mask = (pred > 0.5).astype(np.uint8)
                    
                    # Determine fitting method based on args.fitting_method
                    if args.fitting_method == 'standard':
                        params = fit_ellipse(binary_mask, pixel_size)
                        params = refine_ellipse(binary_mask, params, pixel_size)
                    elif args.fitting_method == 'robust':
                        params = robust_ellipse_fitting(binary_mask, pixel_size)
                    elif args.fitting_method == 'multi_scale':
                        params = multi_scale_ellipse_fitting(binary_mask, pixel_size)
                    elif args.fitting_method == 'trimester':
                        params = trimester_aware_ellipse_fitting(binary_mask, pixel_size, binary_mask.shape)
                    elif args.fitting_method == 'ensemble':
                        # For single model, use ensemble of fitting methods
                        params = ensemble_ellipse_fitting(binary_mask, pixel_size)
                    else:
                        # Default to robust method
                        params = robust_ellipse_fitting(binary_mask, pixel_size)
                    
                    # Calculate head circumference
                    circumference = calculate_head_circumference(params)
                    
                    # Prepare result dictionary
                    result = {
                        'filename': filename,
                        'center_x_mm': params['center_x_mm'],
                        'center_y_mm': params['center_y_mm'],
                        'semi_axes_a_mm': params['semi_axes_a_mm'],
                        'semi_axes_b_mm': params['semi_axes_b_mm'],
                        'angle_rad': params['angle_rad'],
                        'head_circumference_mm': circumference,
                        'pixel_size_mm': pixel_size
                    }
                    
                    # Calculate metrics if in evaluation mode
                    if args.evaluation_mode and 'mask' in batch:
                        gt_mask = masks[i]
                        
                        # Fit ellipse to ground truth mask for parameter comparison
                        gt_params = fit_ellipse(gt_mask, pixel_size)
                        
                        # Calculate all metrics
                        metrics = calculate_metrics(pred, gt_mask, params, gt_params, pixel_size)
                        
                        # Add metrics to result
                        for metric_name, metric_value in metrics.items():
                            result[metric_name] = metric_value
                        
                        # Accumulate metrics
                        for metric_name, metric_value in metrics.items():
                            if metric_name not in all_metrics:
                                all_metrics[metric_name] = []
                            all_metrics[metric_name].append(metric_value)
                        
                        # Determine trimester based on pixel size for phase-specific metrics
                        trimester = 1
                        if pixel_size <= 0.13:
                            trimester = 3
                        elif pixel_size <= 0.25:
                            trimester = 2
                        
                        # Accumulate phase-specific metrics
                        for metric_name, metric_value in metrics.items():
                            if metric_name not in phase_metrics[trimester]:
                                phase_metrics[trimester][metric_name] = []
                            phase_metrics[trimester][metric_name].append(metric_value)
                    
                    # Add to results
                    results.append(result)
    
    # Create DataFrame from results
    df = pd.DataFrame(results)
    
    # Create submission CSV with required columns
    submission_df = df[['filename', 'center_x_mm', 'center_y_mm', 'semi_axes_a_mm', 'semi_axes_b_mm', 'angle_rad']]
    
    # Save to CSV
    submission_path = os.path.join(OUTPUT_DIR, 'submission.csv')
    submission_df.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    
    # Save full results with head circumference and metrics
    full_results_path = os.path.join(OUTPUT_DIR, 'full_results.csv')
    df.to_csv(full_results_path, index=False)
    print(f"Saved full results to {full_results_path}")
    
    # Print and save metrics if in evaluation mode
    if args.evaluation_mode and all_metrics:
        print("\nOverall Metrics:")
        metrics_summary = {}
        for metric_name, values in all_metrics.items():
            if values:  # Only for metrics with valid values
                mean_value = np.mean(values)
                std_value = np.std(values)
                metrics_summary[metric_name] = {'mean': mean_value, 'std': std_value}
                print(f"  {metric_name}: {mean_value:.4f} ± {std_value:.4f}")
        
        print("\nTrimester-Specific Metrics:")
        for trimester, metrics in phase_metrics.items():
            if metrics:  # Only if we have metrics for this trimester
                print(f"  Trimester {trimester}:")
                for metric_name, values in metrics.items():
                    if values:  # Only for metrics with valid values
                        mean_value = np.mean(values)
                        std_value = np.std(values)
                        print(f"    {metric_name}: {mean_value:.4f} ± {std_value:.4f}")
        
        # Save metrics summary
        metrics_df = pd.DataFrame({
            'metric': list(metrics_summary.keys()),
            'mean': [metrics_summary[m]['mean'] for m in metrics_summary],
            'std': [metrics_summary[m]['std'] for m in metrics_summary]
        })
        metrics_path = os.path.join(OUTPUT_DIR, 'metrics_summary.csv')
        metrics_df.to_csv(metrics_path, index=False)
        print(f"Saved metrics summary to {metrics_path}")
        
        # Save trimester-specific metrics
        for trimester, metrics in phase_metrics.items():
            if metrics:
                trimester_metrics_df = pd.DataFrame({
                    'metric': list(metrics.keys()),
                    'mean': [np.mean(metrics[m]) for m in metrics],
                    'std': [np.std(metrics[m]) for m in metrics]
                })
                trimester_path = os.path.join(OUTPUT_DIR, f'metrics_trimester{trimester}.csv')
                trimester_metrics_df.to_csv(trimester_path, index=False)
                print(f"Saved trimester {trimester} metrics to {trimester_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate predictions for HC18 test set")
    parser.add_argument("--checkpoint", type=str, required=False, help="Checkpoint to use")
    parser.add_argument("--phase", type=int, default=3, choices=[1, 2, 3], help="Phase (resolution)")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--evaluation_mode", action="store_true", help="Run in evaluation mode on training data")
    parser.add_argument("--fitting_method", type=str, default="robust", 
                        choices=["standard", "robust", "multi_scale", "trimester", "ensemble"],
                        help="Ellipse fitting method to use")
    parser.add_argument("--ensemble", action="store_true", help="Use ensemble of models")
    parser.add_argument("--model_paths", type=str, nargs='+', 
                    help="List of model paths for ensemble (required if --ensemble is set)")
    
    args = parser.parse_args()
    
    # Verify arguments
    if args.ensemble and not args.model_paths:
        print("Error: --model_paths must be provided when using --ensemble")
    elif not args.ensemble and not args.checkpoint:
        print("Error: --checkpoint must be provided when not using ensemble")
    else:
        main(args)