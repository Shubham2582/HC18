import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import random
import torch
from tqdm import tqdm
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from configs.config import *
from src.preprocessing.dataset import HC18Dataset
from src.model.nnunet import MemoryEfficientUNet

def visualize_segmentation_quality(model_path, phase=2, num_samples=10):
    """
    Visualize segmentation quality with overlaid predictions and ground truth
    
    Args:
        model_path: Path to trained model checkpoint
        phase: Training phase (1, 2, or 3)
        num_samples: Number of random samples to visualize
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = 'paper_figures/segmentation_examples'
    os.makedirs(output_dir, exist_ok=True)
    
    # Create dataset
    dataset = HC18Dataset(
        images_dir=TRAINING_IMAGES_DIR,
        masks_dir=TRAINING_MASKS_DIR,
        csv_file=TRAINING_CSV,
        phase=phase,
        is_train=True,
        transform=None
    )
    
    # Get phase configuration
    phase_config = PHASE_CONFIGS[phase]
    
    # Create model
    model = MemoryEfficientUNet(
        in_channels=1, 
        out_channels=1, 
        init_features=phase_config['features'],
        depth=phase_config['depth']
    )
    
    # Load model weights
    print(f"Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Select random samples
    random.seed(42)  # For reproducibility
    sample_indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    
    # Track dice scores for samples
    sample_dices = []
    
    # Process each sample
    for idx in tqdm(sample_indices, desc="Generating visualizations"):
        # Get data
        data = dataset[idx]
        image = data['image'].unsqueeze(0).to(device)  # Add batch dimension
        mask = data['mask']
        filename = data['filename']
        pixel_size = data['pixel_size']
        
        # Forward pass
        with torch.no_grad():
            output = model(image)
            pred = torch.sigmoid(output)
        
        # Convert to numpy
        image_np = image.squeeze().cpu().numpy()
        mask_np = mask.numpy()
        pred_np = pred.squeeze().cpu().numpy()
        
        # Calculate Dice score
        binary_pred = (pred_np > 0.5).astype(np.float32)
        intersection = np.sum(binary_pred * mask_np)
        dice = (2. * intersection) / (np.sum(binary_pred) + np.sum(mask_np) + 1e-8)
        sample_dices.append(dice)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image_np, cmap='gray')
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Ground truth mask
        axes[1].imshow(image_np, cmap='gray')
        mask_rgba = np.zeros((*mask_np.shape, 4))
        mask_rgba[..., 0] = 1.0  # Red channel
        mask_rgba[..., 3] = mask_np * 0.4  # Alpha channel
        axes[1].imshow(mask_rgba)
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')
        
        # Prediction
        axes[2].imshow(image_np, cmap='gray')
        pred_rgba = np.zeros((*pred_np.shape, 4))
        pred_rgba[..., 1] = 1.0  # Green channel
        pred_rgba[..., 3] = pred_np * 0.4  # Alpha channel
        axes[2].imshow(pred_rgba)
        axes[2].set_title(f'Prediction (Dice: {dice:.4f})')
        axes[2].axis('off')
        
        plt.suptitle(f'Filename: {filename}, Pixel Size: {pixel_size:.4f} mm')
        plt.tight_layout()
        
        # Save figure
        output_path = os.path.join(output_dir, f'segmentation_{os.path.splitext(filename)[0]}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    # Calculate and print average Dice score
    avg_dice = np.mean(sample_dices)
    print(f"Average Dice score for {num_samples} samples: {avg_dice:.4f}")
    
    # Create summary figure
    plt.figure(figsize=(6, 4))
    plt.hist(sample_dices, bins=10, alpha=0.7)
    plt.axvline(avg_dice, color='r', linestyle='--', label=f'Mean: {avg_dice:.4f}')
    plt.xlabel('Dice Score')
    plt.ylabel('Count')
    plt.title('Distribution of Dice Scores')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dice_distribution.png'), dpi=300)
    plt.close()
    
    print(f"Generated segmentation visualizations in {output_dir}")

if __name__ == "__main__":
    visualize_segmentation_quality(
        model_path="checkpoints/best_model_phase2.pth",
        phase=2,
        num_samples=20
    )