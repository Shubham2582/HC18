# src/training/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage

class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.
    
    Args:
        smooth (float): Smoothing factor to avoid division by zero
        squared (bool): Whether to use squared Dice loss
    """
    def __init__(self, smooth=1.0, squared=False):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.squared = squared
        
    def forward(self, pred, target):
        # Apply sigmoid to predictions
        pred = torch.sigmoid(pred)
        
        # Ensure both have same dimensions
        if pred.dim() == 4 and target.dim() == 3:
            target = target.unsqueeze(1)  # Add channel dimension
        
        # Flatten predictions and targets
        pred_flat = pred.view(pred.size(0), -1)  # B x (C*H*W)
        target_flat = target.view(target.size(0), -1)  # B x (C*H*W)
        
        # Calculate intersection and union
        intersection = (pred_flat * target_flat).sum(1)
        pred_sum = pred_flat.sum(1)
        target_sum = target_flat.sum(1)
        
        # Calculate Dice coefficient
        if self.squared:
            dice = (2. * intersection + self.smooth) / (pred_sum.pow(2) + target_sum.pow(2) + self.smooth)
        else:
            dice = (2. * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        
        # Return Dice loss (mean over batch)
        return 1.0 - dice.mean()

class BoundaryLoss(nn.Module):
    """
    Boundary-focused loss component for precise edge segmentation.
    
    Args:
        boundary_width (int): Width of boundary region to focus on
        weight (float): Weight for boundary regions
    """
    def __init__(self, boundary_width=5, weight=10.0):
        super(BoundaryLoss, self).__init__()
        self.boundary_width = boundary_width
        self.weight = weight
        
    def forward(self, pred, target):
        # Ensure both have same dimensions
        if pred.dim() == 4 and target.dim() == 3:
            target = target.unsqueeze(1)
        
        # Create boundary mask using CPU operations (more memory efficient)
        target_np = target.detach().cpu().numpy()
        boundary = np.zeros_like(target_np)
        
        # Create boundary mask using dilation/erosion difference
        for i in range(target_np.shape[0]):
            for j in range(target_np.shape[1]):  # Handle channel dimension
                dilated = ndimage.binary_dilation(target_np[i, j], iterations=self.boundary_width//2)
                eroded = ndimage.binary_erosion(target_np[i, j], iterations=self.boundary_width//2)
                boundary[i, j] = dilated.astype(np.float32) - eroded.astype(np.float32)
        
        # Convert back to tensor on the same device
        boundary = torch.from_numpy(boundary).to(target.device)
        
        # Use binary_cross_entropy_with_logits instead of sigmoid+BCE
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        weighted_bce = bce * (boundary * self.weight + 1.0)  # Weight boundary pixels
        
        return weighted_bce.mean()

class EnhancedBoundaryLoss(nn.Module):
    """
    Enhanced boundary loss with distance weighting for more precise edge delineation.
    
    Args:
        boundary_width (int): Width of boundary region to focus on
        weight (float): Base weight for boundary regions
    """
    def __init__(self, boundary_width=5, weight=10.0):
        super(EnhancedBoundaryLoss, self).__init__()
        self.boundary_width = boundary_width
        self.weight = weight
        
    def forward(self, pred, target):
        # Ensure both have same dimensions
        if pred.dim() == 4 and target.dim() == 3:
            target = target.unsqueeze(1)
        
        # Create distance-weighted boundary mask
        target_np = target.detach().cpu().numpy()
        boundary = np.zeros_like(target_np)
        distance_weights = np.zeros_like(target_np)
        
        for i in range(target_np.shape[0]):
            for j in range(target_np.shape[1]):  # Handle channel dimension
                # Create boundary
                dilated = ndimage.binary_dilation(target_np[i, j], iterations=self.boundary_width//2)
                eroded = ndimage.binary_erosion(target_np[i, j], iterations=self.boundary_width//2)
                boundary[i, j] = dilated.astype(np.float32) - eroded.astype(np.float32)
                
                # Create distance-based weights (higher weight closer to boundary)
                if np.any(boundary[i, j]):
                    dist = ndimage.distance_transform_edt(1 - boundary[i, j])
                    distance_weights[i, j] = np.exp(-dist / (self.boundary_width/2))
        
        # Convert to tensors
        boundary = torch.from_numpy(boundary).to(target.device)
        distance_weights = torch.from_numpy(distance_weights).to(target.device)
        
        # Calculate weighted BCE loss
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Apply boundary weighting and distance-based weighting
        weighted_bce = bce * (boundary * self.weight + distance_weights + 1.0)
        
        return weighted_bce.mean()

class CombinedLoss(nn.Module):
    """
    Combined loss function with phase-specific weights.
    
    Args:
        phase (int): Training phase (1, 2, or 3)
        use_enhanced_boundary (bool): Whether to use enhanced boundary loss
    """
    def __init__(self, phase=3, use_enhanced_boundary=True):
        super(CombinedLoss, self).__init__()
        self.phase = phase
        self.dice_loss = DiceLoss()
        
        # Use enhanced boundary loss if specified
        if use_enhanced_boundary:
            self.boundary_loss = EnhancedBoundaryLoss()
        else:
            self.boundary_loss = BoundaryLoss()
        
    def forward(self, pred, target):
        # Ensure both have same dimensions
        if pred.dim() == 4 and target.dim() == 3:
            target = target.unsqueeze(1)  # Add channel dimension
        
        # Set phase-specific weights
        if self.phase == 1:  # Focus on general shape
            dice_weight, bce_weight, boundary_weight = 0.6, 0.3, 0.1
        elif self.phase == 2:  # Start emphasizing boundaries
            dice_weight, bce_weight, boundary_weight = 0.5, 0.2, 0.3
        else:  # Phase 3: High precision, focus on boundaries
            dice_weight, bce_weight, boundary_weight = 0.4, 0.2, 0.4
            
        # Calculate component losses
        # Important: Use binary_cross_entropy_with_logits which is safe with mixed precision
        loss = (
            dice_weight * self.dice_loss(pred, target) +
            bce_weight * F.binary_cross_entropy_with_logits(pred, target)
        )
        
        if boundary_weight > 0:
            loss += boundary_weight * self.boundary_loss(pred, target)
            
        return loss