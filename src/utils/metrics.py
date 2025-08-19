# src/utils/metrics.py
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import directed_hausdorff

def dice_coefficient(pred, target):
    """
    Calculate Dice coefficient between prediction and target.
    
    Args:
        pred (numpy.ndarray): Binary prediction mask
        target (numpy.ndarray): Binary target mask
        
    Returns:
        float: Dice coefficient
    """
    smooth = 1.0
    pred_flat = pred.flatten()
    target_flat = target.flatten()
    
    intersection = (pred_flat * target_flat).sum()
    
    return (2.0 * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

def hausdorff_distance(pred, target, percentile=95):
    """
    Calculate Hausdorff distance between prediction and target boundaries.
    
    Args:
        pred (numpy.ndarray): Binary prediction mask
        target (numpy.ndarray): Binary target mask
        percentile (int): Percentile for robust calculation (default: 95)
        
    Returns:
        float: Hausdorff distance
    """
    # Handle empty masks
    if pred.sum() == 0 or target.sum() == 0:
        return 0.0
    
    # Get boundaries
    pred_boundary = np.logical_xor(pred, np.logical_and(pred, 
                                                   np.roll(pred, 1, axis=0)))
    pred_boundary = np.logical_or(pred_boundary, 
                                 np.logical_xor(pred, np.logical_and(pred, 
                                                                np.roll(pred, 1, axis=1))))
    
    target_boundary = np.logical_xor(target, np.logical_and(target, 
                                                      np.roll(target, 1, axis=0)))
    target_boundary = np.logical_or(target_boundary, 
                                   np.logical_xor(target, np.logical_and(target, 
                                                                   np.roll(target, 1, axis=1))))
    
    # Get coordinates of boundaries
    pred_coords = np.argwhere(pred_boundary)
    target_coords = np.argwhere(target_boundary)
    
    # Calculate Hausdorff distance
    if len(pred_coords) == 0 or len(target_coords) == 0:
        return 0.0
    
    # Calculate distances from prediction to target and vice versa
    d1 = directed_hausdorff(pred_coords, target_coords)[0]
    d2 = directed_hausdorff(target_coords, pred_coords)[0]
    
    # Use maximum of both directed distances
    return max(d1, d2)

def mean_absolute_difference(pred_params, target_params, pixel_size):
    """
    Calculate Mean Absolute Difference between predicted and target ellipse parameters.
    
    Args:
        pred_params (dict): Predicted ellipse parameters
        target_params (dict): Target ellipse parameters
        pixel_size (float): Pixel size in mm
        
    Returns:
        float: Mean Absolute Difference
    """
    # Extract parameters
    pred_center_x = pred_params['center_x_mm']
    pred_center_y = pred_params['center_y_mm']
    pred_semi_a = pred_params['semi_axes_a_mm']
    pred_semi_b = pred_params['semi_axes_b_mm']
    pred_angle = pred_params['angle_rad']
    
    target_center_x = target_params['center_x_mm']
    target_center_y = target_params['center_y_mm']
    target_semi_a = target_params['semi_axes_a_mm']
    target_semi_b = target_params['semi_axes_b_mm']
    target_angle = target_params['angle_rad']
    
    # Calculate differences
    center_diff = np.sqrt((pred_center_x - target_center_x)**2 + 
                         (pred_center_y - target_center_y)**2)
    semi_a_diff = np.abs(pred_semi_a - target_semi_a)
    semi_b_diff = np.abs(pred_semi_b - target_semi_b)
    
    # Handle angle difference (considering periodicity)
    angle_diff = np.abs(pred_angle - target_angle)
    angle_diff = min(angle_diff, 2*np.pi - angle_diff)
    
    # Calculate MAD
    mad = (center_diff + semi_a_diff + semi_b_diff) / 3
    
    return mad

def calculate_head_circumference(params):
    """
    Calculate head circumference from ellipse parameters.
    
    Args:
        params (dict): Ellipse parameters
        
    Returns:
        float: Head circumference in mm
    """
    a = params['semi_axes_a_mm']
    b = params['semi_axes_b_mm']
    
    # Calculate circumference using Ramanujan's approximation
    h = ((a - b) / (a + b))**2
    circumference = np.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))
    
    return circumference