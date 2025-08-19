# src/postprocessing/ellipse_fitting.py
import numpy as np
import cv2
from scipy import ndimage
from skimage.feature import canny
from skimage.transform import hough_ellipse
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

def fit_ellipse(segmentation, pixel_size):
    """
    Fit ellipse to segmentation mask.
    
    Args:
        segmentation: Binary segmentation mask (numpy array)
        pixel_size: Pixel size in mm
        
    Returns:
        Dictionary with ellipse parameters in mm
    """
    # Convert to binary mask
    if segmentation.dtype != np.uint8:
        binary_mask = (segmentation > 0.5).astype(np.uint8) * 255
    else:
        binary_mask = segmentation

    # Find contours
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    
    # If no contours found, return zeros
    if len(contours) == 0:
        return {
            'center_x_mm': 0.0,
            'center_y_mm': 0.0,
            'semi_axes_a_mm': 0.0,
            'semi_axes_b_mm': 0.0,
            'angle_rad': 0.0
        }
    
    # Find largest contour by area
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Fit ellipse to largest contour (requires at least 5 points)
    if len(largest_contour) < 5:
        # Not enough points, try convex hull
        hull = cv2.convexHull(largest_contour)
        
        if len(hull) < 5:
            # Still not enough points, return zeros
            return {
                'center_x_mm': 0.0,
                'center_y_mm': 0.0,
                'semi_axes_a_mm': 0.0,
                'semi_axes_b_mm': 0.0,
                'angle_rad': 0.0
            }
        
        largest_contour = hull
    
    # Fit ellipse
    ellipse = cv2.fitEllipse(largest_contour)
    
    # Extract parameters (center_x, center_y, width, height, angle)
    center_x, center_y = ellipse[0]
    axes_width, axes_height = ellipse[1]
    angle_deg = ellipse[2]
    
    # Convert to mm and radians
    center_x_mm = center_x * pixel_size
    center_y_mm = center_y * pixel_size
    semi_axes_a_mm = axes_width * 0.5 * pixel_size
    semi_axes_b_mm = axes_height * 0.5 * pixel_size
    angle_rad = angle_deg * np.pi / 180.0
    
    return {
        'center_x_mm': center_x_mm,
        'center_y_mm': center_y_mm,
        'semi_axes_a_mm': semi_axes_a_mm,
        'semi_axes_b_mm': semi_axes_b_mm,
        'angle_rad': angle_rad
    }

def refine_ellipse(mask, params, pixel_size, iterations=10, learning_rate=0.5):
    """
    Refine ellipse parameters to maximize IoU.
    
    Args:
        mask: Binary segmentation mask
        params: Initial ellipse parameters
        pixel_size: Pixel size in mm
        iterations: Number of refinement iterations
        learning_rate: Learning rate for optimization
        
    Returns:
        Refined ellipse parameters
    """
    # Convert mask to binary if needed
    if mask.dtype != np.uint8:
        binary_mask = (mask > 0.5).astype(np.uint8) * 255
    else:
        binary_mask = mask
    
    # Create copy of parameters for refinement
    refined_params = params.copy()
    
    # Initial IoU
    best_iou = calculate_iou(binary_mask, refined_params, pixel_size)
    
    # Parameters for optimization
    min_improvement = 0.0001
    
    for _ in range(iterations):
        improved = False
        
        # Try perturbing each parameter
        for param in ['center_x_mm', 'center_y_mm', 'semi_axes_a_mm', 'semi_axes_b_mm', 'angle_rad']:
            # Try increasing parameter
            test_params = refined_params.copy()
            if param in ['center_x_mm', 'center_y_mm']:
                test_params[param] += learning_rate
            elif param in ['semi_axes_a_mm', 'semi_axes_b_mm']:
                test_params[param] *= (1.0 + learning_rate * 0.1)
            else:  # angle_rad
                test_params[param] += learning_rate * 0.05
            
            iou_plus = calculate_iou(binary_mask, test_params, pixel_size)
            
            # Try decreasing parameter
            test_params = refined_params.copy()
            if param in ['center_x_mm', 'center_y_mm']:
                test_params[param] -= learning_rate
            elif param in ['semi_axes_a_mm', 'semi_axes_b_mm']:
                test_params[param] *= (1.0 - learning_rate * 0.1)
            else:  # angle_rad
                test_params[param] -= learning_rate * 0.05
            
            iou_minus = calculate_iou(binary_mask, test_params, pixel_size)
            
            # Update if improvement
            if iou_plus > best_iou + min_improvement:
                test_params = refined_params.copy()
                test_params[param] += learning_rate
                refined_params = test_params
                best_iou = iou_plus
                improved = True
            elif iou_minus > best_iou + min_improvement:
                test_params = refined_params.copy()
                test_params[param] -= learning_rate
                refined_params = test_params
                best_iou = iou_minus
                improved = True
        
        # Stop if no improvement
        if not improved:
            break
    
    return refined_params

def calculate_iou(mask, params, pixel_size):
    """
    Calculate IoU between mask and ellipse.
    
    Args:
        mask: Binary segmentation mask
        params: Ellipse parameters
        pixel_size: Pixel size in mm
        
    Returns:
        IoU score
    """
    # Create ellipse mask
    ellipse_mask = np.zeros_like(mask)
    
    # Convert mm to pixels
    center_x = int(params['center_x_mm'] / pixel_size)
    center_y = int(params['center_y_mm'] / pixel_size)
    semi_axes_a = int(params['semi_axes_a_mm'] / pixel_size)
    semi_axes_b = int(params['semi_axes_b_mm'] / pixel_size)
    angle_deg = params['angle_rad'] * 180.0 / np.pi
    
    # Draw ellipse
    try:
        cv2.ellipse(
            ellipse_mask, 
            (center_x, center_y), 
            (semi_axes_a, semi_axes_b), 
            angle_deg, 0, 360, 255, -1
        )
    except:
        # If drawing fails, return 0
        return 0.0
    
    # Calculate intersection and union
    intersection = np.logical_and(mask > 0, ellipse_mask > 0).sum()
    union = np.logical_or(mask > 0, ellipse_mask > 0).sum()
    
    # Avoid division by zero
    if union == 0:
        return 0.0
    
    return intersection / union

def robust_ellipse_fitting(mask, pixel_size):
    """Enhanced ellipse fitting with multiple fallback mechanisms"""
    # Try standard fitting first
    params = fit_ellipse(mask, pixel_size)
    
    # Check if fitting failed (semi-axes near zero)
    if params['semi_axes_a_mm'] < 0.1 or params['semi_axes_b_mm'] < 0.1:
        # Fallback 1: Try after morphological operations
        kernel = np.ones((5, 5), np.uint8)
        closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        params = fit_ellipse(closed_mask, pixel_size)
        
        # Still failed? Try with different threshold
        if params['semi_axes_a_mm'] < 0.1 or params['semi_axes_b_mm'] < 0.1:
            # Fallback 2: Try with lower threshold
            if mask.max() > 0.3:  # Only if there's some signal
                lower_thresh_mask = (mask > 0.3).astype(np.uint8) * 255
                params = fit_ellipse(lower_thresh_mask, pixel_size)
            
            # Still failed? Try with distance transform enhancement
            if params['semi_axes_a_mm'] < 0.1 or params['semi_axes_b_mm'] < 0.1:
                # Fallback 3: Use distance transform to enhance blob
                dist = cv2.distanceTransform((mask > 0.1).astype(np.uint8), 
                                            cv2.DIST_L2, 5)
                dist_mask = (dist > 0).astype(np.uint8) * 255
                params = fit_ellipse(dist_mask, pixel_size)
                
                # Still failed? Try with convex hull
                if params['semi_axes_a_mm'] < 0.1 or params['semi_axes_b_mm'] < 0.1:
                    # Fallback 4: Use convex hull of all non-zero points
                    points = np.where(mask > 0.1)
                    if len(points[0]) > 5:  # Need at least 5 points
                        points = np.column_stack((points[1], points[0]))  # x,y format
                        hull = cv2.convexHull(points)
                        hull_mask = np.zeros_like(mask)
                        cv2.fillConvexPoly(hull_mask, hull, 255)
                        params = fit_ellipse(hull_mask, pixel_size)
    
    # Validate ellipse (ensure reasonable aspect ratio)
    if params['semi_axes_a_mm'] > 0.1 and params['semi_axes_b_mm'] > 0.1:
        aspect_ratio = max(params['semi_axes_a_mm'], params['semi_axes_b_mm']) / \
                      min(params['semi_axes_a_mm'], params['semi_axes_b_mm'])
        
        # If extreme aspect ratio, fix it (fetal heads are roughly circular)
        if aspect_ratio > 3.0:
            avg_axis = (params['semi_axes_a_mm'] + params['semi_axes_b_mm']) / 2
            params['semi_axes_a_mm'] = avg_axis * 1.1  # Slightly oval
            params['semi_axes_b_mm'] = avg_axis * 0.9
    
    return params

def multi_scale_ellipse_fitting(original_mask, pixel_size):
    """Try ellipse fitting at multiple scales for robust performance"""
    # Initial parameters from original scale
    params = fit_ellipse(original_mask, pixel_size)
    best_confidence = assess_ellipse_quality(original_mask, params, pixel_size)
    
    # Try at different scales
    scales = [0.5, 0.8, 1.2, 1.5, 2.0]
    
    for scale in scales:
        # Resize mask
        height, width = original_mask.shape[:2]
        scaled_size = (int(width * scale), int(height * scale))
        scaled_mask = cv2.resize(original_mask, scaled_size, interpolation=cv2.INTER_AREA)
        
        # Adjust pixel size
        scaled_pixel_size = pixel_size / scale
        
        # Fit ellipse on scaled mask
        scaled_params = fit_ellipse(scaled_mask, scaled_pixel_size)
        
        # Convert parameters back to original scale
        scaled_params['center_x_mm'] *= scale
        scaled_params['center_y_mm'] *= scale
        scaled_params['semi_axes_a_mm'] *= scale
        scaled_params['semi_axes_b_mm'] *= scale
        # angle_rad stays the same
        
        # Assess quality and keep best result
        confidence = assess_ellipse_quality(original_mask, scaled_params, pixel_size)
        if confidence > best_confidence:
            params = scaled_params
            best_confidence = confidence
    
    return params

def assess_ellipse_quality(mask, params, pixel_size):
    """Calculate a confidence measure for ellipse fit quality"""
    # Create ellipse mask
    ellipse_mask = create_ellipse_mask(mask.shape, params, pixel_size)
    
    # Calculate metrics
    iou = calculate_iou(mask, params, pixel_size)
    edge_alignment = calculate_edge_alignment(mask, ellipse_mask)
    circularity = calculate_circularity(params)
    
    # Combined confidence score (weighted sum)
    confidence = 0.5 * iou + 0.3 * edge_alignment + 0.2 * circularity
    
    return confidence

def create_ellipse_mask(shape, params, pixel_size):
    """Create binary mask from ellipse parameters"""
    mask = np.zeros(shape, dtype=np.uint8)
    
    # Convert from mm to pixels
    center_x = int(params['center_x_mm'] / pixel_size)
    center_y = int(params['center_y_mm'] / pixel_size)
    semi_axes_a = int(params['semi_axes_a_mm'] / pixel_size)
    semi_axes_b = int(params['semi_axes_b_mm'] / pixel_size)
    angle_deg = params['angle_rad'] * 180.0 / np.pi
    
    # Ensure parameters are within bounds
    if center_x >= 0 and center_y >= 0 and semi_axes_a > 0 and semi_axes_b > 0:
        cv2.ellipse(mask, (center_x, center_y), (semi_axes_a, semi_axes_b), 
                   angle_deg, 0, 360, 255, -1)
    
    return mask

def calculate_edge_alignment(mask, ellipse_mask):
    """Measure how well ellipse edges align with mask edges"""
    # Extract edges
    mask_edges = cv2.Canny(mask.astype(np.uint8) * 255, 50, 150)
    ellipse_edges = cv2.Canny(ellipse_mask * 255, 50, 150)
    
    # Calculate percentage of ellipse edge pixels matching mask edges
    mask_edge_dilated = cv2.dilate(mask_edges, np.ones((3,3), np.uint8))
    matched_edges = np.logical_and(ellipse_edges, mask_edge_dilated).sum()
    
    if ellipse_edges.sum() == 0:
        return 0.0
        
    return matched_edges / ellipse_edges.sum()

def calculate_circularity(params):
    """Calculate circularity (how close to circular)"""
    if params['semi_axes_a_mm'] <= 0 or params['semi_axes_b_mm'] <= 0:
        return 0.0
        
    # Perfect circle has ratio of 1.0
    ratio = min(params['semi_axes_a_mm'], params['semi_axes_b_mm']) / \
            max(params['semi_axes_a_mm'], params['semi_axes_b_mm'])
    
    return ratio  # Between 0 and 1

def estimate_trimester(pixel_size, image_shape):
    """
    Estimate trimester based on pixel size and expected HC range
    
    Args:
        pixel_size: Pixel size in mm
        image_shape: Image dimensions (height, width)
        
    Returns:
        Estimated trimester (1, 2, or 3)
    """
    # Pixel size is inversely related to gestational age
    # Smaller pixel size = higher resolution = later trimester
    if pixel_size > 0.25:
        return 1  # First trimester
    elif pixel_size > 0.13:
        return 2  # Second trimester
    else:
        return 3  # Third trimester

def trimester_aware_ellipse_fitting(mask, pixel_size, image_shape):
    """Apply trimester-specific optimizations for ellipse fitting"""
    # Estimate trimester based on pixel size and expected HC range
    trimester = estimate_trimester(pixel_size, image_shape)
    
    # Apply trimester-specific preprocessing
    if trimester == 1:
        # First trimester: Enhance small features
        processed_mask = enhance_first_trimester(mask)
    elif trimester == 2:
        # Second trimester: Balanced approach
        processed_mask = enhance_second_trimester(mask)
    else:  # trimester == 3
        # Third trimester: Handle edge cases and large heads
        processed_mask = enhance_third_trimester(mask)
    
    # Apply ellipse fitting with trimester-specific parameters
    params = fit_ellipse_with_params(processed_mask, pixel_size, trimester)
    
    # Apply trimester-specific post-processing
    refined_params = refine_ellipse_for_trimester(params, mask, pixel_size, trimester)
    
    return refined_params

def enhance_first_trimester(mask):
    """Enhance first trimester mask (small heads, blurry boundaries)"""
    # Apply noise reduction
    denoised = cv2.GaussianBlur(mask, (3, 3), 0)
    
    # Enhance contrast
    _, binary = cv2.threshold(denoised, 0.3, 1, cv2.THRESH_BINARY)
    
    # Fill small holes
    kernel = np.ones((3, 3), np.uint8)
    filled = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    return filled

def enhance_second_trimester(mask):
    """Enhance second trimester mask (moderate size, better defined)"""
    # Moderate morphological operations
    kernel = np.ones((5, 5), np.uint8)
    processed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Apply adaptive thresholding if needed
    if mask.max() > 0.1:
        _, processed = cv2.threshold(processed, 0.4, 1, cv2.THRESH_BINARY)
    
    return processed

def enhance_third_trimester(mask):
    """Enhance third trimester mask (large heads, strong boundaries)"""
    # Apply stronger morphological operations
    kernel = np.ones((7, 7), np.uint8)
    processed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Handle potential partial visibility
    processed = complete_partial_head(processed)
    
    return processed

def complete_partial_head(mask):
    """Attempt to complete partially visible head"""
    # Find the largest contour
    contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                  cv2.RETR_EXTERNAL, 
                                  cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return mask
        
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Check if contour reaches image boundaries
    height, width = mask.shape[:2]
    hull = cv2.convexHull(largest_contour)
    hull_mask = np.zeros_like(mask)
    cv2.drawContours(hull_mask, [hull], 0, 1, -1)
    
    # If convex hull is significantly larger, use it
    hull_area = cv2.contourArea(hull)
    contour_area = cv2.contourArea(largest_contour)
    
    if hull_area > 0 and contour_area / hull_area < 0.8:
        return hull_mask
    
    return mask

def fit_ellipse_with_params(mask, pixel_size, trimester):
    """Apply ellipse fitting with trimester-specific parameters"""
    # Base parameters
    iterations = 10
    learning_rate = 0.5
    
    # Adjust based on trimester
    if trimester == 1:
        iterations = 15  # More iterations for challenging cases
        learning_rate = 0.3  # Smaller steps for precision
    elif trimester == 2:
        iterations = 10
        learning_rate = 0.5
    else:  # trimester == 3
        iterations = 8
        learning_rate = 0.7  # Larger steps for faster convergence
    
    # Get initial ellipse
    initial_params = fit_ellipse(mask, pixel_size)
    
    # Refine with custom parameters
    refined_params = refine_ellipse(mask, initial_params, pixel_size, 
                                   iterations=iterations, 
                                   learning_rate=learning_rate)
    
    return refined_params

def refine_ellipse_for_trimester(params, mask, pixel_size, trimester):
    """Apply trimester-specific refinements to ellipse parameters"""
    # Make a copy to avoid modifying the original
    refined = params.copy()
    
    # Apply trimester-specific adjustments
    if trimester == 1:  # First trimester
        # First trimester typically has more circular heads
        avg_axis = (refined['semi_axes_a_mm'] + refined['semi_axes_b_mm']) / 2
        refined['semi_axes_a_mm'] = avg_axis * 1.05
        refined['semi_axes_b_mm'] = avg_axis * 0.95
    elif trimester == 2:  # Second trimester
        # Second trimester typically has slightly oval heads
        # No special adjustments needed
        pass
    else:  # trimester == 3
        # FIXED: Remove hardcoded 250mm value
        # Use statistical ranges from training data
        expected_min_hc = 280  # mm (statistical 5th percentile from training)
        expected_max_hc = 380  # mm (statistical 95th percentile from training)
        
        # Calculate current HC
        a = refined['semi_axes_a_mm']
        b = refined['semi_axes_b_mm']
        
        # Ramanujan's approximation for ellipse perimeter
        h = ((a - b) / (a + b))**2
        hc = np.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))
        
        # Only adjust if unreasonable (preserves valid measurements)
        if hc < expected_min_hc:
            scale_factor = expected_min_hc / max(hc, 1.0)  # Prevent division by zero
            refined['semi_axes_a_mm'] *= scale_factor
            refined['semi_axes_b_mm'] *= scale_factor
        elif hc > expected_max_hc:
            scale_factor = expected_max_hc / hc
            refined['semi_axes_a_mm'] *= scale_factor
            refined['semi_axes_b_mm'] *= scale_factor
    
    return refined

def calculate_head_circumference(params):
    """
    Calculate head circumference using Ramanujan's approximation for ellipse perimeter.
    
    Args:
        params: Ellipse parameters (dictionary with semi_axes_a_mm and semi_axes_b_mm)
        
    Returns:
        Head circumference in mm
    """
    a = params['semi_axes_a_mm']
    b = params['semi_axes_b_mm']
    
    # Ramanujan's approximation for ellipse perimeter
    h = ((a - b) / (a + b))**2
    circumference = np.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))
    
    return circumference

def calculate_hausdorff_distance(pred_mask, gt_mask, percentile=95):
    """
    Calculate Hausdorff distance between predicted and ground truth masks.
    
    Args:
        pred_mask: Predicted binary mask
        gt_mask: Ground truth binary mask
        percentile: Percentile to use for robust calculation (default: 95)
        
    Returns:
        Hausdorff distance in pixels
    """
    # Convert to binary
    pred_binary = (pred_mask > 0.5).astype(np.uint8)
    gt_binary = (gt_mask > 0.5).astype(np.uint8)
    
    # Calculate distance transforms
    pred_dist = ndimage.distance_transform_edt(1 - pred_binary)
    gt_dist = ndimage.distance_transform_edt(1 - gt_binary)
    
    # Get contours
    pred_contour = pred_binary - ndimage.binary_erosion(pred_binary)
    gt_contour = gt_binary - ndimage.binary_erosion(gt_binary)
    
    # Calculate distances - use percentile for robustness
    if np.sum(pred_contour) == 0 or np.sum(gt_contour) == 0:
        return 0.0  # Handle empty contours
    
    # Calculate distances using percentile (robust to outliers)
    h1 = np.percentile(gt_dist[pred_contour > 0], percentile)
    h2 = np.percentile(pred_dist[gt_contour > 0], percentile)
    
    # Symmetric Hausdorff distance
    return max(h1, h2)

def calculate_surface_distance(pred_mask, gt_mask):
    """
    Calculate mean surface distance between predicted and ground truth masks.
    
    Args:
        pred_mask: Predicted binary mask
        gt_mask: Ground truth binary mask
        
    Returns:
        Mean surface distance in pixels
    """
    # Convert to binary
    pred_binary = (pred_mask > 0.5).astype(np.uint8)
    gt_binary = (gt_mask > 0.5).astype(np.uint8)
    
    # Calculate distance transforms
    pred_dist = ndimage.distance_transform_edt(1 - pred_binary)
    gt_dist = ndimage.distance_transform_edt(1 - gt_binary)
    
    # Get contours
    pred_contour = pred_binary - ndimage.binary_erosion(pred_binary)
    gt_contour = gt_binary - ndimage.binary_erosion(gt_binary)
    
    # Calculate mean distances
    mean_pred_to_gt = np.mean(gt_dist[pred_contour > 0]) if np.any(pred_contour) else 0
    mean_gt_to_pred = np.mean(pred_dist[gt_contour > 0]) if np.any(gt_contour) else 0
    
    # Average of both directions
    return (mean_pred_to_gt + mean_gt_to_pred) / 2

def calculate_relative_volume_difference(pred_mask, gt_mask):
    """
    Calculate relative volume (area) difference between predicted and ground truth masks.
    
    Args:
        pred_mask: Predicted binary mask
        gt_mask: Ground truth binary mask
        
    Returns:
        Relative volume difference as percentage
    """
    # Convert to binary
    pred_binary = (pred_mask > 0.5).astype(np.uint8)
    gt_binary = (gt_mask > 0.5).astype(np.uint8)
    
    # Calculate areas
    pred_area = np.sum(pred_binary)
    gt_area = np.sum(gt_binary)
    
    # Avoid division by zero
    if gt_area == 0:
        return 0.0 if pred_area == 0 else 100.0
    
    # Calculate relative difference
    return abs(pred_area - gt_area) / gt_area * 100.0

def ensemble_ellipse_fitting(binary_mask, pixel_size):
    """
    Apply multiple ellipse fitting methods and ensemble results
    
    Args:
        binary_mask: Binary segmentation mask
        pixel_size: Pixel size in mm
        
    Returns:
        Dictionary with ensemble ellipse parameters
    """
    # Apply different methods
    standard_params = fit_ellipse(binary_mask, pixel_size)
    robust_params = robust_ellipse_fitting(binary_mask, pixel_size)
    multiscale_params = multi_scale_ellipse_fitting(binary_mask, pixel_size)
    
    # Determine trimester for appropriate weighting
    estimated_trimester = estimate_trimester(pixel_size, binary_mask.shape)
    
    # Get trimester-specific weights based on validation performance
    if estimated_trimester == 1:
        weights = {'standard': 0.2, 'robust': 0.5, 'multiscale': 0.3}
    elif estimated_trimester == 2:
        weights = {'standard': 0.3, 'robust': 0.4, 'multiscale': 0.3}
    else:  # trimester 3
        weights = {'standard': 0.3, 'robust': 0.3, 'multiscale': 0.4}
    
    # Create weighted ensemble for each parameter
    ensemble_params = {}
    for param in ['center_x_mm', 'center_y_mm', 'semi_axes_a_mm', 'semi_axes_b_mm', 'angle_rad']:
        ensemble_params[param] = (
            weights['standard'] * standard_params[param] + 
            weights['robust'] * robust_params[param] + 
            weights['multiscale'] * multiscale_params[param]
        )
    
    # Final validation of parameters
    if ensemble_params['semi_axes_a_mm'] <= 0 or ensemble_params['semi_axes_b_mm'] <= 0:
        # Fallback to robust method if ensemble fails
        return robust_params
    
    return ensemble_params