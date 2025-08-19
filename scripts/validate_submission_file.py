import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def validate_submission_file(submission_path, output_dir='paper_figures'):
    """
    Validate submission file and generate summary statistics
    
    Args:
        submission_path: Path to submission.csv
        output_dir: Directory to save validation figures
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load submission
    print(f"Loading submission from {submission_path}")
    submission = pd.read_csv(submission_path)
    
    # Basic checks
    print(f"Number of rows: {len(submission)}")
    print(f"Required columns present: {all(col in submission.columns for col in ['filename', 'center_x_mm', 'center_y_mm', 'semi_axes_a_mm', 'semi_axes_b_mm', 'angle_rad'])}")
    
    # Check for missing values
    missing_values = submission.isnull().sum()
    print(f"Missing values: {missing_values.sum()}")
    if missing_values.sum() > 0:
        print(missing_values[missing_values > 0])
    
    # Check for reasonable values
    print("\nValue ranges:")
    for col in ['center_x_mm', 'center_y_mm', 'semi_axes_a_mm', 'semi_axes_b_mm', 'angle_rad']:
        min_val = submission[col].min()
        max_val = submission[col].max()
        print(f"  {col}: {min_val:.2f} to {max_val:.2f}")
    
    # Calculate head circumference for sanity check
    def calculate_hc(row):
        a = row['semi_axes_a_mm']
        b = row['semi_axes_b_mm']
        h = ((a - b) / (a + b))**2
        return np.pi * (a + b) * (1.0 + 3.0 * h / (10.0 + np.sqrt(4.0 - 3.0 * h)))
    
    submission['hc'] = submission.apply(calculate_hc, axis=1)
    print(f"\nHead circumference range: {submission['hc'].min():.2f} to {submission['hc'].max():.2f} mm")
    
    # Check for outliers
    q1 = submission['hc'].quantile(0.25)
    q3 = submission['hc'].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = submission[(submission['hc'] < lower_bound) | (submission['hc'] > upper_bound)]
    print(f"\nPotential outliers: {len(outliers)}")
    if len(outliers) > 0:
        print(outliers)
    
    # Generate visualizations
    plt.figure(figsize=(10, 6))
    sns.histplot(submission['hc'], bins=30, kde=True)
    plt.axvline(lower_bound, color='r', linestyle='--', label=f'Lower bound: {lower_bound:.2f}')
    plt.axvline(upper_bound, color='r', linestyle='--', label=f'Upper bound: {upper_bound:.2f}')
    plt.xlabel('Head Circumference (mm)')
    plt.ylabel('Count')
    plt.title('Distribution of Predicted Head Circumferences')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hc_distribution.png'), dpi=300)
    
    # Generate scatterplots of ellipse parameters
    plt.figure(figsize=(12, 10))
    
    # Create a 2x2 grid of scatter plots
    plt.subplot(2, 2, 1)
    plt.scatter(submission['center_x_mm'], submission['center_y_mm'], alpha=0.5)
    plt.xlabel('Center X (mm)')
    plt.ylabel('Center Y (mm)')
    plt.title('Ellipse Centers')
    
    plt.subplot(2, 2, 2)
    plt.scatter(submission['semi_axes_a_mm'], submission['semi_axes_b_mm'], alpha=0.5)
    plt.xlabel('Semi-axis A (mm)')
    plt.ylabel('Semi-axis B (mm)')
    plt.title('Ellipse Axes')
    
    plt.subplot(2, 2, 3)
    plt.scatter(submission['semi_axes_a_mm'] + submission['semi_axes_b_mm'], submission['angle_rad'], alpha=0.5)
    plt.xlabel('Major + Minor Axis (mm)')
    plt.ylabel('Angle (rad)')
    plt.title('Ellipse Size vs Orientation')
    
    plt.subplot(2, 2, 4)
    # Calculate eccentricity: e = sqrt(1 - (b^2/a^2))
    submission['eccentricity'] = np.sqrt(1 - (submission['semi_axes_b_mm']**2 / submission['semi_axes_a_mm']**2))
    plt.scatter(submission['hc'], submission['eccentricity'], alpha=0.5)
    plt.xlabel('Head Circumference (mm)')
    plt.ylabel('Eccentricity')
    plt.title('HC vs Ellipse Eccentricity')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ellipse_parameters.png'), dpi=300)
    
    print(f"\nGenerating validation visualizations in {output_dir}")
    
    # Return validation success flag
    validation_passed = (
        len(submission) == 335 and  # Correct number of rows
        missing_values.sum() == 0 and  # No missing values
        len(outliers) < 10  # Few outliers
    )
    
    if validation_passed:
        print("\n✅ Submission file validation PASSED")
    else:
        print("\n❌ Submission file validation FAILED - check issues above")
    
    return validation_passed

if __name__ == "__main__":
    validate_submission_file("outputs/submission.csv")