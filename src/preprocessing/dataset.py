# src/preprocessing/dataset.py
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import cv2
import albumentations as A
from collections import Counter
from pathlib import Path
import sys
import random

def add_ultrasound_shadow(image, max_width=30, max_intensity=0.7):
    """Add realistic ultrasound shadow artifacts"""
    if len(image.shape) == 2:
        h, w = image.shape
        shadow = np.ones_like(image)
    else:
        h, w, c = image.shape
        shadow = np.ones_like(image)
    
    shadow_width = np.random.randint(5, max_width)
    shadow_intensity = np.random.uniform(0.3, max_intensity)
    x_position = np.random.randint(0, w)
    
    x_coords = np.arange(w)
    shadow_mask = np.exp(-0.5 * ((x_coords - x_position) / (shadow_width/2))**2)
    shadow_mask = shadow_mask.reshape(1, -1)
    shadow_mask = np.repeat(shadow_mask, h, axis=0)
    
    if len(image.shape) == 3:
        shadow_mask = shadow_mask[..., np.newaxis]
        shadow_mask = np.repeat(shadow_mask, c, axis=2)
    
    return image * (1 - shadow_mask * shadow_intensity)

def add_ultrasound_speckle(image, variance_range=(0.01, 0.1)):
    """Add ultrasound-specific speckle noise"""
    variance = np.random.uniform(*variance_range)
    noise = np.random.normal(1, variance, image.shape)
    return np.clip(image * noise, 0, 1)

# Transformation functions
def ultrasound_shadow_transform(image, **kwargs):
    return add_ultrasound_shadow(image)

def ultrasound_speckle_transform(image, **kwargs):
    return add_ultrasound_speckle(image)

def identity_transform(image, **kwargs):
    return image

def get_enhanced_transforms(phase):
    """Get phase-specific augmentation pipeline"""
    spatial_transforms = [
        A.RandomRotate90(p=0.2),
        A.Flip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1, rotate_limit=20, 
            interpolation=1, border_mode=4, p=0.8
        )
    ]
    
    if phase == 1:
        spatial_transforms.append(
            A.ElasticTransform(alpha=120, sigma=120*0.05, alpha_affine=120*0.03, p=0.3)
        )
    elif phase == 2:
        spatial_transforms.append(
            A.ElasticTransform(alpha=80, sigma=80*0.05, alpha_affine=80*0.03, p=0.2)
        )

    return A.Compose([
        *spatial_transforms,
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50)),
            A.ImageCompression(quality_lower=80, quality_upper=100),
            A.GaussianBlur(blur_limit=(1, 3)),
        ], p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8)),
            A.RandomGamma(gamma_limit=(80, 120)),
        ], p=0.7),
        A.Lambda(image=ultrasound_shadow_transform, mask=identity_transform, p=0.3),
        A.Lambda(image=ultrasound_speckle_transform, mask=identity_transform, p=0.4)
    ])

class HC18Dataset(Dataset):
    def __init__(self, images_dir, masks_dir=None, csv_file=None, phase=3, 
                 is_train=True, transform=None, use_solid_masks=True, filter_files=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.is_train = is_train
        self.transform = transform
        self.use_solid_masks = use_solid_masks
        self.phase = phase
        
        # Set target dimensions (width, height)
        self.target_size = [(256, 192), (320, 240), (384, 288)][phase-1]
        self.width, self.height = self.target_size[0], self.target_size[1]
        
        # Load metadata and filter files
        self.metadata = pd.read_csv(csv_file) if csv_file else None
        self.image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('_HC.png')])
        if filter_files:
            self.image_files = [f for f in self.image_files if f in filter_files]
        
        if is_train and not transform:
            self.transform = get_enhanced_transforms(phase)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_filename = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_filename)
        
        # Load and resize image (keep as uint8)
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        # Resize with explicit dimensions
        image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        
        # Get metadata
        pixel_size = 0.1  # Default
        if self.metadata is not None:
            try:
                pixel_size = self.metadata.loc[
                    self.metadata['filename'] == img_filename, 'pixel size (mm)'
                ].values[0]
            except:
                pass
        
        output = {
            'filename': img_filename,
            'pixel_size': pixel_size,
            'trimester': 3 if pixel_size < 0.13 else 2 if pixel_size < 0.25 else 1
        }

        if self.is_train and self.masks_dir:
            # Load and process mask
            mask = self._load_mask(img_filename)
            mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
            
            # Apply transformations on uint8 data
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image, mask = augmented['image'], augmented['mask']
            
            # Normalize and convert to tensors
            image_tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
            mask_tensor = torch.from_numpy((mask > 0).astype(np.float32))
            
            # Verify tensor dimensions
            if image_tensor.shape != (1, self.height, self.width):
                image_tensor = image_tensor.view(1, self.height, self.width)
            if mask_tensor.shape != (self.height, self.width):
                mask_tensor = mask_tensor.view(self.height, self.width)
            
            output.update({
                'image': image_tensor,
                'mask': mask_tensor
            })
        else:
            # Validation/test case
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            
            image_tensor = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)
            if image_tensor.shape != (1, self.height, self.width):
                image_tensor = image_tensor.view(1, self.height, self.width)
            output['image'] = image_tensor

        return output

    def _load_mask(self, img_filename):
        """Handle different mask naming conventions"""
        base_name = img_filename.replace('_HC.png', '')
        extensions = ['_HC_Solid.png', '_HC_Annotation.png', '_HC.png']
        
        for ext in extensions:
            mask_path = os.path.join(self.masks_dir, base_name + ext)
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    return mask
        
        print(f"Warning: No mask found for {img_filename}, using empty mask")
        return np.zeros((self.height, self.width), dtype=np.uint8)

def custom_collate_fn(batch):
    """Custom collate function with proper resizing"""
    if not batch:
        return None
    
    if isinstance(batch[0], dict):
        return_dict = {}
        for key in batch[0].keys():
            if key in ['image', 'mask']:
                # Check for shape inconsistencies
                tensors = [d[key] for d in batch if key in d]
                shapes = [tuple(t.shape) for t in tensors]
                
                if len(set(shapes)) > 1:
                    print(f"Resizing {key} tensors to common shape")
                    shape_counter = Counter(shapes)
                    most_common_shape = shape_counter.most_common(1)[0][0]
                    
                    resized_tensors = []
                    for t in tensors:
                        if tuple(t.shape) != most_common_shape:
                            if key == 'image':
                                # Image: bilinear interpolation
                                t = F.interpolate(
                                    t.unsqueeze(0), 
                                    size=most_common_shape[-2:],
                                    mode='bilinear',
                                    align_corners=False
                                ).squeeze(0)
                            else:  # mask
                                # Mask: nearest neighbor interpolation
                                t = F.interpolate(
                                    t.unsqueeze(0).unsqueeze(0),
                                    size=most_common_shape,
                                    mode='nearest'
                                ).squeeze(0).squeeze(0)
                            resized_tensors.append(t)
                        else:
                            resized_tensors.append(t)
                    
                    try:
                        return_dict[key] = torch.stack(resized_tensors)
                    except RuntimeError as e:
                        print(f"Error stacking resized {key} tensors: {e}")
                        return None
                else:
                    return_dict[key] = torch.stack(tensors)
            
            elif key in ['pixel_size', 'trimester']:
                return_dict[key] = torch.tensor([d[key] for d in batch if key in d])
            else:
                return_dict[key] = [d[key] for d in batch if key in d]
        
        return return_dict
    else:
        from torch.utils.data.dataloader import default_collate
        return default_collate(batch)