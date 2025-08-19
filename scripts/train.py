# train.py
import os
import argparse
import torch
import numpy as np
import random
from pathlib import Path
from sklearn.model_selection import train_test_split
import sys
import gc

# Add project root to path
sys.path.append(str(Path(__file__).parent.absolute()))

from configs.config import *
from torch.utils.data import DataLoader, Sampler
from src.preprocessing.dataset import HC18Dataset, custom_collate_fn, get_enhanced_transforms
from src.model.nnunet import MemoryEfficientUNet
from src.training.trainer import MemoryEfficientTrainer

def set_seed(seed):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_partial_state_dict(model, state_dict):
    """Load weights where shapes match, ignore mismatched layers"""
    model_dict = model.state_dict()
    
    # Filter out mismatched keys
    filtered_dict = {k: v for k, v in state_dict.items() 
                    if k in model_dict and model_dict[k].shape == v.shape}
    
    # Update model dict
    model_dict.update(filtered_dict)
    
    # Load the filtered dict
    model.load_state_dict(model_dict)
    
    # Report loading stats
    matched_keys = len(filtered_dict)
    total_keys = len(state_dict)
    print(f"Loaded {matched_keys}/{total_keys} layers from checkpoint")
    
    return model

def get_image_groups(image_files):
    """
    Group images from the same examination together
    
    Args:
        image_files: List of image filenames
        
    Returns:
        Dictionary mapping examination ID to list of filenames
    """
    image_groups = {}
    
    for filename in image_files:
        # Extract base ID from filename
        if '_HC.png' in filename:
            # Handle different naming patterns
            if filename.count('_') > 1:
                # For files like 010_2HC.png, get the base ID (010)
                base_id = filename.split('_')[0]
            else:
                # For regular files like 010_HC.png
                base_id = filename.replace('_HC.png', '')
            
            # Add to group
            if base_id not in image_groups:
                image_groups[base_id] = []
            image_groups[base_id].append(filename)
    
    return image_groups

def get_phase_config(phase, previous_checkpoint=None):
    """
    Get phase-specific training configuration
    
    Args:
        phase: Training phase (1, 2, or 3)
        previous_checkpoint: Path to previous phase checkpoint (for transfer learning)
        
    Returns:
        Dictionary with phase configuration
    """
    phase_config = PHASE_CONFIGS[phase].copy()
    
    # Define common parameters
    phase_config['lr'] = 1e-4
    phase_config['weight_decay'] = 1e-5
    phase_config['mixed_precision'] = True
    phase_config['use_attention'] = phase >= 2  # Use attention gates in phases 2 and 3
    
    # Phase-specific parameters
    if phase == 1:
        # Phase 1: Initial training
        phase_config['unfreezing'] = 'all'  # Train all layers
        phase_config['early_stopping_patience'] = 15
        phase_config['dropout'] = 0.1  # Moderate dropout
    elif phase == 2:
        # Phase 2: Progressive unfreezing
        phase_config['unfreezing'] = 'progressive'  # Gradually unfreeze layers
        phase_config['early_stopping_patience'] = 10
        phase_config['dropout'] = 0.05  # Lighter dropout
    else:  # phase == 3
        # Phase 3: Fine-tuning
        phase_config['unfreezing'] = 'last_half'  # Only unfreeze last half of network initially
        phase_config['early_stopping_patience'] = 7
        phase_config['dropout'] = 0.0  # No dropout
    
    # Transfer learning config if previous checkpoint provided
    if previous_checkpoint:
        phase_config['transfer_learning'] = True
        phase_config['previous_checkpoint'] = previous_checkpoint
    else:
        phase_config['transfer_learning'] = False
    
    return phase_config

def apply_progressive_unfreezing(model, epoch, total_epochs, strategy='progressive'):
    """
    Apply progressive unfreezing strategy
    
    Args:
        model: Neural network model
        epoch: Current epoch
        total_epochs: Total number of epochs
        strategy: Unfreezing strategy
    """
    if strategy == 'all':
        # Train all layers from the beginning
        for param in model.parameters():
            param.requires_grad = True
    
    elif strategy == 'progressive':
        # Start with decoder unfrozen, gradually unfreeze encoder
        if epoch == 0:
            # Freeze encoder, unfreeze decoder
            for name, param in model.named_parameters():
                param.requires_grad = 'decoder' in name or 'head' in name
        
        # Unfreeze encoder parts progressively
        unfreeze_milestones = [
            total_epochs // 5,  # Unfreeze last encoder block at 20%
            total_epochs // 3,  # Unfreeze second-last encoder block at 33%
            total_epochs // 2   # Unfreeze all at 50%
        ]
        
        if epoch == unfreeze_milestones[0]:
            print("Unfreezing last encoder block")
            for name, param in model.named_parameters():
                if 'encoder.enc_blocks.4' in name:  # Adjust index based on actual encoder depth
                    param.requires_grad = True
        
        elif epoch == unfreeze_milestones[1]:
            print("Unfreezing second-last encoder block")
            for name, param in model.named_parameters():
                if 'encoder.enc_blocks.3' in name:  # Adjust index based on actual encoder depth
                    param.requires_grad = True
        
        elif epoch == unfreeze_milestones[2]:
            print("Unfreezing all layers")
            for param in model.parameters():
                param.requires_grad = True
    
    elif strategy == 'last_half':
        # Only unfreeze last half of network
        if epoch == 0:
            # Freeze first half of encoder
            encoder_depth = len(model.encoder.enc_blocks)
            half_depth = encoder_depth // 2
            
            for name, param in model.named_parameters():
                # Freeze early encoder blocks
                if any(f'encoder.enc_blocks.{i}' in name for i in range(half_depth)):
                    param.requires_grad = False
                else:
                    param.requires_grad = True
        
        # Unfreeze all at halfway point
        if epoch == total_epochs // 2:
            print("Unfreezing all layers")
            for param in model.parameters():
                param.requires_grad = True

# Custom sampler for grouping related images
class ExaminationGroupSampler(Sampler):
    """
    Sampler that ensures all images from the same examination are in the same batch
    """
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # Extract examination ID for each image
        self.examination_ids = []
        self.examination_to_indices = {}
        
        for idx, filename in enumerate(dataset.image_files):
            # Extract examination ID
            if '_HC.png' in filename:
                # Handle different naming patterns
                if filename.count('_') > 1:
                    # For files like 010_2HC.png, get the base ID (010)
                    base_id = filename.split('_')[0]
                else:
                    # For regular files like 010_HC.png
                    base_id = filename.replace('_HC.png', '')
                
                # Add to examination tracking
                if base_id not in self.examination_to_indices:
                    self.examination_to_indices[base_id] = []
                    self.examination_ids.append(base_id)
                
                self.examination_to_indices[base_id].append(idx)
        
        # Create batches
        self.batches = self._create_batches()
        
    def _create_batches(self):
        """Create batches ensuring related examinations stay together"""
        # Start with examination IDs
        examination_ids = self.examination_ids.copy()
        if self.shuffle:
            random.shuffle(examination_ids)
        
        batches = []
        current_batch = []
        current_size = 0
        
        for exam_id in examination_ids:
            # Get indices for this examination
            indices = self.examination_to_indices[exam_id]
            exam_size = len(indices)
            
            # If adding this examination would exceed batch size, start a new batch
            if current_size + exam_size > self.batch_size and current_size > 0:
                batches.append(current_batch)
                current_batch = []
                current_size = 0
            
            # Add examination to current batch
            current_batch.extend(indices)
            current_size += exam_size
            
            # If batch is now full, start a new one
            if current_size >= self.batch_size:
                batches.append(current_batch)
                current_batch = []
                current_size = 0
        
        # Add any remaining items
        if current_size > 0:
            batches.append(current_batch)
        
        return batches
    
    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.batches)
        
        for batch in self.batches:
            # Shuffle within batch
            if self.shuffle:
                random.shuffle(batch)
            
            for idx in batch:
                yield idx
    
    def __len__(self):
        return len(self.dataset)

# Modified Dataset with consistent augmentations for same examination
class ConsistentAugmentationDataset(HC18Dataset):
    """
    Dataset that applies the same augmentation to all images from the same examination
    """
    def __init__(self, *args, **kwargs):
        super(ConsistentAugmentationDataset, self).__init__(*args, **kwargs)
        
        # Create mapping from filename to examination ID
        self.filename_to_exam_id = {}
        for filename in self.image_files:
            if '_HC.png' in filename:
                # Handle different naming patterns
                if filename.count('_') > 1:
                    # For files like 010_2HC.png, get the base ID (010)
                    base_id = filename.split('_')[0]
                else:
                    # For regular files like 010_HC.png
                    base_id = filename.replace('_HC.png', '')
                
                self.filename_to_exam_id[filename] = base_id
        
        # Store augmentation seeds by examination ID
        self.exam_seeds = {}
    
    def __getitem__(self, idx):
        # Get image filename
        img_filename = self.image_files[idx]
        
        # Get examination ID
        exam_id = self.filename_to_exam_id.get(img_filename)
        
        # Generate or retrieve seed for this examination
        if exam_id not in self.exam_seeds:
            self.exam_seeds[exam_id] = random.randint(0, 2**32-1)
        
        # Set seed for consistent augmentation
        old_state = random.getstate()
        random.seed(self.exam_seeds[exam_id])
        
        # Get item as usual (with consistent augmentation)
        result = super().__getitem__(idx)
        
        # Restore random state
        random.setstate(old_state)
        
        return result

def main(args):
    # Set random seed
    set_seed(args.seed)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get enhanced phase configuration
    phase_config = get_phase_config(args.phase, args.resume)
    
    # Get enhanced transforms
    train_transform = get_enhanced_transforms(args.phase)
    val_transform = None  # No augmentations for validation
    
    # Get image files
    all_image_files = sorted([f for f in os.listdir(TRAINING_IMAGES_DIR) if f.endswith('_HC.png')])
    
    # Group images from the same examination
    image_groups = get_image_groups(all_image_files)
    group_ids = list(image_groups.keys())
    
    # Split the groups instead of individual files
    train_groups, val_groups = train_test_split(group_ids, test_size=0.2, random_state=args.seed)
    
    # Flatten groups into file lists
    train_files = []
    for group_id in train_groups:
        train_files.extend(image_groups[group_id])
    
    val_files = []
    for group_id in val_groups:
        val_files.extend(image_groups[group_id])
    
    print(f"All files: {len(all_image_files)}, Train: {len(train_files)}, Val: {len(val_files)}")
    print(f"Groups: Total={len(group_ids)}, Train={len(train_groups)}, Val={len(val_groups)}")
    
    # Use consistent augmentation dataset if requested
    if args.consistent_augmentation:
        print("Using consistent augmentation for related examinations")
        dataset_class = ConsistentAugmentationDataset
    else:
        dataset_class = HC18Dataset
    
    # Create datasets with specified files
    train_dataset = dataset_class(
        images_dir=TRAINING_IMAGES_DIR,
        masks_dir=TRAINING_MASKS_DIR,
        csv_file=TRAINING_CSV,
        phase=args.phase,
        is_train=True,
        transform=train_transform,
        use_solid_masks=True,
        filter_files=train_files
    )
    
    val_dataset = dataset_class(
        images_dir=TRAINING_IMAGES_DIR,
        masks_dir=TRAINING_MASKS_DIR,
        csv_file=TRAINING_CSV,
        phase=args.phase,
        is_train=True,
        transform=val_transform,
        use_solid_masks=True,
        filter_files=val_files
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    
    # Create model with enhanced configuration
    model = MemoryEfficientUNet(
        in_channels=1, 
        out_channels=1, 
        init_features=phase_config['features'],
        depth=phase_config['depth'],
        dropout=phase_config['dropout'],
        use_attention=phase_config['use_attention']
    )
    
    # Enable gradient checkpointing for memory efficiency (phase 3)
    if args.phase == 3:
        model.enable_gradient_checkpointing()
    
    # Resume from checkpoint if specified
    if phase_config['transfer_learning']:
        print(f"Loading checkpoint from {phase_config['previous_checkpoint']}")
        checkpoint = torch.load(phase_config['previous_checkpoint'], map_location=device)
        load_partial_state_dict(model, checkpoint['model_state_dict'])
    elif args.resume:
        print(f"Resuming from checkpoint {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    # Use examination-grouped sampler if requested
    if args.group_examinations:
        print("Using examination-grouped sampler")
        train_sampler = ExaminationGroupSampler(
            train_dataset, 
            batch_size=phase_config['batch_size'],
            shuffle=True
        )
        val_sampler = ExaminationGroupSampler(
            val_dataset, 
            batch_size=phase_config['batch_size'],
            shuffle=False
        )
        
        # Create data loaders with sampler
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_sampler=val_sampler,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn
        )
    else:
        # Use regular data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=phase_config['batch_size'],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=phase_config['batch_size'],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=custom_collate_fn
        )
    
    # Create trainer with enhanced parameters
    trainer = MemoryEfficientTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=phase_config['batch_size'],
        num_epochs=args.epochs if args.epochs else phase_config['epochs'],
        lr=args.learning_rate if args.learning_rate else phase_config['lr'],
        checkpoint_dir=CHECKPOINT_DIR,
        mixed_precision=phase_config['mixed_precision'],
        phase=args.phase,
        gradient_accumulation_steps=phase_config['grad_accumulation'],
        early_stopping_patience=phase_config['early_stopping_patience'],
        train_loader=train_loader,
        val_loader=val_loader
    )
    
    # Apply progressive unfreezing based on phase-specific strategy
    total_epochs = args.epochs if args.epochs else phase_config['epochs']
    for epoch in range(total_epochs):
        apply_progressive_unfreezing(
            model, epoch, total_epochs, strategy=phase_config['unfreezing']
        )
    
    # Train the model
    trainer.train()
    
    # Clean up
    gc.collect()
    torch.cuda.empty_cache()
    
    print("Training completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HC18 segmentation model")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3], help="Training phase")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--group_examinations", action="store_true", 
                      help="Group images from same examination in batches")
    parser.add_argument("--consistent_augmentation", action="store_true", 
                      help="Use same augmentation for images from same examination")
    
    args = parser.parse_args()
    main(args)