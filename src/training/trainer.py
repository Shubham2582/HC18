# src/training/trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import os
import time
import gc
from tqdm import tqdm
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.training.losses import CombinedLoss
from src.utils.metrics import dice_coefficient, hausdorff_distance

class MemoryEfficientTrainer:
    """
    Memory-efficient trainer for nnU-Net on limited hardware.
    
    Args:
        model: Neural network model
        train_dataset: Training dataset
        val_dataset: Validation dataset
        batch_size: Batch size for training
        num_epochs: Number of training epochs
        lr: Initial learning rate
        checkpoint_dir: Directory to save model checkpoints
        mixed_precision: Whether to use mixed precision training
        phase: Training phase (1, 2, or 3)
        gradient_accumulation_steps: Number of steps for gradient accumulation
        early_stopping_patience: Patience for early stopping
        collate_fn: Custom collate function for DataLoader
        train_loader: Optional pre-created training DataLoader
        val_loader: Optional pre-created validation DataLoader
    """
    def __init__(self, 
                 model, 
                 train_dataset, 
                 val_dataset, 
                 batch_size=4,
                 num_epochs=100, 
                 lr=1e-4,
                 checkpoint_dir='./checkpoints',
                 mixed_precision=True,
                 phase=3,
                 gradient_accumulation_steps=2,
                 early_stopping_patience=10,
                 collate_fn=None,
                 train_loader=None,
                 val_loader=None):
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.checkpoint_dir = checkpoint_dir
        self.mixed_precision = mixed_precision
        self.phase = phase
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.early_stopping_patience = early_stopping_patience
        
        # Create loss function with enhanced boundary loss
        self.criterion = CombinedLoss(phase=phase, use_enhanced_boundary=True)
        
        # Create optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=lr, 
            weight_decay=1e-5
        )
        
        # Create cosine annealing scheduler with warm restarts
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, 
            T_0=30, 
            T_mult=1, 
            eta_min=1e-6
        )
        
        # Setup AMP if mixed precision is enabled
        self.scaler = torch.amp.GradScaler() if mixed_precision else None
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Initialize metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.val_dices = []
        self.val_hds = []
        self.best_val_dice = 0.0
        self.best_val_hd = float('inf')
        self.patience_counter = 0

        # Use the provided collate_fn or default
        collate_fn = collate_fn or torch.utils.data.dataloader.default_collate
        
        # Handle data loaders (FIXED SECTION)
        if train_loader and val_loader:
            self.train_loader = train_loader
            self.val_loader = val_loader
        else:
            # Create new data loaders with prefetch factor
            self.train_loader = DataLoader(
                train_dataset, 
                batch_size=batch_size, 
                shuffle=True, 
                num_workers=4, 
                pin_memory=True, 
                collate_fn=collate_fn,
                prefetch_factor=2
            )
            
            self.val_loader = DataLoader(
                val_dataset, 
                batch_size=batch_size, 
                shuffle=False, 
                num_workers=4, 
                pin_memory=True, 
                collate_fn=collate_fn,
                prefetch_factor=2
            )
    
    def train_epoch(self):
        """Train for one epoch with optimized memory usage"""
        self.model.train()
        epoch_loss = 0
        step = 0
        
        # Reset gradients at the beginning
        self.optimizer.zero_grad()
        
        # Use tqdm for progress bar
        with tqdm(self.train_loader, desc="Training", unit="batch") as progress:
            for batch_idx, batch in enumerate(progress):
                # Move to device with memory pinning
                images = batch['image'].to(self.device, non_blocking=True)
                masks = batch['mask'].to(self.device, non_blocking=True)
                
                # Forward pass with mixed precision
                if self.mixed_precision:
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                        loss = loss / self.gradient_accumulation_steps
                    
                    # Backward pass with gradient scaling
                    self.scaler.scale(loss).backward()
                    
                    # Apply gradient clipping to prevent instability
                    if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                    loss = loss / self.gradient_accumulation_steps
                    
                    # Backward pass
                    loss.backward()
                    
                    # Update weights and apply gradient clipping
                    if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                
                # Update metrics
                epoch_loss += loss.item() * self.gradient_accumulation_steps
                step += 1
                
                # Update progress bar
                progress.set_postfix(loss=loss.item() * self.gradient_accumulation_steps)
                
                # Update learning rate every few batches for smoother annealing
                if batch_idx % (4 * self.gradient_accumulation_steps) == 0:
                    self.scheduler.step(epoch_loss / step)
                
                # Explicitly clear GPU memory
                del images, masks, outputs, loss
                if step % 10 == 0:
                    torch.cuda.empty_cache()
        
        # Return average loss
        return epoch_loss / len(self.train_loader)
    
    def validate(self):
        """Validate the model with optimized metrics calculation"""
        self.model.eval()
        val_loss = 0
        dice_scores = []
        hausdorff_distances = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation", unit="batch"):
                images = batch['image'].to(self.device, non_blocking=True)
                masks = batch['mask'].to(self.device, non_blocking=True)
                
                # Forward pass
                if self.mixed_precision:
                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                # Compute metrics
                val_loss += loss.item()
                preds = (torch.sigmoid(outputs) > 0.5).float()
                
                # Calculate Dice and Hausdorff for each sample
                for i in range(preds.size(0)):
                    # Dice coefficient (vectorized for speed)
                    pred_flat = preds[i, 0].view(-1).cpu().numpy()
                    mask_flat = masks[i].view(-1).cpu().numpy()
                    intersection = np.sum(pred_flat * mask_flat)
                    dice = (2. * intersection) / (np.sum(pred_flat) + np.sum(mask_flat) + 1e-8)
                    dice_scores.append(dice)
                    
                    # Calculate Hausdorff distance with percentile for robustness
                    if self.phase >= 2:  # Only for phases 2 and 3
                        from src.postprocessing.ellipse_fitting import calculate_hausdorff_distance
                        hd = calculate_hausdorff_distance(
                            preds[i, 0].cpu().numpy(), 
                            masks[i].cpu().numpy(),
                            percentile=95  # Use 95th percentile for robustness
                        )
                        hausdorff_distances.append(hd)
                
                # Clear GPU memory
                del images, masks, outputs, preds
        
        # Calculate average metrics
        avg_val_loss = val_loss / len(self.val_loader)
        avg_dice = np.mean(dice_scores)
        
        if self.phase >= 2 and hausdorff_distances:
            avg_hd = np.mean(hausdorff_distances)
            return avg_val_loss, avg_dice, avg_hd
        else:
            return avg_val_loss, avg_dice, None
    
    def train(self):
        """Full training loop with early stopping and learning rate management"""
        print(f"Starting training Phase {self.phase}...")
        print(f"Using device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Gradient accumulation steps: {self.gradient_accumulation_steps}")
        print(f"Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        print(f"Mixed precision: {self.mixed_precision}")
        print(f"Training batches per epoch: {len(self.train_loader)}")
        print(f"Validation batches per epoch: {len(self.val_loader)}")
        
        # Learning rate warmup for first epoch
        warmup_factor = 0.1
        warmup_iters = min(1000, len(self.train_loader))
        
        # Save initial learning rate
        initial_lr = [group['lr'] for group in self.optimizer.param_groups][0]
        
        for epoch in range(self.num_epochs):
            # Start timing
            start_time = time.time()
            
            print(f"Epoch {epoch+1}/{self.num_epochs}")
            
            # Apply learning rate warmup for first epoch
            if epoch == 0:
                for batch_idx, batch in enumerate(self.train_loader):
                    if batch_idx >= warmup_iters:
                        break
                    # Linear warmup
                    alpha = batch_idx / warmup_iters
                    warmup_lr = [initial_lr * (warmup_factor * (1.0 - alpha) + alpha) 
                                for _ in self.optimizer.param_groups]
                    for i, param_group in enumerate(self.optimizer.param_groups):
                        param_group['lr'] = warmup_lr[i]
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_results = self.validate()
            val_loss, val_dice = val_results[0], val_results[1]
            self.val_losses.append(val_loss)
            self.val_dices.append(val_dice)
            
            # Store Hausdorff distance if available
            val_hd = None
            if len(val_results) > 2 and val_results[2] is not None:
                val_hd = val_results[2]
                self.val_hds.append(val_hd)
            
            # Print metrics
            elapsed_time = time.time() - start_time
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")
            
            if val_hd is not None:
                print(f"Val Hausdorff Distance: {val_hd:.4f}")
            
            print(f"Epoch time: {elapsed_time:.2f}s")
            
            # Check for improvement
            improved = False
            
            # Primary metric for saving best model depends on phase
            if self.phase == 1:
                # Phase 1: Use Dice score
                if val_dice > self.best_val_dice:
                    self.best_val_dice = val_dice
                    improved = True
            else:
                # Phases 2 & 3: Consider both Dice and Hausdorff
                # Only save if either Dice improved significantly or HD decreased
                dice_improved = val_dice > self.best_val_dice + 0.001  # 0.1% improvement threshold
                hd_improved = val_hd is not None and val_hd < self.best_val_hd - 0.05  # 0.05mm improvement threshold
                
                if dice_improved or hd_improved:
                    if dice_improved:
                        self.best_val_dice = val_dice
                    if hd_improved and val_hd is not None:
                        self.best_val_hd = val_hd
                    improved = True
            
            # Save checkpoint if improved
            if improved:
                self.patience_counter = 0  # Reset patience counter
                checkpoint_path = os.path.join(
                    self.checkpoint_dir, 
                    f"best_model_phase{self.phase}.pth"
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_dice': val_dice,
                    'val_hd': val_hd,
                }, checkpoint_path)
                print(f"Saved best model checkpoint to {checkpoint_path}")
            else:
                # No improvement, increment patience counter
                self.patience_counter += 1
                print(f"No improvement for {self.patience_counter} epochs.")
                
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break
            
            # Also save at regular intervals
            if (epoch + 1) % 10 == 0:
                checkpoint_path = os.path.join(
                    self.checkpoint_dir, 
                    f"model_phase{self.phase}_epoch{epoch+1}.pth"
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_dice': val_dice,
                    'val_hd': val_hd,
                }, checkpoint_path)
            
            # Explicitly clear GPU memory
            gc.collect()
            torch.cuda.empty_cache()
        
        print("Training completed!")
        return self.train_losses, self.val_losses, self.val_dices, self.val_hds