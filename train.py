"""
Training pipeline for AI-generated content detection
Includes multi-task learning, adversarial training, and various optimization strategies
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import wandb
from pathlib import Path
import json
from typing import Dict, Optional
import time

from vit_detector import create_model
from dataset import get_dataloaders


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task learning:
    1. Detection loss (Binary cross-entropy)
    2. Generator classification loss (Cross-entropy)
    3. Confidence calibration loss
    """
    
    def __init__(
        self,
        detection_weight: float = 1.0,
        generator_weight: float = 0.5,
        confidence_weight: float = 0.3
    ):
        super().__init__()
        self.detection_weight = detection_weight
        self.generator_weight = generator_weight
        self.confidence_weight = confidence_weight
        
        self.detection_loss = nn.CrossEntropyLoss()
        self.generator_loss = nn.CrossEntropyLoss(ignore_index=-1)
        self.confidence_loss = nn.BCELoss()
    
    def forward(self, outputs, targets):
        """
        Args:
            outputs: Dictionary with 'detection_logits', 'generator_logits', 'confidence'
            targets: Dictionary with 'is_fake', 'generator'
        """
        # Detection loss
        det_loss = self.detection_loss(
            outputs['detection_logits'],
            targets['is_fake']
        )
        
        # Generator classification loss (only for fake images)
        fake_mask = targets['is_fake'] == 1
        if fake_mask.any():
            gen_loss = self.generator_loss(
                outputs['generator_logits'][fake_mask],
                targets['generator'][fake_mask]
            )
        else:
            gen_loss = torch.tensor(0.0, device=det_loss.device)
        
        # Confidence calibration loss
        # Confidence should be high when prediction is correct
        detection_pred = torch.argmax(outputs['detection_logits'], dim=1)
        correct_pred = (detection_pred == targets['is_fake']).float()
        conf_loss = self.confidence_loss(
            outputs['confidence'].squeeze(),
            correct_pred
        )
        
        # Combined loss
        total_loss = (
            self.detection_weight * det_loss +
            self.generator_weight * gen_loss +
            self.confidence_weight * conf_loss
        )
        
        return {
            'total_loss': total_loss,
            'detection_loss': det_loss,
            'generator_loss': gen_loss,
            'confidence_loss': conf_loss
        }


class Trainer:
    """
    Trainer class for AI-generated content detection
    """
    
    def __init__(
        self,
        model: nn.Module,
        dataloaders: Dict,
        config: Dict,
        device: str = 'cuda',
        use_wandb: bool = False
    ):
        self.model = model.to(device)
        self.dataloaders = dataloaders
        self.config = config
        self.device = device
        self.use_wandb = use_wandb
        
        # Loss function
        self.criterion = MultiTaskLoss(
            detection_weight=config.get('detection_weight', 1.0),
            generator_weight=config.get('generator_weight', 0.5),
            confidence_weight=config.get('confidence_weight', 0.3)
        )
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training
        self.scaler = GradScaler() if config.get('use_amp', True) else None
        
        # Metrics tracking
        self.best_val_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config.get('checkpoint_dir', './checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        if use_wandb:
            wandb.init(project=config.get('project_name', 'ai-detection'), config=config)
            wandb.watch(self.model, log='all', log_freq=100)
    
    def _create_optimizer(self):
        """Create optimizer with weight decay"""
        optimizer_type = self.config.get('optimizer', 'adamw')
        lr = self.config.get('learning_rate', 1e-4)
        weight_decay = self.config.get('weight_decay', 0.05)
        
        if optimizer_type == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=(0.9, 0.999)
            )
        elif optimizer_type == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        scheduler_type = self.config.get('scheduler', 'cosine')
        epochs = self.config.get('epochs', 100)
        
        if scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=epochs,
                eta_min=1e-6
            )
        elif scheduler_type == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif scheduler_type == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=5
            )
        else:
            return None
    
    def train_epoch(self, dataloader, epoch):
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        total_det_loss = 0
        total_gen_loss = 0
        total_conf_loss = 0
        
        correct_detection = 0
        correct_generator = 0
        total_samples = 0
        total_fake_samples = 0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            if 'image' in batch:
                inputs = batch['image'].to(self.device)
            else:
                inputs = batch['video'].to(self.device)
            
            targets = {
                'is_fake': batch['is_fake'].to(self.device),
                'generator': batch['generator'].to(self.device)
            }
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    outputs = self.model(inputs)
                    losses = self.criterion(outputs, targets)
                
                # Backward pass
                self.optimizer.zero_grad()
                self.scaler.scale(losses['total_loss']).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                losses = self.criterion(outputs, targets)
                
                self.optimizer.zero_grad()
                losses['total_loss'].backward()
                self.optimizer.step()
            
            # Update metrics
            total_loss += losses['total_loss'].item()
            total_det_loss += losses['detection_loss'].item()
            total_gen_loss += losses['generator_loss'].item()
            total_conf_loss += losses['confidence_loss'].item()
            
            # Calculate accuracy
            det_pred = torch.argmax(outputs['detection_logits'], dim=1)
            correct_detection += (det_pred == targets['is_fake']).sum().item()
            
            fake_mask = targets['is_fake'] == 1
            if fake_mask.any():
                gen_pred = torch.argmax(outputs['generator_logits'][fake_mask], dim=1)
                correct_generator += (gen_pred == targets['generator'][fake_mask]).sum().item()
                total_fake_samples += fake_mask.sum().item()
            
            total_samples += inputs.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': losses['total_loss'].item(),
                'det_acc': 100. * correct_detection / total_samples
            })
            
            # Log to wandb
            if self.use_wandb and batch_idx % 10 == 0:
                wandb.log({
                    'train/batch_loss': losses['total_loss'].item(),
                    'train/detection_loss': losses['detection_loss'].item(),
                    'train/generator_loss': losses['generator_loss'].item(),
                    'train/confidence_loss': losses['confidence_loss'].item(),
                })
        
        # Epoch metrics
        avg_loss = total_loss / len(dataloader)
        det_acc = 100. * correct_detection / total_samples
        gen_acc = 100. * correct_generator / total_fake_samples if total_fake_samples > 0 else 0
        
        return {
            'loss': avg_loss,
            'detection_accuracy': det_acc,
            'generator_accuracy': gen_acc,
            'detection_loss': total_det_loss / len(dataloader),
            'generator_loss': total_gen_loss / len(dataloader),
            'confidence_loss': total_conf_loss / len(dataloader)
        }
    
    @torch.no_grad()
    def validate(self, dataloader):
        """Validate the model"""
        self.model.eval()
        
        total_loss = 0
        correct_detection = 0
        correct_generator = 0
        total_samples = 0
        total_fake_samples = 0
        
        all_predictions = []
        all_targets = []
        all_confidences = []
        
        for batch in tqdm(dataloader, desc='Validation'):
            # Move to device
            if 'image' in batch:
                inputs = batch['image'].to(self.device)
            else:
                inputs = batch['video'].to(self.device)
            
            targets = {
                'is_fake': batch['is_fake'].to(self.device),
                'generator': batch['generator'].to(self.device)
            }
            
            # Forward pass
            outputs = self.model(inputs)
            losses = self.criterion(outputs, targets)
            
            total_loss += losses['total_loss'].item()
            
            # Calculate accuracy
            det_pred = torch.argmax(outputs['detection_logits'], dim=1)
            correct_detection += (det_pred == targets['is_fake']).sum().item()
            
            fake_mask = targets['is_fake'] == 1
            if fake_mask.any():
                gen_pred = torch.argmax(outputs['generator_logits'][fake_mask], dim=1)
                correct_generator += (gen_pred == targets['generator'][fake_mask]).sum().item()
                total_fake_samples += fake_mask.sum().item()
            
            total_samples += inputs.size(0)
            
            # Store predictions for additional metrics
            all_predictions.extend(det_pred.cpu().numpy())
            all_targets.extend(targets['is_fake'].cpu().numpy())
            all_confidences.extend(outputs['confidence'].cpu().numpy())
        
        avg_loss = total_loss / len(dataloader)
        det_acc = 100. * correct_detection / total_samples
        gen_acc = 100. * correct_generator / total_fake_samples if total_fake_samples > 0 else 0
        
        # Calculate additional metrics
        from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_targets, all_predictions, average='binary'
        )
        
        try:
            auc = roc_auc_score(all_targets, all_confidences)
        except:
            auc = 0.0
        
        return {
            'loss': avg_loss,
            'detection_accuracy': det_acc,
            'generator_accuracy': gen_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc
        }
    
    def train(self, num_epochs: int):
        """Main training loop"""
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            
            # Training
            train_metrics = self.train_epoch(
                self.dataloaders['train'],
                epoch
            )
            
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Det Acc: {train_metrics['detection_accuracy']:.2f}%, "
                  f"Gen Acc: {train_metrics['generator_accuracy']:.2f}%")
            
            # Validation
            if 'val' in self.dataloaders:
                val_metrics = self.validate(self.dataloaders['val'])
                
                print(f"Val Loss: {val_metrics['loss']:.4f}, "
                      f"Det Acc: {val_metrics['detection_accuracy']:.2f}%, "
                      f"F1: {val_metrics['f1_score']:.4f}, "
                      f"AUC: {val_metrics['auc']:.4f}")
                
                # Log to wandb
                if self.use_wandb:
                    wandb.log({
                        'epoch': epoch,
                        'train/loss': train_metrics['loss'],
                        'train/detection_accuracy': train_metrics['detection_accuracy'],
                        'train/generator_accuracy': train_metrics['generator_accuracy'],
                        'val/loss': val_metrics['loss'],
                        'val/detection_accuracy': val_metrics['detection_accuracy'],
                        'val/f1_score': val_metrics['f1_score'],
                        'val/auc': val_metrics['auc'],
                        'learning_rate': self.optimizer.param_groups[0]['lr']
                    })
                
                # Save best model
                if val_metrics['detection_accuracy'] > self.best_val_acc:
                    self.best_val_acc = val_metrics['detection_accuracy']
                    self.save_checkpoint(epoch, val_metrics, 'best_model.pth')
                    print(f"✓ New best model saved! Accuracy: {self.best_val_acc:.2f}%")
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['detection_accuracy'])
                else:
                    self.scheduler.step()
            
            # Save checkpoint every N epochs
            if epoch % self.config.get('save_freq', 10) == 0:
                self.save_checkpoint(epoch, train_metrics, f'checkpoint_epoch_{epoch}.pth')
        
        print("\nTraining completed!")
        if self.use_wandb:
            wandb.finish()
    
    def save_checkpoint(self, epoch, metrics, filename):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, self.checkpoint_dir / filename)
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return checkpoint['epoch'], checkpoint['metrics']


if __name__ == "__main__":
    # Example training configuration
    config = {
        'model_type': 'image',
        'img_size': 224,
        'batch_size': 32,
        'num_workers': 4,
        'epochs': 100,
        'learning_rate': 1e-4,
        'weight_decay': 0.05,
        'optimizer': 'adamw',
        'scheduler': 'cosine',
        'use_amp': True,
        'detection_weight': 1.0,
        'generator_weight': 0.5,
        'confidence_weight': 0.3,
        'checkpoint_dir': './checkpoints',
        'save_freq': 10,
        'project_name': 'ai-detection-vit'
    }
    
    print("Training configuration:")
    print(json.dumps(config, indent=2))
    
    print("\nNote: To run training, you need to:")
    print("1. Prepare your dataset in the required directory structure")
    print("2. Update the data paths in the code")
    print("3. Install required dependencies: torch, torchvision, wandb, sklearn, tqdm, einops")
