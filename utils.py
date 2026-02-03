"""
Utility functions for AI-generated content detection
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import json
import yaml
from PIL import Image
import cv2


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for explainability
    Shows which regions of the image influenced the decision
    """
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_image, class_idx=None):
        """
        Generate Class Activation Map
        
        Args:
            input_image: Input tensor (1, C, H, W)
            class_idx: Target class index (None for predicted class)
        
        Returns:
            CAM heatmap
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_image)
        
        if class_idx is None:
            class_idx = output['detection_logits'].argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        score = output['detection_logits'][0, class_idx]
        score.backward()
        
        # Generate CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.nn.functional.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / cam.max()
        
        return cam.squeeze().cpu().numpy()


class ModelAnalyzer:
    """
    Analyze and profile the model
    """
    
    @staticmethod
    def count_parameters(model) -> Dict[str, int]:
        """Count model parameters"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': total_params - trainable_params
        }
    
    @staticmethod
    def estimate_memory(model, batch_size=1, img_size=224):
        """Estimate GPU memory usage"""
        # Parameter memory
        param_memory = sum(p.numel() * p.element_size() for p in model.parameters())
        
        # Activation memory (rough estimate)
        # Assuming FP32 and various intermediate tensors
        activation_memory = batch_size * 3 * img_size * img_size * 4 * 20  # Rough multiplier
        
        total_mb = (param_memory + activation_memory) / (1024 ** 2)
        
        return {
            'parameters_mb': param_memory / (1024 ** 2),
            'activations_mb': activation_memory / (1024 ** 2),
            'total_mb': total_mb,
            'total_gb': total_mb / 1024
        }
    
    @staticmethod
    def profile_inference_speed(model, input_shape=(1, 3, 224, 224), 
                               num_runs=100, warmup=10, device='cuda'):
        """Profile inference speed"""
        import time
        
        model = model.to(device)
        model.eval()
        
        dummy_input = torch.randn(input_shape).to(device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(dummy_input)
        
        # Benchmark
        if device == 'cuda':
            torch.cuda.synchronize()
        
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.time()
                _ = model(dummy_input)
                if device == 'cuda':
                    torch.cuda.synchronize()
                times.append(time.time() - start)
        
        times = np.array(times)
        
        return {
            'mean_ms': times.mean() * 1000,
            'std_ms': times.std() * 1000,
            'min_ms': times.min() * 1000,
            'max_ms': times.max() * 1000,
            'fps': 1.0 / times.mean()
        }


class DatasetStatistics:
    """
    Compute and visualize dataset statistics
    """
    
    @staticmethod
    def compute_class_distribution(dataset) -> Dict:
        """Compute class distribution in dataset"""
        real_count = 0
        fake_count = 0
        generator_counts = {}
        
        for sample in dataset.samples:
            if sample['is_fake'] == 0:
                real_count += 1
            else:
                fake_count += 1
                gen = sample['generator']
                generator_counts[gen] = generator_counts.get(gen, 0) + 1
        
        return {
            'real': real_count,
            'fake': fake_count,
            'total': len(dataset.samples),
            'real_ratio': real_count / len(dataset.samples),
            'fake_ratio': fake_count / len(dataset.samples),
            'generators': generator_counts
        }
    
    @staticmethod
    def plot_distribution(stats, save_path=None):
        """Plot class distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Real vs Fake
        axes[0].bar(['Real', 'Fake'], [stats['real'], stats['fake']])
        axes[0].set_title('Real vs Fake Distribution')
        axes[0].set_ylabel('Count')
        axes[0].grid(True, alpha=0.3)
        
        # Generator distribution
        if stats['generators']:
            gen_names = list(stats['generators'].keys())
            gen_counts = list(stats['generators'].values())
            axes[1].bar(gen_names, gen_counts)
            axes[1].set_title('Generator Distribution')
            axes[1].set_ylabel('Count')
            axes[1].set_xlabel('Generator')
            axes[1].grid(True, alpha=0.3)
            plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


class CheckpointManager:
    """
    Manage model checkpoints
    """
    
    def __init__(self, checkpoint_dir: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def save(self, model, optimizer, epoch, metrics, filename='checkpoint.pth'):
        """Save checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics
        }
        
        save_path = self.checkpoint_dir / filename
        torch.save(checkpoint, save_path)
        
        return save_path
    
    def load(self, model, optimizer=None, filename='checkpoint.pth'):
        """Load checkpoint"""
        load_path = self.checkpoint_dir / filename
        checkpoint = torch.load(load_path)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint['epoch'], checkpoint['metrics']
    
    def list_checkpoints(self):
        """List all checkpoints"""
        return sorted(self.checkpoint_dir.glob('*.pth'))
    
    def get_best_checkpoint(self, metric='accuracy'):
        """Get path to best checkpoint based on metric"""
        checkpoints = self.list_checkpoints()
        
        best_score = -1
        best_checkpoint = None
        
        for ckpt_path in checkpoints:
            try:
                ckpt = torch.load(ckpt_path)
                score = ckpt['metrics'].get(metric, -1)
                if score > best_score:
                    best_score = score
                    best_checkpoint = ckpt_path
            except:
                continue
        
        return best_checkpoint


class MetricsLogger:
    """
    Log and visualize training metrics
    """
    
    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': []
        }
    
    def log(self, epoch, **kwargs):
        """Log metrics for an epoch"""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)
        
        # Save to JSON
        with open(self.log_dir / 'metrics.json', 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def plot_metrics(self, save_path=None):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Loss curves
        if self.metrics['train_loss']:
            axes[0, 0].plot(self.metrics['train_loss'], label='Train')
            if self.metrics['val_loss']:
                axes[0, 0].plot(self.metrics['val_loss'], label='Validation')
            axes[0, 0].set_title('Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy curves
        if self.metrics['train_acc']:
            axes[0, 1].plot(self.metrics['train_acc'], label='Train')
            if self.metrics['val_acc']:
                axes[0, 1].plot(self.metrics['val_acc'], label='Validation')
            axes[0, 1].set_title('Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy (%)')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate
        if self.metrics['learning_rate']:
            axes[1, 0].plot(self.metrics['learning_rate'])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('LR')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Remove empty subplot
        fig.delaxes(axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


def export_to_onnx(model, save_path, input_shape=(1, 3, 224, 224)):
    """
    Export PyTorch model to ONNX format for deployment
    
    Args:
        model: PyTorch model
        save_path: Path to save ONNX model
        input_shape: Input tensor shape
    """
    model.eval()
    dummy_input = torch.randn(input_shape)
    
    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['detection_logits', 'generator_logits', 'confidence'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'detection_logits': {0: 'batch_size'},
            'generator_logits': {0: 'batch_size'},
            'confidence': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to {save_path}")


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML or JSON file
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if config_path.suffix in ['.yaml', '.yml']:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    elif config_path.suffix == '.json':
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        raise ValueError(f"Unsupported config format: {config_path.suffix}")
    
    return config


def save_config(config: Dict, save_path: str):
    """
    Save configuration to file
    
    Args:
        config: Configuration dictionary
        save_path: Path to save configuration
    """
    save_path = Path(save_path)
    
    if save_path.suffix in ['.yaml', '.yml']:
        with open(save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    elif save_path.suffix == '.json':
        with open(save_path, 'w') as f:
            json.dump(config, f, indent=2)
    else:
        raise ValueError(f"Unsupported config format: {save_path.suffix}")


if __name__ == "__main__":
    print("Utility Functions:")
    print("=" * 60)
    print("\nAvailable utilities:")
    print("1. GradCAM - Class activation mapping")
    print("2. ModelAnalyzer - Model profiling and analysis")
    print("3. DatasetStatistics - Dataset analysis")
    print("4. CheckpointManager - Checkpoint management")
    print("5. MetricsLogger - Metrics logging and visualization")
    print("6. export_to_onnx - Export model to ONNX")
    print("7. load_config/save_config - Configuration management")
