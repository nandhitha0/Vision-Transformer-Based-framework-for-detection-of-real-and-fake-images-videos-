"""
Example configuration files for different training scenarios
"""

# Configuration 1: Fast prototyping (smaller model, fewer epochs)
FAST_PROTOTYPE_CONFIG = {
    'model_type': 'image',
    'img_size': 224,
    'embed_dim': 384,  # Smaller than default
    'depth': 6,  # Fewer layers
    'num_heads': 6,
    'batch_size': 64,
    'num_workers': 4,
    'epochs': 30,
    'learning_rate': 2e-4,
    'weight_decay': 0.03,
    'optimizer': 'adamw',
    'scheduler': 'cosine',
    'use_amp': True,
    'detection_weight': 1.0,
    'generator_weight': 0.5,
    'confidence_weight': 0.3,
    'checkpoint_dir': './checkpoints/fast_prototype',
    'save_freq': 5,
    'project_name': 'ai-detection-fast'
}

# Configuration 2: High accuracy (full model, long training)
HIGH_ACCURACY_CONFIG = {
    'model_type': 'image',
    'img_size': 224,
    'embed_dim': 768,
    'depth': 12,
    'num_heads': 12,
    'batch_size': 32,
    'num_workers': 8,
    'epochs': 200,
    'learning_rate': 5e-5,  # Lower for stability
    'weight_decay': 0.05,
    'optimizer': 'adamw',
    'scheduler': 'cosine',
    'use_amp': True,
    'detection_weight': 1.0,
    'generator_weight': 0.7,  # Higher weight on generator
    'confidence_weight': 0.4,
    'checkpoint_dir': './checkpoints/high_accuracy',
    'save_freq': 10,
    'project_name': 'ai-detection-high-acc'
}

# Configuration 3: Video detection
VIDEO_CONFIG = {
    'model_type': 'video',
    'img_size': 224,
    'num_frames': 16,
    'embed_dim': 768,
    'depth': 12,
    'num_heads': 12,
    'batch_size': 8,  # Smaller due to video memory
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
    'checkpoint_dir': './checkpoints/video',
    'save_freq': 10,
    'project_name': 'ai-detection-video'
}

# Configuration 4: Large model (for best performance)
LARGE_MODEL_CONFIG = {
    'model_type': 'image',
    'img_size': 384,  # Larger input size
    'embed_dim': 1024,  # Larger embedding
    'depth': 24,  # More layers
    'num_heads': 16,  # More heads
    'batch_size': 16,  # Smaller batch due to size
    'num_workers': 8,
    'epochs': 150,
    'learning_rate': 5e-5,
    'weight_decay': 0.1,
    'optimizer': 'adamw',
    'scheduler': 'cosine',
    'use_amp': True,
    'detection_weight': 1.0,
    'generator_weight': 0.8,
    'confidence_weight': 0.5,
    'checkpoint_dir': './checkpoints/large_model',
    'save_freq': 10,
    'project_name': 'ai-detection-large'
}

# Configuration 5: Fine-tuning (from pretrained weights)
FINETUNE_CONFIG = {
    'model_type': 'image',
    'img_size': 224,
    'embed_dim': 768,
    'depth': 12,
    'num_heads': 12,
    'batch_size': 32,
    'num_workers': 4,
    'epochs': 50,  # Fewer epochs for fine-tuning
    'learning_rate': 1e-5,  # Much lower LR
    'weight_decay': 0.01,  # Lower weight decay
    'optimizer': 'adamw',
    'scheduler': 'cosine',
    'use_amp': True,
    'detection_weight': 1.0,
    'generator_weight': 0.5,
    'confidence_weight': 0.3,
    'checkpoint_dir': './checkpoints/finetuned',
    'save_freq': 5,
    'project_name': 'ai-detection-finetune'
}

# Configuration 6: Robustness testing
ROBUSTNESS_CONFIG = {
    'model_type': 'image',
    'img_size': 224,
    'embed_dim': 768,
    'depth': 12,
    'num_heads': 12,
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
    'checkpoint_dir': './checkpoints/robust',
    'save_freq': 10,
    'project_name': 'ai-detection-robust',
    # Additional augmentation settings
    'use_heavy_augmentation': True,
    'jpeg_quality_range': [50, 95],
    'gaussian_noise_std': 0.15,
    'blur_radius_range': [1, 5],
}


def get_config(config_name: str) -> dict:
    """
    Get configuration by name
    
    Args:
        config_name: Name of the configuration
            Options: 'fast', 'high_accuracy', 'video', 'large', 'finetune', 'robust'
    
    Returns:
        Configuration dictionary
    """
    configs = {
        'fast': FAST_PROTOTYPE_CONFIG,
        'high_accuracy': HIGH_ACCURACY_CONFIG,
        'video': VIDEO_CONFIG,
        'large': LARGE_MODEL_CONFIG,
        'finetune': FINETUNE_CONFIG,
        'robust': ROBUSTNESS_CONFIG
    }
    
    if config_name not in configs:
        raise ValueError(f"Unknown config: {config_name}. Available: {list(configs.keys())}")
    
    return configs[config_name]


if __name__ == "__main__":
    import json
    
    print("Available Configurations:")
    print("=" * 60)
    
    for name in ['fast', 'high_accuracy', 'video', 'large', 'finetune', 'robust']:
        print(f"\n{name.upper()}:")
        config = get_config(name)
        print(json.dumps(config, indent=2))
