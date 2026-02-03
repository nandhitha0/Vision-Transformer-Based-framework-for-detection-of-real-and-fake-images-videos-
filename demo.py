"""
Demo script for quick testing of the AI-generated content detection framework
This script demonstrates basic usage without requiring a full dataset
"""

import torch
import numpy as np
from vit_detector import create_model, AIGeneratedDetectorViT, TemporalViT
from utils import ModelAnalyzer


def demo_image_model():
    """Demonstrate image detection model"""
    print("\n" + "=" * 60)
    print("IMAGE DETECTION MODEL DEMO")
    print("=" * 60)
    
    # Create model
    print("\n1. Creating image detection model...")
    model = create_model(
        model_type='image',
        img_size=224,
        num_classes=2,
        num_generators=5,
        embed_dim=768,
        depth=12,
        num_heads=12
    )
    
    # Model statistics
    print("\n2. Model Statistics:")
    params = ModelAnalyzer.count_parameters(model)
    print(f"   Total parameters: {params['total']:,}")
    print(f"   Trainable parameters: {params['trainable']:,}")
    
    memory = ModelAnalyzer.estimate_memory(model, batch_size=32)
    print(f"   Estimated memory (batch=32): {memory['total_gb']:.2f} GB")
    
    # Test forward pass
    print("\n3. Testing forward pass...")
    dummy_image = torch.randn(2, 3, 224, 224)  # Batch of 2 images
    
    model.eval()
    with torch.no_grad():
        output = model(dummy_image, return_attention=True)
    
    print(f"   Input shape: {dummy_image.shape}")
    print(f"   Detection logits shape: {output['detection_logits'].shape}")
    print(f"   Generator logits shape: {output['generator_logits'].shape}")
    print(f"   Confidence shape: {output['confidence'].shape}")
    print(f"   Number of attention layers: {len(output['attention_maps'])}")
    
    # Simulate predictions
    print("\n4. Simulated Predictions:")
    detection_probs = torch.softmax(output['detection_logits'], dim=1)
    generator_probs = torch.softmax(output['generator_logits'], dim=1)
    
    for i in range(2):
        print(f"\n   Image {i+1}:")
        print(f"      Real probability: {detection_probs[i, 0].item():.2%}")
        print(f"      Fake probability: {detection_probs[i, 1].item():.2%}")
        print(f"      Confidence: {output['confidence'][i].item():.2%}")
        
        gen_pred = torch.argmax(generator_probs[i])
        generators = ['GAN', 'Diffusion', 'DALL-E', 'Midjourney', 'Stable Diffusion']
        print(f"      Predicted generator: {generators[gen_pred]} ({generator_probs[i, gen_pred].item():.2%})")
    
    print("\n✓ Image model demo completed successfully!")
    
    return model


def demo_video_model():
    """Demonstrate video detection model"""
    print("\n" + "=" * 60)
    print("VIDEO DETECTION MODEL DEMO")
    print("=" * 60)
    
    # Create model
    print("\n1. Creating video detection model...")
    model = create_model(
        model_type='video',
        img_size=224,
        num_frames=8,
        num_classes=2,
        num_generators=5,
        embed_dim=768,
        depth=12,
        num_heads=12
    )
    
    # Model statistics
    print("\n2. Model Statistics:")
    params = ModelAnalyzer.count_parameters(model)
    print(f"   Total parameters: {params['total']:,}")
    print(f"   Trainable parameters: {params['trainable']:,}")
    
    memory = ModelAnalyzer.estimate_memory(model, batch_size=8)
    print(f"   Estimated memory (batch=8): {memory['total_gb']:.2f} GB")
    
    # Test forward pass
    print("\n3. Testing forward pass...")
    dummy_video = torch.randn(2, 8, 3, 224, 224)  # Batch of 2 videos with 8 frames
    
    model.eval()
    with torch.no_grad():
        output = model(dummy_video)
    
    print(f"   Input shape: {dummy_video.shape}")
    print(f"   Detection logits shape: {output['detection_logits'].shape}")
    print(f"   Generator logits shape: {output['generator_logits'].shape}")
    print(f"   Confidence shape: {output['confidence'].shape}")
    print(f"   Frame features shape: {output['frame_features'].shape}")
    
    # Simulate predictions
    print("\n4. Simulated Predictions:")
    detection_probs = torch.softmax(output['detection_logits'], dim=1)
    generator_probs = torch.softmax(output['generator_logits'], dim=1)
    
    for i in range(2):
        print(f"\n   Video {i+1}:")
        print(f"      Real probability: {detection_probs[i, 0].item():.2%}")
        print(f"      Fake probability: {detection_probs[i, 1].item():.2%}")
        print(f"      Confidence: {output['confidence'][i].item():.2%}")
        
        gen_pred = torch.argmax(generator_probs[i])
        generators = ['Sora', 'Runway', 'Pika', 'Gen-2', 'Stable Video']
        print(f"      Predicted generator: {generators[gen_pred]} ({generator_probs[i, gen_pred].item():.2%})")
    
    print("\n✓ Video model demo completed successfully!")
    
    return model


def demo_inference_speed():
    """Benchmark inference speed"""
    print("\n" + "=" * 60)
    print("INFERENCE SPEED BENCHMARK")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    if device == 'cpu':
        print("Note: GPU recommended for faster inference")
    
    # Image model
    print("\n1. Benchmarking image model...")
    image_model = create_model('image', embed_dim=768, depth=12)
    
    speed_stats = ModelAnalyzer.profile_inference_speed(
        image_model,
        input_shape=(1, 3, 224, 224),
        num_runs=50,
        warmup=5,
        device=device
    )
    
    print(f"   Mean inference time: {speed_stats['mean_ms']:.2f} ms")
    print(f"   Std: {speed_stats['std_ms']:.2f} ms")
    print(f"   Throughput: {speed_stats['fps']:.2f} FPS")
    
    # Video model
    print("\n2. Benchmarking video model...")
    video_model = create_model('video', num_frames=8)
    
    speed_stats = ModelAnalyzer.profile_inference_speed(
        video_model,
        input_shape=(1, 8, 3, 224, 224),
        num_runs=20,
        warmup=3,
        device=device
    )
    
    print(f"   Mean inference time: {speed_stats['mean_ms']:.2f} ms")
    print(f"   Std: {speed_stats['std_ms']:.2f} ms")
    print(f"   Throughput: {speed_stats['fps']:.2f} FPS")
    
    print("\n✓ Inference speed benchmark completed!")


def demo_architecture_comparison():
    """Compare different model configurations"""
    print("\n" + "=" * 60)
    print("ARCHITECTURE COMPARISON")
    print("=" * 60)
    
    configs = {
        'Tiny': {'embed_dim': 192, 'depth': 6, 'num_heads': 3},
        'Small': {'embed_dim': 384, 'depth': 6, 'num_heads': 6},
        'Base': {'embed_dim': 768, 'depth': 12, 'num_heads': 12},
        'Large': {'embed_dim': 1024, 'depth': 24, 'num_heads': 16}
    }
    
    print("\n{:<10} {:<15} {:<15} {:<15}".format(
        "Model", "Parameters", "Memory (GB)", "Speed (ms)"
    ))
    print("-" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for name, config in configs.items():
        model = create_model('image', **config)
        
        # Count parameters
        params = ModelAnalyzer.count_parameters(model)
        param_str = f"{params['total']/1e6:.1f}M"
        
        # Estimate memory
        memory = ModelAnalyzer.estimate_memory(model)
        mem_str = f"{memory['total_gb']:.2f}"
        
        # Measure speed (quick benchmark)
        speed = ModelAnalyzer.profile_inference_speed(
            model,
            num_runs=10,
            warmup=2,
            device=device
        )
        speed_str = f"{speed['mean_ms']:.2f}"
        
        print(f"{name:<10} {param_str:<15} {mem_str:<15} {speed_str:<15}")
    
    print("\n✓ Architecture comparison completed!")


def main():
    """Run all demos"""
    print("\n" + "=" * 70)
    print(" " * 15 + "AI-GENERATED CONTENT DETECTION DEMO")
    print("=" * 70)
    
    print("\nThis demo showcases the Vision Transformer-based framework")
    print("for detecting and classifying AI-generated images and videos.\n")
    
    try:
        # Demo 1: Image model
        image_model = demo_image_model()
        
        # Demo 2: Video model
        video_model = demo_video_model()
        
        # Demo 3: Inference speed
        demo_inference_speed()
        
        # Demo 4: Architecture comparison
        demo_architecture_comparison()
        
        print("\n" + "=" * 70)
        print(" " * 20 + "ALL DEMOS COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        
        print("\nNext steps:")
        print("1. Prepare your dataset following the structure in README.md")
        print("2. Train a model: python main.py train --data-dir ./data")
        print("3. Evaluate: python main.py evaluate --checkpoint ./checkpoints/best.pth")
        print("4. Run inference: python main.py inference --checkpoint ./checkpoints/best.pth --input-path image.jpg")
        
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
