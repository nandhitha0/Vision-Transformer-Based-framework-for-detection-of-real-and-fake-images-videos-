"""
Main script for training and evaluating AI-generated content detection models
"""

import argparse
import torch
import json
from pathlib import Path

from vit_detector import create_model
from dataset import get_dataloaders
from train import Trainer
from evaluate import ModelEvaluator, AttentionVisualizer, InferenceEngine


def train_model(args):
    """Train the model"""
    print("=" * 60)
    print("Training AI-Generated Content Detector")
    print("=" * 60)
    
    # Configuration
    config = {
        'model_type': args.model_type,
        'img_size': args.img_size,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'optimizer': args.optimizer,
        'scheduler': args.scheduler,
        'use_amp': args.use_amp,
        'detection_weight': 1.0,
        'generator_weight': 0.5,
        'confidence_weight': 0.3,
        'checkpoint_dir': args.checkpoint_dir,
        'save_freq': args.save_freq,
        'project_name': args.project_name
    }
    
    # Print configuration
    print("\nConfiguration:")
    print(json.dumps(config, indent=2))
    
    # Create model
    print(f"\nCreating {args.model_type} model...")
    
    if args.model_type == 'image':
        model = create_model(
            model_type='image',
            img_size=args.img_size,
            num_classes=2,
            num_generators=5,
            embed_dim=args.embed_dim,
            depth=args.depth,
            num_heads=args.num_heads
        )
    else:
        model = create_model(
            model_type='video',
            img_size=args.img_size,
            num_frames=args.num_frames,
            num_classes=2,
            num_generators=5,
            embed_dim=args.embed_dim,
            depth=args.depth,
            num_heads=args.num_heads
        )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create dataloaders
    print(f"\nLoading data from {args.data_dir}...")
    dataloaders = {}
    
    if args.model_type == 'image':
        # Image dataloaders
        from dataset import AIGeneratedImageDataset
        from torch.utils.data import DataLoader
        
        for mode in ['train', 'val', 'test']:
            mode_dir = Path(args.data_dir) / mode
            if mode_dir.exists():
                dataset = AIGeneratedImageDataset(
                    root_dir=str(mode_dir),
                    mode=mode,
                    img_size=args.img_size
                )
                dataloaders[mode] = DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=(mode == 'train'),
                    num_workers=args.num_workers,
                    pin_memory=True
                )
                print(f"{mode} dataset: {len(dataset)} samples")
    else:
        # Video dataloaders
        from dataset import AIGeneratedVideoDataset
        from torch.utils.data import DataLoader
        
        for mode in ['train', 'val', 'test']:
            mode_dir = Path(args.data_dir) / mode
            if mode_dir.exists():
                dataset = AIGeneratedVideoDataset(
                    root_dir=str(mode_dir),
                    num_frames=args.num_frames,
                    mode=mode,
                    img_size=args.img_size
                )
                dataloaders[mode] = DataLoader(
                    dataset,
                    batch_size=args.batch_size // 2,
                    shuffle=(mode == 'train'),
                    num_workers=args.num_workers,
                    pin_memory=True
                )
                print(f"{mode} dataset: {len(dataset)} samples")
    
    if not dataloaders:
        raise ValueError(f"No data found in {args.data_dir}")
    
    # Create trainer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    trainer = Trainer(
        model=model,
        dataloaders=dataloaders,
        config=config,
        device=device,
        use_wandb=args.use_wandb
    )
    
    # Load checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        epoch, metrics = trainer.load_checkpoint(args.resume)
        print(f"Loaded checkpoint from epoch {epoch}")
    
    # Train
    trainer.train(num_epochs=args.epochs)
    
    print("\n✓ Training completed!")


def evaluate_model(args):
    """Evaluate trained model"""
    print("=" * 60)
    print("Evaluating AI-Generated Content Detector")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint['config']
    
    model = create_model(
        model_type=config.get('model_type', 'image'),
        num_classes=2,
        num_generators=5
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    print("✓ Model loaded successfully")
    
    # Create evaluator
    evaluator = ModelEvaluator(model, device)
    
    # Load test data
    print(f"\nLoading test data from {args.data_dir}...")
    
    if config.get('model_type') == 'image':
        from dataset import AIGeneratedImageDataset
        from torch.utils.data import DataLoader
        
        test_dataset = AIGeneratedImageDataset(
            root_dir=args.data_dir,
            mode='test',
            img_size=config.get('img_size', 224)
        )
    else:
        from dataset import AIGeneratedVideoDataset
        from torch.utils.data import DataLoader
        
        test_dataset = AIGeneratedVideoDataset(
            root_dir=args.data_dir,
            num_frames=config.get('num_frames', 16),
            mode='test',
            img_size=config.get('img_size', 224)
        )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )
    
    print(f"Test dataset: {len(test_dataset)} samples")
    
    # Evaluate
    print("\nEvaluating...")
    from tqdm import tqdm
    
    for batch in tqdm(test_loader):
        targets = {
            'is_fake': batch['is_fake'],
            'generator': batch['generator']
        }
        
        if 'image' in batch:
            inputs = batch['image']
        else:
            inputs = batch['video']
        
        evaluator.evaluate_batch(inputs, targets)
    
    # Compute and display metrics
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    
    report = evaluator.generate_report()
    print(report)
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    evaluator.generate_report(output_dir / 'evaluation_report.txt')
    evaluator.plot_confusion_matrix(output_dir / 'confusion_matrix.png')
    evaluator.plot_roc_curve(output_dir / 'roc_curve.png')
    
    print(f"\n✓ Results saved to {output_dir}")


def inference(args):
    """Run inference on new data"""
    print("=" * 60)
    print("Running Inference")
    print("=" * 60)
    
    # Create inference engine
    print(f"\nLoading model from {args.checkpoint}...")
    inference_engine = InferenceEngine(args.checkpoint)
    
    # Run inference
    if args.input_type == 'image':
        print(f"\nAnalyzing image: {args.input_path}")
        result = inference_engine.predict_image(args.input_path)
    else:
        print(f"\nAnalyzing video: {args.input_path}")
        result = inference_engine.predict_video(args.input_path)
    
    # Display results
    print("\n" + "=" * 60)
    print("Detection Results")
    print("=" * 60)
    
    print(f"\nAI-Generated: {'Yes' if result['is_ai_generated'] else 'No'}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"\nProbabilities:")
    print(f"  Real: {result['real_probability']:.2%}")
    print(f"  AI-generated: {result['ai_probability']:.2%}")
    
    if result['is_ai_generated']:
        print(f"\nPredicted Generator: {result['predicted_generator']}")
        print(f"Generator Confidence: {result['generator_probability']:.2%}")
        
        print("\nAll Generator Probabilities:")
        for gen, prob in result['all_generator_probs'].items():
            print(f"  {gen}: {prob:.2%}")
    
    # Save results
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / 'inference_result.json'
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"\n✓ Results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='AI-Generated Content Detection Framework'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Training parser
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--data-dir', type=str, required=True,
                             help='Path to dataset directory')
    train_parser.add_argument('--model-type', type=str, default='image',
                             choices=['image', 'video'],
                             help='Model type')
    train_parser.add_argument('--img-size', type=int, default=224,
                             help='Image size')
    train_parser.add_argument('--num-frames', type=int, default=16,
                             help='Number of frames for video')
    train_parser.add_argument('--embed-dim', type=int, default=768,
                             help='Embedding dimension')
    train_parser.add_argument('--depth', type=int, default=12,
                             help='Number of transformer blocks')
    train_parser.add_argument('--num-heads', type=int, default=12,
                             help='Number of attention heads')
    train_parser.add_argument('--batch-size', type=int, default=32,
                             help='Batch size')
    train_parser.add_argument('--num-workers', type=int, default=4,
                             help='Number of data loading workers')
    train_parser.add_argument('--epochs', type=int, default=100,
                             help='Number of epochs')
    train_parser.add_argument('--lr', type=float, default=1e-4,
                             help='Learning rate')
    train_parser.add_argument('--weight-decay', type=float, default=0.05,
                             help='Weight decay')
    train_parser.add_argument('--optimizer', type=str, default='adamw',
                             choices=['adamw', 'sgd'],
                             help='Optimizer')
    train_parser.add_argument('--scheduler', type=str, default='cosine',
                             choices=['cosine', 'step', 'plateau'],
                             help='Learning rate scheduler')
    train_parser.add_argument('--use-amp', action='store_true',
                             help='Use automatic mixed precision')
    train_parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints',
                             help='Checkpoint directory')
    train_parser.add_argument('--save-freq', type=int, default=10,
                             help='Save checkpoint every N epochs')
    train_parser.add_argument('--resume', type=str, default=None,
                             help='Resume from checkpoint')
    train_parser.add_argument('--use-wandb', action='store_true',
                             help='Use Weights & Biases logging')
    train_parser.add_argument('--project-name', type=str, default='ai-detection-vit',
                             help='W&B project name')
    
    # Evaluation parser
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate the model')
    eval_parser.add_argument('--checkpoint', type=str, required=True,
                            help='Path to model checkpoint')
    eval_parser.add_argument('--data-dir', type=str, required=True,
                            help='Path to test dataset directory')
    eval_parser.add_argument('--output-dir', type=str, default='./results',
                            help='Output directory for results')
    
    # Inference parser
    infer_parser = subparsers.add_parser('inference', help='Run inference')
    infer_parser.add_argument('--checkpoint', type=str, required=True,
                             help='Path to model checkpoint')
    infer_parser.add_argument('--input-path', type=str, required=True,
                             help='Path to input file')
    infer_parser.add_argument('--input-type', type=str, default='image',
                             choices=['image', 'video'],
                             help='Input type')
    infer_parser.add_argument('--output-dir', type=str, default=None,
                             help='Output directory for results')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_model(args)
    elif args.command == 'evaluate':
        evaluate_model(args)
    elif args.command == 'inference':
        inference(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
