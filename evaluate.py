"""
Evaluation and inference module for AI-generated content detection
Includes metrics computation, visualization, and explainability tools
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, roc_curve, auc, classification_report
)
from PIL import Image
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

from vit_detector import create_model


class ModelEvaluator:
    """
    Comprehensive evaluation toolkit for AI-generated content detection
    """
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        
        self.predictions = []
        self.targets = []
        self.confidences = []
        self.generator_preds = []
        self.generator_targets = []
    
    @torch.no_grad()
    def evaluate_batch(self, inputs, targets):
        """Evaluate a single batch"""
        if isinstance(inputs, dict):
            # Handle video inputs
            inputs = inputs['video'].to(self.device)
        else:
            inputs = inputs.to(self.device)
        
        outputs = self.model(inputs)
        
        # Get predictions
        det_pred = torch.argmax(outputs['detection_logits'], dim=1)
        gen_pred = torch.argmax(outputs['generator_logits'], dim=1)
        confidence = outputs['confidence']
        
        # Store results
        self.predictions.extend(det_pred.cpu().numpy())
        self.targets.extend(targets['is_fake'].cpu().numpy())
        self.confidences.extend(confidence.cpu().numpy())
        self.generator_preds.extend(gen_pred.cpu().numpy())
        self.generator_targets.extend(targets['generator'].cpu().numpy())
        
        return outputs
    
    def compute_metrics(self) -> Dict:
        """Compute comprehensive evaluation metrics"""
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        confidences = np.array(self.confidences).flatten()
        
        # Basic metrics
        accuracy = accuracy_score(targets, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            targets, predictions, average='binary'
        )
        
        # Confusion matrix
        cm = confusion_matrix(targets, predictions)
        
        # ROC curve and AUC
        fpr, tpr, thresholds = roc_curve(targets, confidences)
        roc_auc = auc(fpr, tpr)
        
        # Generator classification metrics (only for fake samples)
        gen_preds = np.array(self.generator_preds)
        gen_targets = np.array(self.generator_targets)
        fake_mask = gen_targets >= 0
        
        if fake_mask.any():
            gen_accuracy = accuracy_score(
                gen_targets[fake_mask],
                gen_preds[fake_mask]
            )
        else:
            gen_accuracy = 0.0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': roc_auc,
            'confusion_matrix': cm,
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            'generator_accuracy': gen_accuracy
        }
        
        return metrics
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None):
        """Plot confusion matrix"""
        metrics = self.compute_metrics()
        cm = metrics['confusion_matrix']
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Real', 'Fake'],
            yticklabels=['Real', 'Fake']
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_roc_curve(self, save_path: Optional[str] = None):
        """Plot ROC curve"""
        metrics = self.compute_metrics()
        
        plt.figure(figsize=(8, 6))
        plt.plot(
            metrics['fpr'],
            metrics['tpr'],
            color='darkorange',
            lw=2,
            label=f'ROC curve (AUC = {metrics["auc"]:.3f})'
        )
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """Generate detailed evaluation report"""
        metrics = self.compute_metrics()
        
        report = f"""
AI-Generated Content Detection - Evaluation Report
================================================

Overall Performance:
-------------------
Accuracy:     {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
Precision:    {metrics['precision']:.4f}
Recall:       {metrics['recall']:.4f}
F1 Score:     {metrics['f1_score']:.4f}
AUC-ROC:      {metrics['auc']:.4f}

Generator Classification:
------------------------
Accuracy:     {metrics['generator_accuracy']:.4f} ({metrics['generator_accuracy']*100:.2f}%)

Confusion Matrix:
----------------
                Predicted
                Real    Fake
Actual  Real    {metrics['confusion_matrix'][0, 0]}      {metrics['confusion_matrix'][0, 1]}
        Fake    {metrics['confusion_matrix'][1, 0]}      {metrics['confusion_matrix'][1, 1]}

True Negatives:  {metrics['confusion_matrix'][0, 0]}
False Positives: {metrics['confusion_matrix'][0, 1]}
False Negatives: {metrics['confusion_matrix'][1, 0]}
True Positives:  {metrics['confusion_matrix'][1, 1]}
"""
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
        
        return report
    
    def reset(self):
        """Reset stored predictions and targets"""
        self.predictions = []
        self.targets = []
        self.confidences = []
        self.generator_preds = []
        self.generator_targets = []


class AttentionVisualizer:
    """
    Visualize attention maps from Vision Transformer
    """
    
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
    
    @torch.no_grad()
    def get_attention_maps(self, image: torch.Tensor, layer_idx: int = -1):
        """
        Extract attention maps from a specific layer
        
        Args:
            image: Input image tensor (1, C, H, W)
            layer_idx: Which transformer layer to visualize (-1 for last layer)
        """
        outputs = self.model(image.to(self.device), return_attention=True)
        attention_maps = outputs['attention_maps'][layer_idx]
        
        # Average across heads
        attention = attention_maps.mean(dim=1)  # (B, N, N)
        
        return attention
    
    def visualize_attention(
        self,
        image_path: str,
        save_path: Optional[str] = None,
        layer_idx: int = -1
    ):
        """
        Visualize attention map overlaid on image
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(image).unsqueeze(0)
        
        # Get attention
        attention = self.get_attention_maps(image_tensor, layer_idx)
        
        # Get attention for CLS token (how it attends to patches)
        cls_attention = attention[0, 0, 1:].reshape(14, 14).cpu().numpy()
        
        # Resize attention map to image size
        attention_resized = cv2.resize(cls_attention, original_size)
        
        # Normalize
        attention_resized = (attention_resized - attention_resized.min()) / \
                           (attention_resized.max() - attention_resized.min())
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention map
        axes[1].imshow(attention_resized, cmap='hot')
        axes[1].set_title('Attention Map')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(image)
        axes[2].imshow(attention_resized, cmap='hot', alpha=0.5)
        axes[2].set_title('Attention Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()


class InferenceEngine:
    """
    Fast inference engine for production deployment
    """
    
    def __init__(self, checkpoint_path: str, device='cuda'):
        self.device = device
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        config = checkpoint['config']
        
        # Create model
        self.model = create_model(
            model_type=config.get('model_type', 'image'),
            num_classes=2,
            num_generators=5
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        # Preprocessing
        from torchvision import transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Generator names
        self.generator_names = [
            'GAN', 'Diffusion', 'DALL-E', 'Midjourney', 'Stable Diffusion'
        ]
    
    @torch.no_grad()
    def predict_image(self, image_path: str) -> Dict:
        """
        Predict whether an image is AI-generated
        
        Returns:
            Dictionary with prediction results
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Inference
        outputs = self.model(image_tensor)
        
        # Parse results
        det_probs = F.softmax(outputs['detection_logits'], dim=1)[0]
        gen_probs = F.softmax(outputs['generator_logits'], dim=1)[0]
        confidence = outputs['confidence'][0].item()
        
        is_fake = det_probs[1].item() > 0.5
        fake_prob = det_probs[1].item()
        
        # Get top generator prediction
        gen_idx = torch.argmax(gen_probs).item()
        gen_prob = gen_probs[gen_idx].item()
        
        result = {
            'is_ai_generated': is_fake,
            'ai_probability': fake_prob,
            'real_probability': det_probs[0].item(),
            'confidence': confidence,
            'predicted_generator': self.generator_names[gen_idx],
            'generator_probability': gen_prob,
            'all_generator_probs': {
                name: prob.item() 
                for name, prob in zip(self.generator_names, gen_probs)
            }
        }
        
        return result
    
    @torch.no_grad()
    def predict_video(self, video_path: str, num_frames: int = 16) -> Dict:
        """
        Predict whether a video is AI-generated
        
        Returns:
            Dictionary with prediction results
        """
        # Load video frames
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames
        indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame)
                frame_tensor = self.transform(frame)
                frames.append(frame_tensor)
        
        cap.release()
        
        # Stack frames
        video_tensor = torch.stack(frames).unsqueeze(0).to(self.device)
        
        # Inference
        outputs = self.model(video_tensor)
        
        # Parse results (similar to image prediction)
        det_probs = F.softmax(outputs['detection_logits'], dim=1)[0]
        gen_probs = F.softmax(outputs['generator_logits'], dim=1)[0]
        confidence = outputs['confidence'][0].item()
        
        is_fake = det_probs[1].item() > 0.5
        fake_prob = det_probs[1].item()
        
        gen_idx = torch.argmax(gen_probs).item()
        gen_prob = gen_probs[gen_idx].item()
        
        # For videos, use different generator names
        video_generators = ['Sora', 'Runway', 'Pika', 'Gen-2', 'Stable Video']
        
        result = {
            'is_ai_generated': is_fake,
            'ai_probability': fake_prob,
            'real_probability': det_probs[0].item(),
            'confidence': confidence,
            'predicted_generator': video_generators[gen_idx],
            'generator_probability': gen_prob,
            'all_generator_probs': {
                name: prob.item() 
                for name, prob in zip(video_generators, gen_probs)
            }
        }
        
        return result
    
    def batch_predict(self, file_paths: List[str], is_video: bool = False) -> List[Dict]:
        """
        Predict on a batch of files
        """
        results = []
        
        for path in file_paths:
            if is_video:
                result = self.predict_video(path)
            else:
                result = self.predict_image(path)
            
            result['file_path'] = path
            results.append(result)
        
        return results


if __name__ == "__main__":
    print("Evaluation and Inference Module")
    print("=" * 50)
    
    print("\nAvailable tools:")
    print("1. ModelEvaluator - Comprehensive evaluation with metrics")
    print("2. AttentionVisualizer - Visualize attention maps")
    print("3. InferenceEngine - Fast inference for production")
    
    print("\nExample usage:")
    print("""
# Load trained model
inference = InferenceEngine('checkpoints/best_model.pth')

# Predict single image
result = inference.predict_image('test_image.jpg')
print(result)

# Predict video
result = inference.predict_video('test_video.mp4')
print(result)

# Visualize attention
visualizer = AttentionVisualizer(model)
visualizer.visualize_attention('test_image.jpg', save_path='attention.png')
""")
