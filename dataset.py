"""
Dataset and DataLoader implementations for AI-generated content detection
Supports both images and videos with various augmentation strategies
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.transforms import functional as TF
import numpy as np
from PIL import Image
import cv2
import os
import json
from pathlib import Path
import random
from typing import Optional, Tuple, List, Dict


class AIGeneratedImageDataset(Dataset):
    """
    Dataset for AI-generated image detection
    
    Expected directory structure:
    root/
        real/
            img1.jpg
            img2.jpg
        fake/
            gan/
                img1.jpg
            diffusion/
                img1.jpg
            dalle/
                img1.jpg
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        mode: str = 'train',
        img_size: int = 224
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.mode = mode
        self.img_size = img_size
        
        # Generator type mapping
        self.generator_mapping = {
            'gan': 0,
            'diffusion': 1,
            'dalle': 2,
            'midjourney': 3,
            'stable_diffusion': 4
        }
        
        self.samples = []
        self._load_samples()
        
        if transform is None:
            self.transform = self._get_default_transform()
    
    def _load_samples(self):
        """Load all image paths with labels"""
        # Load real images
        real_dir = self.root_dir / 'real'
        if real_dir.exists():
            for img_path in real_dir.rglob('*.jpg') + real_dir.rglob('*.png'):
                self.samples.append({
                    'path': str(img_path),
                    'is_fake': 0,
                    'generator': -1  # Not applicable for real images
                })
        
        # Load fake images
        fake_dir = self.root_dir / 'fake'
        if fake_dir.exists():
            for gen_dir in fake_dir.iterdir():
                if gen_dir.is_dir():
                    gen_name = gen_dir.name.lower()
                    gen_id = self.generator_mapping.get(gen_name, 0)
                    
                    for img_path in gen_dir.rglob('*.jpg') + gen_dir.rglob('*.png'):
                        self.samples.append({
                            'path': str(img_path),
                            'is_fake': 1,
                            'generator': gen_id
                        })
        
        print(f"Loaded {len(self.samples)} samples for {self.mode} mode")
    
    def _get_default_transform(self):
        """Get default image transforms based on mode"""
        if self.mode == 'train':
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomGrayscale(p=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['path']).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'is_fake': torch.tensor(sample['is_fake'], dtype=torch.long),
            'generator': torch.tensor(sample['generator'], dtype=torch.long),
            'path': sample['path']
        }


class AIGeneratedVideoDataset(Dataset):
    """
    Dataset for AI-generated video detection
    
    Expected directory structure:
    root/
        real/
            video1.mp4
            video2.mp4
        fake/
            sora/
                video1.mp4
            runway/
                video1.mp4
    """
    
    def __init__(
        self,
        root_dir: str,
        num_frames: int = 16,
        frame_stride: int = 1,
        transform: Optional[transforms.Compose] = None,
        mode: str = 'train',
        img_size: int = 224
    ):
        self.root_dir = Path(root_dir)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.transform = transform
        self.mode = mode
        self.img_size = img_size
        
        self.generator_mapping = {
            'sora': 0,
            'runway': 1,
            'pika': 2,
            'gen2': 3,
            'stable_video': 4
        }
        
        self.samples = []
        self._load_samples()
        
        if transform is None:
            self.transform = self._get_default_transform()
    
    def _load_samples(self):
        """Load all video paths with labels"""
        # Load real videos
        real_dir = self.root_dir / 'real'
        if real_dir.exists():
            for video_path in real_dir.rglob('*.mp4') + real_dir.rglob('*.avi'):
                self.samples.append({
                    'path': str(video_path),
                    'is_fake': 0,
                    'generator': -1
                })
        
        # Load fake videos
        fake_dir = self.root_dir / 'fake'
        if fake_dir.exists():
            for gen_dir in fake_dir.iterdir():
                if gen_dir.is_dir():
                    gen_name = gen_dir.name.lower()
                    gen_id = self.generator_mapping.get(gen_name, 0)
                    
                    for video_path in gen_dir.rglob('*.mp4') + gen_dir.rglob('*.avi'):
                        self.samples.append({
                            'path': str(video_path),
                            'is_fake': 1,
                            'generator': gen_id
                        })
        
        print(f"Loaded {len(self.samples)} video samples for {self.mode} mode")
    
    def _get_default_transform(self):
        """Get default frame transforms"""
        if self.mode == 'train':
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def _load_video_frames(self, video_path: str) -> np.ndarray:
        """Load frames from video file"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate frame indices to sample
        if frame_count <= self.num_frames * self.frame_stride:
            # If video is short, sample all available frames
            indices = list(range(0, frame_count, max(1, frame_count // self.num_frames)))
        else:
            # Sample frames with stride
            start_idx = random.randint(0, max(0, frame_count - self.num_frames * self.frame_stride))
            indices = list(range(start_idx, start_idx + self.num_frames * self.frame_stride, self.frame_stride))
        
        indices = indices[:self.num_frames]
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        
        # Pad if necessary
        while len(frames) < self.num_frames:
            frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))
        
        return np.array(frames[:self.num_frames])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load video frames
        frames = self._load_video_frames(sample['path'])
        
        # Apply transforms to each frame
        transformed_frames = []
        for frame in frames:
            if self.transform:
                frame = self.transform(frame)
            transformed_frames.append(frame)
        
        # Stack frames (T, C, H, W)
        video_tensor = torch.stack(transformed_frames)
        
        return {
            'video': video_tensor,
            'is_fake': torch.tensor(sample['is_fake'], dtype=torch.long),
            'generator': torch.tensor(sample['generator'], dtype=torch.long),
            'path': sample['path']
        }


class RobustnessAugmentation:
    """
    Advanced augmentation techniques for robustness testing
    Simulates various real-world scenarios and attacks
    """
    
    @staticmethod
    def jpeg_compression(image: Image.Image, quality: int = 75) -> Image.Image:
        """Simulate JPEG compression artifacts"""
        import io
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        return Image.open(buffer)
    
    @staticmethod
    def gaussian_noise(image: torch.Tensor, std: float = 0.1) -> torch.Tensor:
        """Add Gaussian noise to image"""
        noise = torch.randn_like(image) * std
        return torch.clamp(image + noise, 0, 1)
    
    @staticmethod
    def blur(image: Image.Image, radius: int = 2) -> Image.Image:
        """Apply Gaussian blur"""
        from PIL import ImageFilter
        return image.filter(ImageFilter.GaussianBlur(radius=radius))
    
    @staticmethod
    def resize_artifacts(image: Image.Image, scale_factor: float = 0.5) -> Image.Image:
        """Simulate resize artifacts"""
        w, h = image.size
        small = image.resize((int(w * scale_factor), int(h * scale_factor)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def get_dataloaders(
    image_root: str,
    video_root: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224,
    num_frames: int = 16
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        image_root: Root directory for image dataset
        video_root: Root directory for video dataset (optional)
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        img_size: Image size
        num_frames: Number of frames for video
    
    Returns:
        Dictionary containing dataloaders
    """
    dataloaders = {}
    
    # Image dataloaders
    for mode in ['train', 'val', 'test']:
        mode_dir = os.path.join(image_root, mode)
        if os.path.exists(mode_dir):
            dataset = AIGeneratedImageDataset(
                root_dir=mode_dir,
                mode=mode,
                img_size=img_size
            )
            
            dataloaders[f'image_{mode}'] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(mode == 'train'),
                num_workers=num_workers,
                pin_memory=True,
                drop_last=(mode == 'train')
            )
    
    # Video dataloaders
    if video_root:
        for mode in ['train', 'val', 'test']:
            mode_dir = os.path.join(video_root, mode)
            if os.path.exists(mode_dir):
                dataset = AIGeneratedVideoDataset(
                    root_dir=mode_dir,
                    num_frames=num_frames,
                    mode=mode,
                    img_size=img_size
                )
                
                dataloaders[f'video_{mode}'] = DataLoader(
                    dataset,
                    batch_size=batch_size // 2,  # Smaller batch for videos
                    shuffle=(mode == 'train'),
                    num_workers=num_workers,
                    pin_memory=True,
                    drop_last=(mode == 'train')
                )
    
    return dataloaders


if __name__ == "__main__":
    # Example usage
    print("Testing Image Dataset:")
    # Note: You'll need to create the actual directory structure with data
    # This is just for demonstration
    
    try:
        img_dataset = AIGeneratedImageDataset(
            root_dir='./data/images/train',
            mode='train'
        )
        print(f"Number of image samples: {len(img_dataset)}")
        
        if len(img_dataset) > 0:
            sample = img_dataset[0]
            print(f"Image shape: {sample['image'].shape}")
            print(f"Is fake: {sample['is_fake']}")
            print(f"Generator: {sample['generator']}")
    except:
        print("Image dataset directory not found (expected for demo)")
    
    print("\nTesting Video Dataset:")
    try:
        video_dataset = AIGeneratedVideoDataset(
            root_dir='./data/videos/train',
            num_frames=8,
            mode='train'
        )
        print(f"Number of video samples: {len(video_dataset)}")
        
        if len(video_dataset) > 0:
            sample = video_dataset[0]
            print(f"Video shape: {sample['video'].shape}")
            print(f"Is fake: {sample['is_fake']}")
            print(f"Generator: {sample['generator']}")
    except:
        print("Video dataset directory not found (expected for demo)")
