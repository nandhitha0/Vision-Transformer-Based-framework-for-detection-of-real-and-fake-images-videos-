"""
Vision Transformer-Based Framework for Robust Detection and Classification 
of AI-Generated Images and Videos

This module implements the core ViT architecture with specialized modifications
for detecting AI-generated content.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import math


class PatchEmbedding(nn.Module):
    """Convert image into patches and embed them"""
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c')
        )
        
    def forward(self, x):
        return self.proj(x)


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention computation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        
        # Combine heads
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x, attn


class FeedForward(nn.Module):
    """Feed-forward network with GELU activation"""
    def __init__(self, embed_dim=768, hidden_dim=3072, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer encoder block"""
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = FeedForward(embed_dim, int(embed_dim * mlp_ratio), dropout)
        
    def forward(self, x):
        # Self-attention with residual
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        
        # Feed-forward with residual
        x = x + self.mlp(self.norm2(x))
        
        return x, attn_weights


class AIGeneratedDetectorViT(nn.Module):
    """
    Vision Transformer for detecting and classifying AI-generated images/videos
    
    This model includes:
    - Patch embedding
    - Positional encoding
    - Transformer encoder blocks
    - Multi-task heads for detection and classification
    """
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=2,  # Real vs AI-generated
        num_generators=5,  # Number of different AI generators to classify
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
        emb_dropout=0.1
    ):
        super().__init__()
        
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        # Learnable class token and positional embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(emb_dropout)
        
        # Transformer encoder blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Multi-task heads
        # Head 1: Binary classification (Real vs AI-generated)
        self.detection_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # Head 2: Generator classification (which AI model generated it)
        self.generator_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_generators)
        )
        
        # Head 3: Confidence estimation
        self.confidence_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 4, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
        
    def _init_weights(self):
        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
    
    def forward_features(self, x):
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)
        
        # Add class token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add positional embedding
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Transformer blocks
        attention_maps = []
        for block in self.blocks:
            x, attn = block(x)
            attention_maps.append(attn)
        
        x = self.norm(x)
        
        return x[:, 0], attention_maps  # Return class token
    
    def forward(self, x, return_attention=False):
        features, attention_maps = self.forward_features(x)
        
        # Multi-task predictions
        detection_logits = self.detection_head(features)
        generator_logits = self.generator_head(features)
        confidence = self.confidence_head(features)
        
        output = {
            'detection_logits': detection_logits,
            'generator_logits': generator_logits,
            'confidence': confidence,
            'features': features
        }
        
        if return_attention:
            output['attention_maps'] = attention_maps
        
        return output


class TemporalViT(nn.Module):
    """
    Extension of ViT for video analysis with temporal modeling
    Processes video frames and aggregates temporal information
    """
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_frames=16,
        num_classes=2,
        num_generators=5,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1
    ):
        super().__init__()
        
        self.num_frames = num_frames
        
        # Spatial ViT for individual frames
        self.spatial_vit = AIGeneratedDetectorViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            num_generators=num_generators,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )
        
        # Temporal transformer for aggregating frame features
        self.temporal_pos_embed = nn.Parameter(torch.randn(1, num_frames, embed_dim))
        self.temporal_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(3)  # Fewer blocks for temporal processing
        ])
        
        self.temporal_norm = nn.LayerNorm(embed_dim)
        
        # Final classification heads
        self.final_detection_head = nn.Linear(embed_dim, num_classes)
        self.final_generator_head = nn.Linear(embed_dim, num_generators)
        self.final_confidence_head = nn.Sequential(
            nn.Linear(embed_dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, T, C, H, W) where T is number of frames
        """
        B, T, C, H, W = x.shape
        
        # Process each frame independently
        x_flat = rearrange(x, 'b t c h w -> (b t) c h w')
        frame_features = self.spatial_vit.forward_features(x_flat)[0]  # (B*T, embed_dim)
        
        # Reshape back to (B, T, embed_dim)
        frame_features = rearrange(frame_features, '(b t) d -> b t d', b=B, t=T)
        
        # Add temporal positional embeddings
        frame_features = frame_features + self.temporal_pos_embed[:, :T, :]
        
        # Temporal transformer
        for block in self.temporal_blocks:
            frame_features, _ = block(frame_features)
        
        frame_features = self.temporal_norm(frame_features)
        
        # Aggregate temporal information (mean pooling)
        video_features = frame_features.mean(dim=1)
        
        # Final predictions
        detection_logits = self.final_detection_head(video_features)
        generator_logits = self.final_generator_head(video_features)
        confidence = self.final_confidence_head(video_features)
        
        return {
            'detection_logits': detection_logits,
            'generator_logits': generator_logits,
            'confidence': confidence,
            'video_features': video_features,
            'frame_features': frame_features
        }


def create_model(model_type='image', **kwargs):
    """
    Factory function to create models
    
    Args:
        model_type: 'image' or 'video'
        **kwargs: Model configuration parameters
    """
    if model_type == 'image':
        return AIGeneratedDetectorViT(**kwargs)
    elif model_type == 'video':
        return TemporalViT(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test the models
    print("Testing Image Detection Model:")
    img_model = create_model('image', num_classes=2, num_generators=5)
    test_img = torch.randn(2, 3, 224, 224)
    img_output = img_model(test_img)
    
    print(f"Detection logits shape: {img_output['detection_logits'].shape}")
    print(f"Generator logits shape: {img_output['generator_logits'].shape}")
    print(f"Confidence shape: {img_output['confidence'].shape}")
    
    print("\nTesting Video Detection Model:")
    video_model = create_model('video', num_frames=8, num_classes=2, num_generators=5)
    test_video = torch.randn(2, 8, 3, 224, 224)
    video_output = video_model(test_video)
    
    print(f"Detection logits shape: {video_output['detection_logits'].shape}")
    print(f"Generator logits shape: {video_output['generator_logits'].shape}")
    print(f"Confidence shape: {video_output['confidence'].shape}")
    
    # Count parameters
    img_params = sum(p.numel() for p in img_model.parameters())
    video_params = sum(p.numel() for p in video_model.parameters())
    print(f"\nImage model parameters: {img_params:,}")
    print(f"Video model parameters: {video_params:,}")
