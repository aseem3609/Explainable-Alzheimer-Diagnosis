"""
Coronal_CNN_Only_AD - Experiment 3: ResNet18 with 3 Timepoints
Input: 3 timepoints (T0, T1, T2), each as coronal slices (T, N, 1, 224, 224)
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def resnet18_1ch_pretrained():
    """Create ResNet18 with single-channel input (grayscale MRI)."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

    # Convert first conv to 1-channel
    old_conv = model.conv1
    model.conv1 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )

    # Average RGB weights -> single channel
    model.conv1.weight.data = old_conv.weight.data.mean(dim=1, keepdim=True)

    # Remove classifier (we'll add our own)
    model.fc = nn.Identity()

    return model


class SliceAttention(nn.Module):
    """Attention mechanism to weight slice importance."""
    def __init__(self, feat_dim):
        super().__init__()
        self.W = nn.Linear(feat_dim, feat_dim)
        self.w = nn.Linear(feat_dim, 1)

    def forward(self, x):
        """
        Args:
            x: (B, N, D) - batch of slice features
        Returns:
            out: (B, D) - weighted average
            alpha: (B, N, 1) - attention weights
        """
        e = torch.tanh(self.W(x))
        alpha = torch.softmax(self.w(e), dim=1)
        out = (alpha * x).sum(dim=1)
        return out, alpha


class Coronal_CNN_Only_AD(nn.Module):
    """
    2D ResNet18-based model for longitudinal MRI classification.
    Processes coronal slices from 3 timepoints with slice attention.
    """
    def __init__(self, dropout_p=0.3, num_timepoints=3):
        super().__init__()

        # CNN backbone
        self.cnn = resnet18_1ch_pretrained()

        # Slice Attention
        self.attn_coronal = SliceAttention(512)

        # Classifier
        self.dropout = nn.Dropout(p=dropout_p)
        self.classifier = nn.Linear(512, 2)

    def encode_coronal(self, x):
        """
        Encode coronal slices.
        Args:
            x: (B, T, N, C, H, W) - T timepoints, N slices each
        Returns:
            out: (B, 512) - pooled features
        """
        B, T, N, C, H, W = x.shape

        # Process all slices through CNN
        x = x.view(B * T * N, C, H, W)
        feats = self.cnn(x)  # (B*T*N, 512)

        # Slice Attention
        feats = feats.view(B * T, N, -1)  # (B*T, N, 512)
        out, _ = self.attn_coronal(feats)  # (B*T, 512)

        # Restore time dimension and pool
        out = out.view(B, T, -1)  # (B, T, 512)
        out = out.mean(dim=1)     # (B, 512) - temporal mean pooling

        return out

    def encode_coronal_with_attention(self, x):
        """
        Encode with attention weights returned for visualization.
        """
        B, T, N, C, H, W = x.shape

        x = x.view(B * T * N, C, H, W)
        feats = self.cnn(x)
        feats = feats.view(B * T, N, -1)

        out, alpha = self.attn_coronal(feats)

        out = out.view(B, T, -1)
        alpha = alpha.view(B, T, N)

        pooled = out.mean(dim=1)

        return pooled, alpha

    def forward(self, batch):
        """
        Forward pass.
        Args:
            batch: dict with 'coronal' key containing (B, T, N, 1, 224, 224)
        Returns:
            logits: (B, 2)
        """
        f_co = self.encode_coronal(batch["coronal"])
        f_co = self.dropout(f_co)
        return self.classifier(f_co)

    def get_target_layer(self):
        """Returns the target layer for Grad-CAM++ (last layer of ResNet)."""
        return self.cnn.layer4  # Last block of ResNet18
