"""
Compact3DNet - Experiment 1: Dual Timepoint Model
Input: 2 channels (T0 + T12), shape (2, 96, 96, 96)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Compact3DNet(nn.Module):
    """
    Compact 3D CNN for dual timepoint MRI classification.
    Takes concatenated T0 and T12 volumes as 2-channel input.
    """
    def __init__(self):
        super(Compact3DNet, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv3d(2, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm3d(8)
        self.pool = nn.MaxPool3d(2)

        self.conv2 = nn.Conv3d(8, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm3d(16)

        self.conv3 = nn.Conv3d(16, 32, 3, padding=1)
        self.bn3 = nn.BatchNorm3d(32)

        self.conv4 = nn.Conv3d(32, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm3d(64)

        # Global pooling and classifier
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Tensor of shape (B, 2, 96, 96, 96)
        Returns:
            logits: Tensor of shape (B, 1)
        """
        x = self.pool(F.leaky_relu(self.bn1(self.conv1(x))))
        x = self.pool(F.leaky_relu(self.bn2(self.conv2(x))))
        x = self.pool(F.leaky_relu(self.bn3(self.conv3(x))))
        x = self.pool(F.leaky_relu(self.bn4(self.conv4(x))))

        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)

    def get_target_layer(self):
        """Returns the target layer for Grad-CAM++ (last conv layer)."""
        return self.conv4
