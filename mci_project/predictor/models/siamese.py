"""
Siamese3DCNN - Experiment 2: Siamese Network
Input: Two separate volumes T0 and T12, each (1, 128, 128, 128)
"""
import torch
import torch.nn as nn


class Siamese3DCNN(nn.Module):
    """
    3D Siamese Temporal Network for longitudinal MRI classification.
    Uses shared encoder for T0 and T12, combines with temporal difference.
    """
    def __init__(self, dropout_rate=0.3):
        super(Siamese3DCNN, self).__init__()

        # Shared Encoder - extracts spatial features from a single timepoint
        # Input: (1, 128, 128, 128)
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),  # Output: 64x64x64

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),  # Output: 32x32x32

            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),  # Output: 16x16x16

            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(4)   # Output: 4x4x4
        )

        # Flatten: 128 * 4 * 4 * 4 = 8192
        self.fc_embed = nn.Sequential(
            nn.Linear(8192, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # Classifier: takes [embed_t0, embed_t12, abs(embed_t0 - embed_t12)]
        # Total input: 512 * 3 = 1536
        self.classifier = nn.Sequential(
            nn.Linear(1536, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 1)  # Raw logits for BCEWithLogitsLoss
        )

    def forward(self, t0, t12):
        """
        Forward pass.
        Args:
            t0: Tensor of shape (B, 1, 128, 128, 128) - baseline
            t12: Tensor of shape (B, 1, 128, 128, 128) - follow-up
        Returns:
            logits: Tensor of shape (B,)
        """
        # Encode baseline
        x0 = self.encoder(t0)
        x0 = x0.view(x0.size(0), -1)
        embed_t0 = self.fc_embed(x0)

        # Encode follow-up (shared weights)
        x12 = self.encoder(t12)
        x12 = x12.view(x12.size(0), -1)
        embed_t12 = self.fc_embed(x12)

        # Temporal combination: baseline, follow-up, and trajectory (difference)
        diff = torch.abs(embed_t0 - embed_t12)
        combined = torch.cat((embed_t0, embed_t12, diff), dim=1)

        logits = self.classifier(combined)
        return logits.squeeze(1)

    def get_target_layer(self):
        """Returns the target layer for Grad-CAM++ (last conv in encoder)."""
        # return second to last conv layer for better visualization, which is self.encoder[6]
        return self.encoder[6]
