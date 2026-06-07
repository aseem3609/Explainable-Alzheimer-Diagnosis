import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


def _valid_group_count(channels, requested_groups):
    groups = min(requested_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


class Compact3DNet(nn.Module):
    """ Early Fusion."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(2, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm3d(8)
        self.pool = nn.MaxPool3d(2)
        self.conv2 = nn.Conv3d(8, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm3d(16)
        self.conv3 = nn.Conv3d(16, 32, 3, padding=1)
        self.bn3 = nn.BatchNorm3d(32)
        self.conv4 = nn.Conv3d(32, 64, 3, padding=1)
        self.bn4 = nn.BatchNorm3d(64)
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(F.leaky_relu(self.bn1(self.conv1(x))))
        x = self.pool(F.leaky_relu(self.bn2(self.conv2(x))))
        x = self.pool(F.leaky_relu(self.bn3(self.conv3(x))))
        x = self.pool(F.leaky_relu(self.bn4(self.conv4(x))))
        x = self.global_pool(x).view(x.size(0), -1)
        return self.fc(self.dropout(x))


class Siamese3DCNN(nn.Module):
    """Longitudinal Siamese Model"""

    def __init__(self, dropout_rate=0.3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(4),
        )
        self.fc_embed = nn.Sequential(
            nn.Linear(8192, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1536, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 1),
        )

    def forward(self, t0, t12):
        x0 = self.encoder(t0)
        x0 = x0.view(x0.size(0), -1)
        embed_t0 = self.fc_embed(x0)

        x12 = self.encoder(t12)
        x12 = x12.view(x12.size(0), -1)
        embed_t12 = self.fc_embed(x12)

        diff = torch.abs(embed_t0 - embed_t12)
        combined = torch.cat((embed_t0, embed_t12, diff), dim=1)
        logits = self.classifier(combined)
        return logits.squeeze(1)


@dataclass
class TriTemporalModelConfig:
    """Configuration for the T0/T6/T12 sMCI-vs-pMCI progression model."""

    in_channels: int = 1
    base_channels: int = 16
    embedding_dim: int = 256
    dropout: float = 0.35
    group_norm_groups: int = 8


class ConvNormAct3D(nn.Module):
    """3D conv block using GroupNorm, which is stable for tiny MRI batch sizes."""

    def __init__(self, in_channels, out_channels, stride=1, groups=8):
        super().__init__()
        norm_groups = _valid_group_count(out_channels, groups)
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(norm_groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SqueezeExcite3D(nn.Module):
    """Channel attention for volumetric MRI features."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class ResidualSEBlock3D(nn.Module):
    """Residual 3D block with squeeze-excite attention."""

    def __init__(self, in_channels, out_channels, stride=1, groups=8):
        super().__init__()
        self.conv1 = ConvNormAct3D(in_channels, out_channels, stride=stride, groups=groups)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_valid_group_count(out_channels, groups), out_channels),
        )
        self.se = SqueezeExcite3D(out_channels)
        self.act = nn.SiLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_valid_group_count(out_channels, groups), out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.se(x)
        return self.act(x + residual)


class MRIEncoder3D(nn.Module):
    """Shared 3D encoder for T0, T6, and T12 scans."""

    def __init__(self, config=None):
        super().__init__()
        config = config or TriTemporalModelConfig()
        c = config.base_channels
        groups = config.group_norm_groups

        self.stem = ConvNormAct3D(config.in_channels, c, stride=1, groups=groups)
        self.stage1 = ResidualSEBlock3D(c, c, stride=1, groups=groups)
        self.stage2 = ResidualSEBlock3D(c, c * 2, stride=2, groups=groups)
        self.stage3 = ResidualSEBlock3D(c * 2, c * 4, stride=2, groups=groups)
        self.stage4 = ResidualSEBlock3D(c * 4, c * 8, stride=2, groups=groups)
        self.stage5 = ResidualSEBlock3D(c * 8, c * 8, stride=2, groups=groups)

        self.pool = nn.AdaptiveAvgPool3d(1)
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c * 8, config.embedding_dim),
            nn.LayerNorm(config.embedding_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(config.dropout),
        )

    def forward_features(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        return x

    def forward(self, x):
        features = self.forward_features(x)
        pooled = self.pool(features)
        return self.project(pooled)


class TemporalAttention(nn.Module):
    """Learns how much T0, T6, and T12 contribute to the prediction."""

    def __init__(self, embedding_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.Tanh(),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, embeddings):
        scores = self.score(embeddings).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(embeddings * weights.unsqueeze(-1), dim=1)
        return context, weights


class TriTemporalProgressionNet(nn.Module):
    """
    Three-timepoint longitudinal model for sMCI vs pMCI.

    Inputs are [B, 1, D, H, W] tensors for T0, T6, and T12. The positive
    class is pMCI, so train with BCEWithLogitsLoss.
    """

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TriTemporalModelConfig()
        d = self.config.embedding_dim

        self.encoder = MRIEncoder3D(self.config)
        self.temporal_attention = TemporalAttention(d)

        classifier_dim = d * 11
        self.classifier = nn.Sequential(
            nn.Linear(classifier_dim, d * 2),
            nn.LayerNorm(d * 2),
            nn.SiLU(inplace=True),
            nn.Dropout(self.config.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
            nn.SiLU(inplace=True),
            nn.Dropout(self.config.dropout),
            nn.Linear(d, 1),
        )

    def encode_timepoints(self, t0, t6, t12):
        e0 = self.encoder(t0)
        e6 = self.encoder(t6)
        e12 = self.encoder(t12)
        return e0, e6, e12

    def forward(self, t0, t6, t12, return_attention=False):
        e0, e6, e12 = self.encode_timepoints(t0, t6, t12)
        sequence = torch.stack([e0, e6, e12], dim=1)
        attended_context, attention_weights = self.temporal_attention(sequence)

        delta_06 = e6 - e0
        delta_612 = e12 - e6
        delta_012 = e12 - e0
        abs_delta_06 = torch.abs(delta_06)
        abs_delta_612 = torch.abs(delta_612)
        abs_delta_012 = torch.abs(delta_012)

        velocity_early = delta_06 / 6.0
        velocity_late = delta_612 / 6.0
        acceleration = velocity_late - velocity_early

        fused = torch.cat(
            [
                attended_context,
                e0,
                e6,
                e12,
                delta_06,
                delta_612,
                delta_012,
                abs_delta_06,
                abs_delta_612,
                abs_delta_012,
                acceleration,
            ],
            dim=1,
        )

        logits = self.classifier(fused).squeeze(1)
        if return_attention:
            return logits, attention_weights
        return logits

    def predict_proba(self, t0, t6, t12):
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(self.forward(t0, t6, t12))

    def freeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        for param in self.encoder.parameters():
            param.requires_grad = True

    def gradcam_target_layer(self):
        return self.encoder.stage5


class ModelFactory:

    names = ("compact", "siamese", "tri_temporal", "tri_temporal_progression")

    @classmethod
    def create(cls, model_name, **kwargs):
        name = str(model_name).strip().lower()
        if name == "compact":
            return Compact3DNet()
        if name == "siamese":
            return Siamese3DCNN(**kwargs)
        if name in ("tri_temporal", "tri_temporal_progression"):
            config = TriTemporalModelConfig(**kwargs)
            return TriTemporalProgressionNet(config)
        raise ValueError(f"Unknown model '{model_name}'. Choose one of: {', '.join(cls.names)}")
