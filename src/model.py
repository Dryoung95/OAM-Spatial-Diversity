"""
OAM Radar Imaging - Neural Network Model

This module implements the end-to-end deep learning model for OAM radar imaging.
The model directly learns the mapping from measurement vectors to target images.

Author: Jiayan Chen
Date: 2026-03-06
License: MIT
"""

import torch
import torch.nn as nn
from typing import Optional


class ResBlock(nn.Module):
    """Residual block for spatial feature refinement."""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)


class EndToEndReconstructionNet(nn.Module):
    """
    End-to-End Reconstruction Network for OAM Radar Imaging.

    Key design choices:
    - Input L2-normalisation: makes the network invariant to |y| magnitude,
      removing sensitivity to scene energy variation.
    - Deeper feature extractor with LayerNorm for training stability.
    - 6×6 seed map (128 channels) → decoder 6→12→24.
    """

    def __init__(
        self,
        measurement_dim: int = 224,
        image_size: int = 24,
        hidden_dim: int = 768
    ):
        super().__init__()

        self.measurement_dim = measurement_dim
        self.image_size = image_size
        self.hidden_dim = hidden_dim

        # --- 1. Input normalisation (learned scale) ---
        self.input_scale = nn.Parameter(torch.ones(1))

        # --- 2. Feature extractor ---
        self.feature_extractor = nn.Sequential(
            nn.Linear(measurement_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # --- 3. FC → spatial (6×6 seed map, 128 channels) ---
        self.fc_to_spatial = nn.Sequential(
            nn.Linear(hidden_dim, 6 * 6 * 128),
            nn.GELU(),
        )

        # --- 4. Decoder: 6→12→24 ---
        self.decoder = nn.Sequential(
            # 6×6 → 12×12
            nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResBlock(128),

            # 12×12 → 24×24
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResBlock(64),

            # Refinement
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock(32),

            # Output
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        batch_size = y.shape[0]

        # Stack real and imaginary parts → [B, 2*M]
        y_cat = torch.cat([y.real, y.imag], dim=1)

        # L2-normalise per sample then re-scale
        y_norm = y_cat / (torch.norm(y_cat, dim=1, keepdim=True) + 1e-8)
        y_norm = y_norm * self.input_scale

        features = self.feature_extractor(y_norm)
        spatial  = self.fc_to_spatial(features)
        spatial  = spatial.view(batch_size, 128, 6, 6)
        output   = self.decoder(spatial).squeeze(1)   # [B, 24, 24]
        return output

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f"EndToEndReconstructionNet(\n"
            f"  measurement_dim={self.measurement_dim},\n"
            f"  image_size={self.image_size}×{self.image_size},\n"
            f"  hidden_dim={self.hidden_dim},\n"
            f"  trainable_parameters={self.count_parameters():,}\n"
            f")"
        )


class CombinedLoss(nn.Module):
    """
    Combined Loss Function: L1 + L2.

    Simple and proven stable for sparse target reconstruction.
    L1 promotes sparsity; L2 promotes smoothness.

    Attributes:
        alpha (float): Weight for L1 loss (1-alpha for L2 loss)
    """

    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.l1_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.alpha * self.l1_loss(pred, target) + (1 - self.alpha) * self.l2_loss(pred, target)


if __name__ == "__main__":
    # Example usage
    model = EndToEndReconstructionNet(
        measurement_dim=224,
        image_size=24,
        hidden_dim=768
    )
    print(model)

    # Test forward pass
    batch_size = 4
    y = torch.randn(batch_size, 224, dtype=torch.complex64)
    x_pred = model(y)
    print(f"\nInput shape: {y.shape}")
    print(f"Output shape: {x_pred.shape}")

    # Test loss
    x_true = torch.rand(batch_size, 24, 24)
    criterion = CombinedLoss(alpha=0.5)
    loss = criterion(x_pred, x_true)
    print(f"Loss: {loss.item():.6f}")
