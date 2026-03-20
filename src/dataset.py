"""
OAM Radar Imaging - Dataset Module

This module implements the dataset generation for OAM radar sparse target imaging.
It generates synthetic sparse targets and simulates the forward measurement process.
Fixed: Ensure type consistency (Complex64) between Phi and x_vec.

Author: Jiayan Chen
Date: 2026-03-13
License: MIT
"""

import torch
import numpy as np
from torch.utils.data import Dataset
from typing import Tuple, Optional


class SparseTargetDataset(Dataset):
    """
    Sparse Target Dataset for OAM Radar Imaging.
    """

    def __init__(
        self,
        Phi: torch.Tensor,
        image_size: int = 24,
        num_samples: int = 30000,
        noise_std: float = 0.001,
        num_targets: Tuple[int, int] = (1, 3),
        augment: bool = True,
        seed: Optional[int] = None
    ):
        """
        Initialize the sparse target dataset.
        """
        # Cast to complex64 for GPU compatibility and to avoid matmul type conflicts
        self.Phi = Phi.to(torch.complex64)
        self.M = image_size
        self.num_samples = num_samples
        self.noise_std = noise_std
        self.num_targets = num_targets
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate a single sample.
        """
        # Use per-sample seed to ensure reproducibility across multiple workers
        if self.seed is not None:
            np.random.seed(self.seed + idx)
            torch.manual_seed(self.seed + idx)

        # Generate sparse target image [M, M]
        x = self._generate_sparse_target()

        # Apply data augmentation if enabled
        if self.augment:
            x = self._apply_augmentation(x)

        # Forward measurement process: y = Φx + noise
        # Flatten and cast to complex64 to match Phi dtype
        x_vec = x.flatten().to(torch.complex64)

        # self.Phi is complex64; matmul is type-safe
        y = torch.matmul(self.Phi, x_vec)

        # Add complex Gaussian noise (kept as complex64)
        noise = torch.complex(
            torch.randn_like(y.real, dtype=torch.float32), 
            torch.randn_like(y.imag, dtype=torch.float32)
        ) * self.noise_std
        
        y = y + noise

        return y, x

    def _generate_sparse_target(self) -> torch.Tensor:
        image = torch.zeros(self.M, self.M, dtype=torch.float32)
        num_objs = np.random.randint(self.num_targets[0], self.num_targets[1] + 1)

        ii, jj = np.mgrid[0:self.M, 0:self.M]
        margin = self.M // 4
        max_r  = max(2, self.M // 6)
        min_r  = 2
        max_side = max(3, self.M // 4)
        min_side = 3

        for _ in range(num_objs):
            shape_type = np.random.choice(['circle', 'rectangle'])

            if shape_type == 'circle':
                cx = np.random.randint(margin, self.M - margin)
                cy = np.random.randint(margin, self.M - margin)
                r  = np.random.randint(min_r, max_r + 1)
                mask = (ii - cy) ** 2 + (jj - cx) ** 2 <= r ** 2
                image[mask] = 1.0
            else:
                w  = np.random.randint(min_side, max_side + 1)
                h  = np.random.randint(min_side, max_side + 1)
                x1 = np.random.randint(margin, max(margin + 1, self.M - margin - w))
                y1 = np.random.randint(margin, max(margin + 1, self.M - margin - h))
                image[y1:y1 + h, x1:x1 + w] = 1.0

        return image

    def _apply_augmentation(self, x: torch.Tensor) -> torch.Tensor:
        # Random rotation (0, 90, 180, 270 degrees)
        k = np.random.randint(0, 4)
        x = torch.rot90(x, k=k, dims=[0, 1])

        # Random horizontal flip
        if np.random.rand() > 0.5:
            x = torch.flip(x, dims=[1])

        # Random vertical flip
        if np.random.rand() > 0.5:
            x = torch.flip(x, dims=[0])

        return x