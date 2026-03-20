"""
OAM Radar Imaging - Visualization Script

This script loads a trained model checkpoint and visualizes the reconstruction
result for a single test sample, saving the output as a PNG image.

Usage:
    python visualize.py

Author: Jiayan Chen
Date: 2026-03-13
License: MIT
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))
from physics import OAMRadarGeometry
from model import EndToEndReconstructionNet
from dataset import SparseTargetDataset


def visualize():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model checkpoint
    checkpoint_path = Path(__file__).parent.parent / "outputs" / "best_model.pth"
    checkpoint = torch.load(checkpoint_path, map_location=device)

    radar = OAMRadarGeometry(image_size=24)
    Phi = radar.generate_observation_matrix()

    model = EndToEndReconstructionNet(
        measurement_dim=Phi.shape[0], image_size=24,
        hidden_dim=checkpoint['config']['hidden_dim']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Generate a single test sample
    dataset = SparseTargetDataset(Phi=Phi, num_samples=1, noise_std=0.001)
    y, x_gt = dataset[0]
    y = y.unsqueeze(0).to(device)

    # Run inference
    with torch.no_grad():
        x_pred = model(y).cpu().squeeze()

    # Plot and save
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(x_gt.numpy(), cmap='gray', vmin=0, vmax=1)
    axes[0].set_title("Ground Truth")
    axes[1].imshow(x_pred.numpy(), cmap='gray', vmin=0, vmax=1)
    axes[1].set_title("Reconstructed")
    plt.savefig("reconstruction_sample.png")
    print("Visualization saved to: reconstruction_sample.png")


if __name__ == "__main__":
    visualize()
