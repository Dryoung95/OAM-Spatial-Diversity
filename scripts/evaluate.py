"""
OAM Radar Imaging - Evaluation Script

This script evaluates the trained model and compares with baseline methods.
Usage:
    python evaluate.py --checkpoint_path outputs/best_model.pth

Author: Jiayan Chen
Date: 2026-03-13
License: MIT
"""

import torch
import numpy as np
from pathlib import Path
import json
import argparse
import random
import sys
from tqdm import tqdm
from torch.utils.data import DataLoader

# Ensure src is in the path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from physics import OAMRadarGeometry
from dataset import SparseTargetDataset
from model import EndToEndReconstructionNet


def calculate_metrics(pred, target):
    """Calculate PSNR, MAE, and RMSE metrics."""
    target_energy = torch.sum(target).item()
    if target_energy < 0.1: # Skip near-empty targets
        return None

    mse = torch.mean((pred - target) ** 2)
    # Cap PSNR at 70dB to prevent extreme values
    if mse.item() < 1e-8:
        psnr = 70.0 
    else:
        psnr = 20 * torch.log10(torch.tensor(1.0) / torch.sqrt(mse)).item()

    return {
        'psnr': psnr,
        'mae': torch.mean(torch.abs(pred - target)).item(),
        'rmse': torch.sqrt(mse).item(),
    }


def evaluate_model(model, dataloader, device):
    """
    Evaluate model on dataset.
    """
    model.eval()
    all_psnr, all_mae, all_rmse = [], [], []

    with torch.no_grad():
        for y, x_gt in tqdm(dataloader, desc="Evaluating"):
            y = y.to(device)
            x_gt = x_gt.to(device)
            x_pred = model(y)

            for i in range(x_pred.shape[0]):
                metrics = calculate_metrics(x_pred[i], x_gt[i])
                if metrics:
                    all_psnr.append(metrics['psnr'])
                    all_mae.append(metrics['mae'])
                    all_rmse.append(metrics['rmse'])

    return {
        'psnr': {
            'mean': np.mean(all_psnr), 'std': np.std(all_psnr),
            'min': np.min(all_psnr), 'max': np.max(all_psnr), 'median': np.median(all_psnr)
        },
        'mae': {'mean': np.mean(all_mae), 'std': np.std(all_mae)},
        'rmse': {'mean': np.mean(all_rmse), 'std': np.std(all_rmse)},
        'num_evaluated': len(all_psnr)
    }


def main():
    project_root = Path(__file__).parent.parent
    default_checkpoint = project_root / "outputs" / "best_model.pth"
    default_output = project_root / "results" / "evaluation_metrics.json"

    parser = argparse.ArgumentParser(description='Evaluate OAM radar imaging model')
    parser.add_argument('--checkpoint_path', type=str, default=str(default_checkpoint))
    parser.add_argument('--num_samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=99999)
    args = parser.parse_args()

    # Configuration
    IMAGE_SIZE, OAM_MODES = 24, (-3, 3)
    NUM_FREQUENCIES, FREQ_BANDWIDTH = 8, 0.5
    BATCH_SIZE = 64

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    print(f"Loading checkpoint from: {args.checkpoint_path}")
    print(f"  Saved PSNR (val): {checkpoint.get('psnr', 'unknown'):.2f} dB")

    # Physical Model
    radar = OAMRadarGeometry(image_size=IMAGE_SIZE, oam_modes=OAM_MODES,
                             num_frequencies=NUM_FREQUENCIES, freq_bandwidth=FREQ_BANDWIDTH)
    Phi = radar.generate_observation_matrix()

    # Dataset
    test_dataset = SparseTargetDataset(Phi=Phi, image_size=IMAGE_SIZE, num_samples=args.num_samples, 
                                        noise_std=0.001, augment=False, seed=args.seed)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model
    model = EndToEndReconstructionNet(
        measurement_dim=Phi.shape[0], image_size=IMAGE_SIZE,
        hidden_dim=checkpoint['config']['hidden_dim']
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate
    results = evaluate_model(model, test_loader, device)

    # Output
    print("\n" + "="*40 + "\nEvaluation Results\n" + "="*40)
    print(f"PSNR (Median): {results['psnr']['median']:.2f} dB")
    print(f"PSNR (Mean):   {results['psnr']['mean']:.2f} ± {results['psnr']['std']:.2f} dB")
    print(f"MAE:           {results['mae']['mean']:.4f}")
    print(f"Samples:       {results['num_evaluated']}")


if __name__ == "__main__":
    main()