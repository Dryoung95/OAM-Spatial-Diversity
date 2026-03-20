"""
Tikhonov Regularization Baseline for OAM Radar Imaging
=======================================================
Evaluates classical Tikhonov (L2-regularized) linear inversion on the
proposed well-conditioned observation matrix (Virtual Shift + Phase
Randomization, F=8 frequencies). Results are reported as median PSNR,
MAE, and RMSE over the test set, matching the evaluation protocol of
the main paper (Table II).

Usage
-----
    python scripts/baseline_tikhonov.py [--n_samples N] [--lmbda L]

Arguments
---------
    --n_samples : int, default 1000
        Number of test samples to evaluate.
    --lmbda     : float, default 0.05
        Tikhonov regularization coefficient lambda.
        Recommended range for kappa ~ 1e8: [0.01, 0.1].
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
sys.path.append(str(Path(__file__).parent.parent / "src"))
from physics import OAMRadarGeometry
from dataset import SparseTargetDataset


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Peak Signal-to-Noise Ratio (dB). Returns 100.0 for near-zero MSE."""
    mse = torch.mean((pred - target) ** 2)
    if mse < 1e-10:
        return 100.0
    return (20.0 * torch.log10(1.0 / torch.sqrt(mse))).item()


def mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - target)).item()


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_tikhonov_baseline(n_samples: int = 1000, lmbda: float = 0.05) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Samples: {n_samples}")
    print(f"Lambda : {lmbda}\n")

    # ------------------------------------------------------------------
    # 1. Build observation matrix (Virtual Shift enabled, matching paper)
    # ------------------------------------------------------------------
    radar = OAMRadarGeometry(image_size=24, use_shift=True)
    Phi = radar.generate_observation_matrix().to(device).to(torch.complex64)
    print(f"Phi shape : {Phi.shape}  (M_meas x N_pixels)")

    # ------------------------------------------------------------------
    # 2. Test dataset (same protocol as main evaluation)
    # ------------------------------------------------------------------
    dataset = SparseTargetDataset(
        Phi=Phi.cpu(),
        image_size=24,
        num_samples=n_samples,
        noise_std=0.001,
        augment=False,
    )

    # ------------------------------------------------------------------
    # 3. Pre-compute Tikhonov pseudo-inverse
    #    x_hat = (Phi^H Phi + lambda I)^{-1} Phi^H y
    # ------------------------------------------------------------------
    Phi_H = Phi.conj().T
    I = torch.eye(Phi.shape[1], device=device, dtype=torch.complex64)
    tikhonov_inv = torch.linalg.solve(Phi_H @ Phi + lmbda * I, Phi_H)

    # ------------------------------------------------------------------
    # 4. Evaluate
    # ------------------------------------------------------------------
    psnr_list, mae_list, rmse_list = [], [], []

    for i in tqdm(range(len(dataset)), desc="Tikhonov inference"):
        y, x_gt = dataset[i]
        y = y.to(device).to(torch.complex64)
        x_gt = x_gt.to(device)

        x_rec = (tikhonov_inv @ y).real
        x_rec = torch.clamp(x_rec.view(24, 24), 0.0, 1.0)

        psnr_list.append(psnr(x_rec, x_gt))
        mae_list.append(mae(x_rec, x_gt))
        rmse_list.append(rmse(x_rec, x_gt))

    # ------------------------------------------------------------------
    # 5. Report
    # ------------------------------------------------------------------
    psnr_arr = np.array(psnr_list)
    print("\n" + "=" * 50)
    print("TIKHONOV REGULARIZATION BASELINE — RESULTS")
    print("=" * 50)
    print(f"  PSNR  Median : {np.median(psnr_arr):.2f} dB")
    print(f"  PSNR  Mean   : {psnr_arr.mean():.2f} dB  "
          f"(std {psnr_arr.std():.2f} dB)")
    print(f"  MAE   Mean   : {np.mean(mae_list):.4f}")
    print(f"  RMSE  Mean   : {np.mean(rmse_list):.4f}")
    print("=" * 50)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tikhonov regularization baseline for OAM radar imaging."
    )
    parser.add_argument(
        "--n_samples", type=int, default=1000,
        help="Number of test samples (default: 1000).",
    )
    parser.add_argument(
        "--lmbda", type=float, default=0.05,
        help="Tikhonov regularization coefficient (default: 0.05).",
    )
    args = parser.parse_args()
    run_tikhonov_baseline(n_samples=args.n_samples, lmbda=args.lmbda)
