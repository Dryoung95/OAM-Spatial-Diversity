"""
OAM Radar Imaging - Physical Model Diagnostic (Ablation Study)

This script performs a controlled ablation study to quantify the improvement
in sensing-matrix quality introduced by the proposed per-frequency virtual
aperture shift.  Two configurations are evaluated:

  * Static (Baseline)        -- all frequency sub-arrays share the same
                                 physical centre; use_shift=False.
  * Virtual Shift (Proposed) -- each frequency sub-array is displaced by a
                                 small random offset; use_shift=True.

For each configuration the following metrics are reported:

  1. Condition number  kappa = sigma_max / sigma_min  of the real-valued
     augmented matrix [Re(Phi); Im(Phi)].
  2. Effective rank    r_10  = |{i : sigma_i / sigma_max > 0.10}|.
  3. Mutual coherence  mu    = max_{i != j} |<phi_i, phi_j>| / (||phi_i|| ||phi_j||),
     estimated on a random column subset of size min(500, M^2).

Singular value arrays are saved as NumPy .npy files for subsequent plotting.

Usage
-----
    python diagnose_physics.py

Author : Jiayan Chen
Date   : 2026-03-13
License: MIT
"""

import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))
from physics import OAMRadarGeometry

# ------------------------------------------------------------------
# Global configuration
# ------------------------------------------------------------------

IMAGE_SIZE = 24


# ------------------------------------------------------------------
# Diagnostic routine
# ------------------------------------------------------------------

def run_diagnostic(label: str, use_shift: bool) -> None:
    """
    Evaluate sensing-matrix quality metrics for one experimental configuration.

    Parameters
    ----------
    label : str
        Human-readable name printed in the section header.
    use_shift : bool
        Passed directly to OAMRadarGeometry; controls whether virtual aperture
        shifts are applied.
    """
    print(f"\n{'=' * 20}  DIAGNOSTIC: {label}  {'=' * 20}")

    radar = OAMRadarGeometry(
        image_size=IMAGE_SIZE,
        oam_modes=(-3, 3),
        array_radius=0.5,
        num_frequencies=8,
        freq_bandwidth=0.5,
        use_shift=use_shift,
    )

    Phi    = radar.generate_observation_matrix()
    Phi_np = Phi.numpy()

    # ------------------------------------------------------------------
    # 1. Singular value analysis
    # ------------------------------------------------------------------
    Phi_aug = np.vstack([Phi_np.real, Phi_np.imag])
    _, sv, _ = np.linalg.svd(Phi_aug, full_matrices=False)

    sv_filename = "sv_shifted.npy" if use_shift else "sv_static.npy"
    np.save(sv_filename, sv)

    cond   = sv[0] / (sv[-1] + 1e-12)
    rank10 = int(np.sum((sv / sv[0]) > 0.10))

    print(f"  Condition Number : {cond:.2e}")
    print(f"  Effective Rank   : {rank10}")

    # ------------------------------------------------------------------
    # 2. Mutual coherence (estimated on a random column subset)
    # ------------------------------------------------------------------
    col_norms     = np.linalg.norm(Phi_aug, axis=0, keepdims=True)
    Phi_normalised = Phi_aug / (col_norms + 1e-12)

    subset_size = min(500, Phi_normalised.shape[1])
    rng = np.random.default_rng(seed=0)
    idx = rng.choice(Phi_normalised.shape[1], size=subset_size, replace=False)

    G = np.abs(Phi_normalised[:, idx].T @ Phi_normalised[:, idx])
    np.fill_diagonal(G, 0)
    mu = G.max()

    print(f"  Mutual Coherence : {mu:.4f}")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    run_diagnostic(label="STATIC (Baseline)",        use_shift=False)
    run_diagnostic(label="VIRTUAL SHIFT (Proposed)", use_shift=True)
