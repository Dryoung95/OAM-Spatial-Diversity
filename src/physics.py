"""
OAM Radar Imaging - Physical Observation Model

This module implements the forward measurement model for an Orbital Angular
Momentum (OAM) radar imaging system.  The observation matrix Phi encodes the
phase-mode structure of a uniform circular array (UCA) transmitter together
with per-frequency virtual aperture shifts that improve the effective rank of
the sensing matrix.

Reference geometry
------------------
- UCA transmitter of radius *a* radiating OAM modes l in [l_min, l_max].
- N uniformly spaced receivers on a co-planar ring of the same radius.
- F discrete carrier frequencies spanning a fractional bandwidth B.
- Target scene discretised on an M x M Cartesian grid at range R.

The (f, l, n)-th row of Phi is

    Phi_{f,l,n}(rho, phi) = J_l(k_f * a * sin(theta)) *
                             exp(j * [l*(phi - phi_n) + psi_n + delta_{f,n}])

where theta = arctan(rho / R), phi_n = 2*pi*n/N, psi_n is a random receiver
phase, and delta_{f,n} is the additional phase due to the per-frequency array
centre shift.

Author : Jiayan Chen
Date   : 2026-03-13
License: MIT
"""

import numpy as np
import torch
from scipy.special import jv
from typing import Tuple


class OAMRadarGeometry:
    """
    Encapsulates the geometry and forward model of an OAM radar imager.

    Parameters
    ----------
    image_size : int
        Side length M of the square target scene (pixels).
    oam_modes : tuple of (int, int)
        Inclusive range (l_min, l_max) of OAM mode indices transmitted.
    array_radius : float
        Radius *a* of the uniform circular array (metres).
    wavelength : float
        Centre wavelength lambda_0 (metres).
    target_distance : float
        Range R from array plane to target scene (metres).
    num_receivers : int
        Number N of receive elements on the UCA.
    num_frequencies : int
        Number F of discrete carrier frequencies.
    freq_bandwidth : float
        Fractional bandwidth B = Delta_f / f_0.
    use_shift : bool
        If True, apply per-frequency virtual aperture shifts (proposed method).
        If False, all shifts are zero (static baseline for ablation study).
    """

    def __init__(
        self,
        image_size: int = 24,
        oam_modes: Tuple[int, int] = (-3, 3),
        array_radius: float = 0.5,
        wavelength: float = 0.03,
        target_distance: float = 10.0,
        num_receivers: int = 32,
        num_frequencies: int = 8,
        freq_bandwidth: float = 0.5,
        use_shift: bool = True,
    ):
        self.M = image_size
        self.l_min, self.l_max = oam_modes
        self.a = array_radius
        self.lam = wavelength
        self.R = target_distance
        self.N = num_receivers
        self.F = num_frequencies
        self.freq_bandwidth = freq_bandwidth
        self.use_shift = use_shift

        # Wave-number grid
        self.k0 = 2 * np.pi / self.lam
        k_low  = self.k0 * (1.0 - freq_bandwidth / 2.0)
        k_high = self.k0 * (1.0 + freq_bandwidth / 2.0)
        self.k_list = np.linspace(k_low, k_high, self.F)
        self.k = self.k0

        # OAM mode list
        self.oam_list = list(range(self.l_min, self.l_max + 1))
        self.L = len(self.oam_list)

        # Fixed random receiver phases (seed ensures reproducibility)
        np.random.seed(42)
        self.receiver_random_phases = np.random.uniform(0, 2 * np.pi, self.N)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate_observation_matrix(self) -> torch.Tensor:
        """
        Construct the complex-valued observation (sensing) matrix Phi.

        The matrix has shape (F * L * N, M * M).  Each row corresponds to one
        (frequency, OAM mode, receiver) measurement channel.  The matrix is
        Frobenius-normalised so that ||Phi||_F = sqrt(total_rows).

        Returns
        -------
        torch.Tensor
            Complex64 tensor of shape (F * L * N, M^2).
        """
        # Per-frequency array centre shifts, bounded within 20 % of array radius
        shift_range = self.a * 0.2
        np.random.seed(42)
        if self.use_shift:
            shifts = np.random.uniform(-shift_range, shift_range, (self.F, 2))
        else:
            shifts = np.zeros((self.F, 2))

        # Target scene coordinates (normalised to [-1, 1])
        x_coords = np.linspace(-1, 1, self.M)
        y_coords = np.linspace(-1, 1, self.M)
        X, Y = np.meshgrid(x_coords, y_coords)
        rho   = np.sqrt(X**2 + Y**2)
        phi   = np.arctan2(Y, X)
        theta = np.arctan(rho / self.R)

        total_rows = self.F * self.L * self.N
        Phi = np.zeros((total_rows, self.M * self.M), dtype=np.complex64)

        for f_idx, k_f in enumerate(self.k_list):
            dx, dy = shifts[f_idx]
            bessel_arg = k_f * self.a * np.sin(theta)

            for l_idx, l in enumerate(self.oam_list):
                J_l = jv(l, bessel_arg)

                for n_idx in range(self.N):
                    phi_n = 2 * np.pi * n_idx / self.N
                    rx = self.a * np.cos(phi_n) + dx
                    ry = self.a * np.sin(phi_n) + dy

                    # Additional phase from virtual aperture displacement
                    phase_shift = k_f * (rx * X.flatten() + ry * Y.flatten()) / self.R

                    row_idx = f_idx * (self.L * self.N) + l_idx * self.N + n_idx
                    phase = (
                        l * (phi.flatten() - phi_n)
                        + self.receiver_random_phases[n_idx]
                        + phase_shift
                    )
                    Phi[row_idx, :] = J_l.flatten() * np.exp(1j * phase)

        # Frobenius normalisation
        frob = np.linalg.norm(Phi)
        if frob > 1e-10:
            Phi = Phi * (np.sqrt(total_rows) / frob)

        return torch.from_numpy(Phi)

    def get_measurement_dimension(self) -> int:
        """Return the total number of measurement channels (F * L * N)."""
        return self.F * self.L * self.N

    def get_image_dimension(self) -> int:
        """Return the number of image pixels (M^2)."""
        return self.M * self.M

    def get_effective_rank_upper_bound(self) -> int:
        """Return the theoretical upper bound on the effective rank (F * L)."""
        return self.F * self.L

    def __repr__(self) -> str:
        return (
            f"OAMRadarGeometry("
            f"M={self.M}, modes=[{self.l_min},{self.l_max}], "
            f"N={self.N}, F={self.F}, use_shift={self.use_shift})"
        )


# ----------------------------------------------------------------------
# Quick sanity check
# ----------------------------------------------------------------------

if __name__ == "__main__":
    radar = OAMRadarGeometry(image_size=24, use_shift=True)
    print(radar)
    Phi = radar.generate_observation_matrix()
    print(f"Observation matrix shape : {Phi.shape}")
    print(f"Measurement dimension    : {radar.get_measurement_dimension()}")
    print(f"Effective rank bound     : {radar.get_effective_rank_upper_bound()}")
