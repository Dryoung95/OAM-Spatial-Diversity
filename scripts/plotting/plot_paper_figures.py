"""
OAM Radar Imaging - Paper Figure: Singular Value Spectrum

Generates Figure 1 of the paper, comparing the normalised singular value
spectra of the static baseline and the proposed virtual-shift sensing matrices.
The singular value arrays are produced by ``diagnose_physics.py`` and saved as
``sv_static.npy`` and ``sv_shifted.npy`` in the working directory.

Usage
-----
    # Step 1 – generate the .npy files (if not already present)
    python scripts/diagnose_physics.py

    # Step 2 – render the figure
    python scripts/plotting/plot_paper_figures.py

Output
------
    fig1_singular_values.pdf

Author : Jiayan Chen
Date   : 2026-03-13
License: MIT
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ------------------------------------------------------------------
# Matplotlib style settings for publication-quality figures
# ------------------------------------------------------------------

plt.rcParams.update({
    "font.family"      : "serif",
    "font.size"        : 10,
    "axes.labelsize"   : 10,
    "legend.fontsize"  : 9,
    "xtick.labelsize"  : 9,
    "ytick.labelsize"  : 9,
    "figure.dpi"       : 150,
    "pdf.fonttype"     : 42,   # embed TrueType fonts in PDF
})


# ------------------------------------------------------------------
# Figure 1 – Normalised singular value spectrum
# ------------------------------------------------------------------

def plot_singular_value_spectrum(
    sv_static_path: str = "sv_static.npy",
    sv_shifted_path: str = "sv_shifted.npy",
    output_path: str = "fig1_singular_values.pdf",
) -> None:
    """
    Plot the normalised singular value spectra for both configurations.

    Parameters
    ----------
    sv_static_path : str
        Path to the .npy file containing singular values of the static matrix.
    sv_shifted_path : str
        Path to the .npy file containing singular values of the shifted matrix.
    output_path : str
        Destination path for the saved PDF figure.
    """
    sv_static  = np.load(sv_static_path)
    sv_shifted = np.load(sv_shifted_path)

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.plot(
        sv_static  / sv_static[0],
        label="Static (Baseline)",
        color="steelblue",
        linestyle="--",
        linewidth=1.2,
    )
    ax.plot(
        sv_shifted / sv_shifted[0],
        label="Virtual Shift (Proposed)",
        color="firebrick",
        linestyle="-",
        linewidth=1.2,
    )
    ax.axhline(0.01, color="black", linestyle=":", linewidth=0.8, label="Threshold (1 %)")

    ax.set_yscale("log")
    ax.set_xlabel("Singular value index")
    ax.set_ylabel("Normalised singular value")
    ax.legend(frameon=True, edgecolor="0.8")
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.6)

    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Figure saved to: {output_path}")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    plot_singular_value_spectrum()
