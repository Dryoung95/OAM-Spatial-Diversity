"""
OAM Radar Imaging - Training Convergence Curves

Reads the training history produced by the main training script and generates
a two-panel figure showing:

  (a) Validation PSNR (dB) vs. epoch.
  (b) Training loss vs. epoch.

The figure is saved as a PDF suitable for direct inclusion in a manuscript.

Usage
-----
    python scripts/plotting/plot_convergence.py

Input
-----
    outputs/training_history.json
        JSON file with keys ``val_psnrs`` (list[float]) and
        ``train_losses`` (list[float]).

Output
------
    convergence_profile.pdf

Author : Jiayan Chen
Date   : 2026-03-13
License: MIT
"""

import json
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
# Main plotting routine
# ------------------------------------------------------------------

def plot_convergence(
    history_path: str | None = None,
    output_path: str = "convergence_profile.pdf",
) -> None:
    """
    Generate the two-panel convergence figure.

    Parameters
    ----------
    history_path : str or None
        Path to ``training_history.json``.  Defaults to
        ``<repo_root>/outputs/training_history.json``.
    output_path : str
        Destination path for the saved PDF figure.
    """
    if history_path is None:
        history_path = Path(__file__).parent.parent.parent / "outputs" / "training_history.json"

    with open(history_path, "r") as fh:
        history = json.load(fh)

    epochs = range(1, len(history["val_psnrs"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # ------------------------------------------------------------------
    # Panel (a): Validation PSNR
    # ------------------------------------------------------------------
    ax1.plot(
        epochs,
        history["val_psnrs"],
        color="firebrick",
        linewidth=1.2,
        label="Virtual Shift (Proposed)",
    )
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation PSNR (dB)")
    ax1.set_title("(a) Validation PSNR")
    ax1.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
    ax1.legend(frameon=True, edgecolor="0.8")

    # ------------------------------------------------------------------
    # Panel (b): Training loss
    # ------------------------------------------------------------------
    ax2.plot(
        range(1, len(history["train_losses"]) + 1),
        history["train_losses"],
        color="firebrick",
        linewidth=1.2,
        label="Training Loss",
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("(b) Training Loss")
    ax2.grid(True, linestyle="--", linewidth=0.4, alpha=0.6)
    ax2.legend(frameon=True, edgecolor="0.8")

    fig.tight_layout()
    fig.savefig(output_path)
    print(f"Convergence figure saved to: {output_path}")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    plot_convergence()
