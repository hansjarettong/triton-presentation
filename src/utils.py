"""Shared GPU helpers and clean matplotlib styling for benchmarks."""

from __future__ import annotations

from pathlib import Path
import sys
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import triton

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "assets" / "plots"
DATA_DIR = PROJECT_ROOT / "data"


def get_device() -> torch.device:
    """Return the active Triton/CUDA torch device, asserting CUDA is available."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required to run Triton kernels. "
            "Make sure you launched Docker with GPU access (`docker compose run --rm bench`)."
        )
    driver = triton.runtime.driver.active
    if hasattr(driver, "get_active_torch_device"):
        return driver.get_active_torch_device()
    return torch.device("cuda", torch.cuda.current_device())


def get_gpu_info() -> dict[str, str | int | float]:
    """Return human-readable GPU metadata for stamping plots and logs."""
    dev = get_device()
    props = torch.cuda.get_device_properties(dev)
    return {
        "name": props.name,
        "total_memory_gb": round(props.total_memory / (1024**3), 1),
        "sm_count": props.multi_processor_count,
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda or "unknown",
    }


def apply_plot_style() -> None:
    """Apply a clean, slide-friendly dark/light-compatible plotting style."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#f1f5f9",
            "axes.titlecolor": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f1f5f9",
            "grid.color": "#334155",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "legend.facecolor": "#1e293b",
            "legend.edgecolor": "#475569",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "savefig.facecolor": "#0f172a",
        }
    )
