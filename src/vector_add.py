"""Demo 1: Vector Addition in OpenAI Triton.

Covers the 4-piece Triton mental model (DRAM vs SRAM, isolated PIDs,
BLOCK_SIZE, mask), ragged-length correctness verification, PyTorch vs Triton
bandwidth benchmarking, the BLOCK_SIZE Goldilocks experiment, and @triton.autotune.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

from src.utils import PLOTS_DIR, apply_plot_style, get_device, get_gpu_info


@triton.jit
def add_kernel(
    x_ptr,  # Pointer to first input vector
    y_ptr,  # Pointer to second input vector
    output_ptr,  # Pointer to output vector
    n_elements,  # Size of the vector
    BLOCK_SIZE: tl.constexpr,  # Elements processed per program
):
    # 1. Identify which program instance this is in the 1D launch grid
    pid = tl.program_id(axis=0)
    # 2. Compute the vector of offsets this program owns
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # 3. Mask out-of-bounds lanes when n_elements is not a multiple of BLOCK_SIZE
    mask = offsets < n_elements
    # 4. Load from DRAM -> compute in registers (SRAM) -> store once to DRAM
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)


def add(x: torch.Tensor, y: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """Launch wrapper for add_kernel."""
    device = get_device()
    output = torch.empty_like(x)
    assert x.device == device and y.device == device and output.device == device
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=block_size)
    return output


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
    ],
    key=["n_elements"],
)
@triton.jit
def add_kernel_autotuned(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def verify_vector_add(n: int = 1000) -> float:
    """Verify exact correctness on a ragged length (n=1000, BLOCK_SIZE=1024)."""
    device = get_device()
    torch.manual_seed(0)
    x = torch.rand(n, device=device, dtype=torch.float32)
    y = torch.rand(n, device=device, dtype=torch.float32)
    ref = x + y
    out = add(x, y, block_size=1024)
    max_diff = float(torch.max(torch.abs(ref - out)).item())
    assert torch.allclose(out, ref), f"Vector add mismatch: max_diff={max_diff}"
    return max_diff


def run_autotune_demo(n: int = 2**22) -> dict:
    """Run @triton.autotune on vector add and return best config + bandwidth."""
    device = get_device()
    torch.manual_seed(0)
    x = torch.rand(n, device=device, dtype=torch.float32)
    y = torch.rand(n, device=device, dtype=torch.float32)
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    ms = triton.testing.do_bench(
        lambda: add_kernel_autotuned[grid](x, y, output, n_elements)
    )
    torch.testing.assert_close(output, x + y)
    gbps = 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return {
        "n": n,
        "gbps": gbps,
        "best_config": str(add_kernel_autotuned.best_config),
    }


def benchmark_vector_add(
    save_path: Path | None = None,
    exponents: range = range(12, 27, 2),
    show: bool = False,
) -> dict:
    """Benchmark Triton vs PyTorch vector addition bandwidth (GB/s)."""
    device = get_device()
    gpu = get_gpu_info()
    sizes = [2**i for i in exponents]
    triton_gbps, torch_gbps = [], []

    for size in sizes:
        x = torch.rand(size, device=device, dtype=torch.float32)
        y = torch.rand(size, device=device, dtype=torch.float32)
        moved_bytes = 3 * x.numel() * x.element_size()

        ms_torch = triton.testing.do_bench(lambda: x + y)
        ms_triton = triton.testing.do_bench(lambda: add(x, y))

        torch_gbps.append(moved_bytes * 1e-9 / (ms_torch * 1e-3))
        triton_gbps.append(moved_bytes * 1e-9 / (ms_triton * 1e-3))

    if save_path is not None or show:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        ax.plot(sizes, triton_gbps, marker="o", lw=2.5, color="#38bdf8", label="Triton (BLOCK_SIZE=1024)")
        ax.plot(sizes, torch_gbps, marker="s", lw=2.5, ls="--", color="#34d399", label="PyTorch (x + y)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Vector length (FP32 elements)")
        ax.set_ylabel("Effective Bandwidth (GB/s)")
        ax.set_title(f"Vector Add Bandwidth: Triton vs PyTorch\n{gpu['name']} ({gpu['total_memory_gb']} GB)")
        ax.grid(True, which="both")
        ax.legend(loc="lower right")
        fig.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    return {
        "sizes": sizes,
        "triton_gbps": triton_gbps,
        "torch_gbps": torch_gbps,
        "peak_triton_gbps": max(triton_gbps),
        "peak_torch_gbps": max(torch_gbps),
    }


def run_block_size_experiment(
    save_path: Path | None = None,
    n: int = 2**24,
    blocks: tuple[int, ...] = (32, 1024, 65536),
    show: bool = False,
) -> dict:
    """Measure bandwidth across small, Goldilocks, and extreme BLOCK_SIZE values."""
    device = get_device()
    gpu = get_gpu_info()
    torch.manual_seed(0)
    x = torch.rand(n, device=device, dtype=torch.float32)
    y = torch.rand(n, device=device, dtype=torch.float32)
    output = torch.empty_like(x)
    n_elements = output.numel()
    moved_bytes = 3 * x.numel() * x.element_size()

    results = []
    for block in blocks:
        try:
            def launch(b=block):
                grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
                add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=b)

            ms = triton.testing.do_bench(launch)
            torch.testing.assert_close(output, x + y)
            gbps = moved_bytes * 1e-9 / (ms * 1e-3)
            results.append({"block": block, "label": str(block), "gbps": gbps, "status": "ok"})
        except Exception as exc:
            results.append(
                {
                    "block": block,
                    "label": f"{block}\n(failed)",
                    "gbps": 0.0,
                    "status": f"{type(exc).__name__}: {exc}",
                }
            )

    if save_path is not None or show:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        labels = [r["label"] for r in results]
        values = [r["gbps"] for r in results]
        colors = ["#f59e0b", "#38bdf8", "#f43f5e"][: len(results)]
        bars = ax.bar(labels, values, color=colors, width=0.52)
        for bar, r in zip(bars, results):
            text = f"{r['gbps']:.0f} GB/s" if r["status"] == "ok" else "compile/spill\nfailed"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.025,
                text,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_ylabel("Effective Bandwidth (GB/s)")
        ax.set_xlabel("BLOCK_SIZE")
        ax.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 100)
        ax.set_title(f"BLOCK_SIZE Goldilocks Experiment (n = 2^24 FP32)\n{gpu['name']}")
        ax.grid(True, axis="y")
        fig.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    return {"n": n, "results": results}


if __name__ == "__main__":
    print(f"Mask check (n=1000): max_diff = {verify_vector_add():.1e}")
    print("Autotune:", run_autotune_demo())
    res = benchmark_vector_add(PLOTS_DIR / "vector_add_benchmark.png")
    print(f"Peak bandwidth — Triton: {res['peak_triton_gbps']:.1f} GB/s, PyTorch: {res['peak_torch_gbps']:.1f} GB/s")
    bs = run_block_size_experiment(PLOTS_DIR / "vector_add_block_size.png")
    print("BLOCK_SIZE results:", bs["results"])
