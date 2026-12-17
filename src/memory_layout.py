"""Demo 2B: Memory Storage Layout, Strides, and Warp Coalescing in OpenAI Triton.

Demonstrates how 2D tensors map onto flat 1D GPU DRAM via strides:
  1. Contiguous row-major loads (stride_col == 1) coalesce into wide cache-line transactions.
  2. Column-strided loads on a zero-copy transpose (x.T, stride_col == n_rows) break coalescing.
  3. 2D SRAM tiling (tiled_transpose_scale_kernel) loads contiguously, transposes in registers
     with tl.trans(), and stores contiguously — recovering near-peak DRAM bandwidth.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

from src.utils import PLOTS_DIR, apply_plot_style, get_device, get_gpu_info


@triton.jit
def scale_2d_kernel(
    x_ptr,
    y_ptr,
    n_rows,
    n_cols,
    stride_row,
    stride_col,
    scale,
    BLOCK_SIZE: tl.constexpr,
):
    """Scale a 2D matrix by processing 1D chunks along each output row."""
    col_block = tl.program_id(0)
    row = tl.program_id(1)
    cols = col_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x_offs = row * stride_row + cols * stride_col
    x = tl.load(x_ptr + x_offs, mask=mask)
    tl.store(y_ptr + row * n_cols + cols, x * scale, mask=mask)


@triton.jit
def tiled_transpose_scale_kernel(
    x_src_ptr,  # Underlying contiguous [n_cols, n_rows] matrix
    y_ptr,      # Output contiguous [n_rows, n_cols] matrix
    n_rows,
    n_cols,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Coalesced 2D tiled transpose+scale: load row-wise, tl.trans() in SRAM, store row-wise."""
    pid_m = tl.program_id(0)  # tile index along output rows (x_src cols)
    pid_n = tl.program_id(1)  # tile index along output cols (x_src rows)

    src_r = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    src_c = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    src_mask = (src_r[:, None] < n_cols) & (src_c[None, :] < n_rows)
    tile = tl.load(x_src_ptr + src_r[:, None] * n_rows + src_c[None, :], mask=src_mask)

    out_tile = tl.trans(tile) * scale

    dst_r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    dst_c = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    dst_mask = (dst_r[:, None] < n_rows) & (dst_c[None, :] < n_cols)
    tl.store(y_ptr + dst_r[:, None] * n_cols + dst_c[None, :], out_tile, mask=dst_mask)


def scale_2d_triton(x: torch.Tensor, scale: float = 2.0, block_size: int = 1024) -> torch.Tensor:
    """Launch wrapper for scale_2d_kernel (supports arbitrary 2D strides)."""
    assert x.ndim == 2
    n_rows, n_cols = x.shape
    y = torch.empty((n_rows, n_cols), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(n_cols, block_size), n_rows)
    scale_2d_kernel[grid](
        x, y, n_rows, n_cols, x.stride(0), x.stride(1), scale, BLOCK_SIZE=block_size
    )
    return y


def tiled_transpose_scale_triton(
    x_src: torch.Tensor, scale: float = 2.0, block_m: int = 32, block_n: int = 32
) -> torch.Tensor:
    """Transpose and scale a contiguous [n_cols, n_rows] tensor using coalesced 2D SRAM tiles."""
    assert x_src.ndim == 2 and x_src.is_contiguous()
    n_cols, n_rows = x_src.shape
    y = torch.empty((n_rows, n_cols), device=x_src.device, dtype=x_src.dtype)
    grid = (triton.cdiv(n_rows, block_m), triton.cdiv(n_cols, block_n))
    tiled_transpose_scale_kernel[grid](
        x_src, y, n_rows, n_cols, scale, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=4
    )
    return y


def verify_memory_layout(rows: int = 1000, cols: int = 1234) -> dict[str, float]:
    """Verify contiguous, strided .T, and 2D tiled transpose+scale on a ragged 2D shape."""
    device = get_device()
    torch.manual_seed(0)
    scale = 1.5

    x_contig = torch.randn((rows, cols), device=device, dtype=torch.float32)
    ref_contig = x_contig * scale
    out_contig = scale_2d_triton(x_contig, scale=scale)
    diff_contig = float(torch.max(torch.abs(out_contig - ref_contig)).item())
    assert torch.allclose(out_contig, ref_contig), f"Contiguous mismatch: {diff_contig}"

    x_src = torch.randn((cols, rows), device=device, dtype=torch.float32)
    x_t = x_src.t()  # zero-copy view of shape (rows, cols) with stride=(1, rows)
    ref_t = x_t * scale

    out_strided = scale_2d_triton(x_t, scale=scale)
    diff_strided = float(torch.max(torch.abs(out_strided - ref_t)).item())
    assert torch.allclose(out_strided, ref_t), f"Strided .T mismatch: {diff_strided}"

    out_tiled = tiled_transpose_scale_triton(x_src, scale=scale)
    diff_tiled = float(torch.max(torch.abs(out_tiled - ref_t)).item())
    assert torch.allclose(out_tiled, ref_t), f"Tiled transpose mismatch: {diff_tiled}"

    return {
        "contiguous_diff": diff_contig,
        "strided_t_diff": diff_strided,
        "tiled_t_diff": diff_tiled,
    }


def benchmark_memory_layout(
    save_path: Path | None = None,
    n: int = 16384,
    show: bool = False,
) -> dict:
    """Benchmark effective DRAM bandwidth for contiguous vs strided .T vs 2D tiled .T."""
    device = get_device()
    gpu = get_gpu_info()
    torch.manual_seed(0)

    x_contig = torch.randn((n, n), device=device, dtype=torch.float32)
    x_src = torch.randn((n, n), device=device, dtype=torch.float32)
    x_t = x_src.t()
    moved_bytes = 2 * x_contig.numel() * x_contig.element_size()  # 1 read + 1 write

    variants = [
        ("Row-major contiguous\n(stride_col = 1)", lambda: scale_2d_triton(x_contig)),
        (f"Zero-copy .T strided\n(stride_col = {n})", lambda: scale_2d_triton(x_t)),
        ("2D tiled .T in SRAM\n(tl.trans, coalesced)", lambda: tiled_transpose_scale_triton(x_src)),
    ]

    results = []
    for label, fn in variants:
        _ = fn()
        torch.cuda.synchronize()
        ms = triton.testing.do_bench(fn)
        gbps = moved_bytes * 1e-9 / (ms * 1e-3)
        results.append({"label": label, "ms": ms, "gbps": gbps})

    base_gbps = results[0]["gbps"]
    for r in results:
        r["rel"] = r["gbps"] / base_gbps

    if save_path is not None or show:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8.4, 4.3))
        labels = [r["label"] for r in results]
        vals = [r["gbps"] for r in results]
        colors = ["#34d399", "#f43f5e", "#38bdf8"]
        bars = ax.bar(labels, vals, color=colors, width=0.5)
        for bar, r in zip(bars, results):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.025,
                f"{r['gbps']:.0f} GB/s\n({r['rel']:.2f}×)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_ylabel("Effective Bandwidth (GB/s)")
        ax.set_ylim(0, max(vals) * 1.22)
        ax.set_title(f"Memory Storage Layout & Coalescing ({n}×{n} FP32)\n{gpu['name']}")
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
    print("Memory layout verification:", verify_memory_layout())
    res = benchmark_memory_layout(PLOTS_DIR / "memory_layout_benchmark.png")
    for r in res["results"]:
        lbl = r["label"].replace("\n", " ")
        print(f"{lbl:45s}  {r['ms']:6.3f} ms  {r['gbps']:6.1f} GB/s  ({r['rel']:.2f}x)")
