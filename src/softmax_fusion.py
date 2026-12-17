"""Kernel fusion demo: fused row softmax in OpenAI Triton.

Fused softmax (controlling when to write to DRAM):
  - Eager PyTorch (max, sub, exp, sum, div) writes intermediate tensors to DRAM between ops.
  - torch.softmax is already a single fused CUDA kernel.
  - Fused Triton loads each row once into SRAM, runs max/exp/sum/div in FP32 registers,
    and writes the final output once with a single tl.store().
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

from src.utils import PLOTS_DIR, apply_plot_style, get_device, get_gpu_info


# ---------------------------------------------------------------------------
# Fused Row Softmax
# ---------------------------------------------------------------------------

@triton.jit
def softmax_kernel(
    x_ptr,
    out_ptr,
    stride_xr,
    stride_or,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused row-wise softmax: 1 DRAM load, FP32 SRAM math, 1 DRAM store."""
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    row = tl.load(x_ptr + row_idx * stride_xr + col_offsets, mask=mask, other=-float("inf")).to(tl.float32)
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    out = numerator / tl.sum(numerator, axis=0)

    tl.store(out_ptr + row_idx * stride_or + col_offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Host wrapper for fused row-wise softmax."""
    assert x.ndim == 2
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4 if BLOCK_SIZE < 2048 else (8 if BLOCK_SIZE < 8192 else 16)
    out = torch.empty_like(x)
    softmax_kernel[(n_rows,)](
        x, out, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps
    )
    return out


def naive_pytorch_softmax(x: torch.Tensor) -> torch.Tensor:
    """Unfused eager PyTorch softmax (separate DRAM read/write per op)."""
    x_max = x.max(dim=-1, keepdim=True).values
    z = x - x_max
    num = torch.exp(z)
    denom = num.sum(dim=-1, keepdim=True)
    return num / denom


def verify_softmax() -> dict[str, float]:
    """Verify Triton softmax on ragged width (n_cols=1000) and large values in FP16/FP32."""
    device = get_device()
    torch.manual_seed(0)
    diffs = {}
    for dtype_name, dtype, tol in [("fp32", torch.float32, 1e-6), ("fp16", torch.float16, 1e-3)]:
        x = torch.randn((128, 1000), device=device, dtype=dtype) * 20.0
        ref = torch.softmax(x, dim=-1)
        out = triton_softmax(x)
        max_diff = float(torch.max(torch.abs(ref - out)).item())
        assert max_diff < tol, f"Softmax mismatch ({dtype_name}): max_diff={max_diff}"
        diffs[dtype_name] = max_diff
    return diffs


def count_cuda_kernels(fn) -> tuple[int, list[str]]:
    """Run ``fn`` once under torch.profiler; return (#CUDA kernels launched, kernel names in launch order)."""
    from torch.profiler import ProfilerActivity, profile

    fn()  # warm up (lazy init / autotune / compile outside the profile)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = [
        e for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    events.sort(key=lambda e: e.time_range.start)
    # Keep only real kernels (drop memcpy / memset records).
    names = [e.name for e in events if not e.name.startswith(("Memcpy", "Memset"))]
    return len(names), names


def benchmark_softmax_manual_vs_builtin(
    save_path: Path | None = None,
    n_rows: int = 4096,
    cols: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384),
    show: bool = False,
) -> dict:
    """Hand-written 5-op PyTorch softmax vs torch.softmax (FP16): time and CUDA kernel count."""
    device = get_device()
    gpu = get_gpu_info()
    manual_ms, builtin_ms = [], []
    manual_kernels, builtin_kernels = [], []
    manual_names, builtin_names = [], []

    for n_cols in cols:
        x = torch.randn((n_rows, n_cols), device=device, dtype=torch.float16)
        manual = lambda: naive_pytorch_softmax(x)
        builtin = lambda: torch.softmax(x, dim=-1)

        manual_ms.append(triton.testing.do_bench(manual))
        builtin_ms.append(triton.testing.do_bench(builtin))
        k, names = count_cuda_kernels(manual)
        manual_kernels.append(k)
        manual_names.append(names)
        k, names = count_cuda_kernels(builtin)
        builtin_kernels.append(k)
        builtin_names.append(names)

    speedup = [m / b for m, b in zip(manual_ms, builtin_ms)]

    if save_path is not None or show:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        k_man = sorted(set(manual_kernels))
        k_bi = sorted(set(builtin_kernels))
        man_lbl = f"Hand-written PyTorch ({'/'.join(map(str, k_man))} CUDA kernels per call)"
        bi_lbl = f"torch.softmax ({'/'.join(map(str, k_bi))} CUDA kernel per call)"
        ax.plot(cols, manual_ms, marker="s", lw=2.5, ls="--", color="#f43f5e", label=man_lbl)
        ax.plot(cols, builtin_ms, marker="^", lw=2.5, color="#34d399", label=bi_lbl)
        for c, m, b, s in zip(cols, manual_ms, builtin_ms, speedup):
            ax.annotate(f"{s:.1f}x", (c, m), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=10, fontweight="bold", color="#fda4af")
        ax.set_xscale("log", base=2)
        ax.set_xticks(cols)
        ax.set_xticklabels([str(c) for c in cols])
        ax.set_xlabel(f"Row Width N (FP16 elements, M = {n_rows} rows)")
        ax.set_ylabel("Time per call (ms, lower is better)")
        ax.set_ylim(0, max(manual_ms) * 1.15)
        ax.set_title(f"Softmax: 5 Separate Ops vs. One Fused Kernel\n{gpu['name']}")
        ax.grid(True, which="both")
        ax.legend(loc="upper left")
        fig.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    return {
        "n_rows": n_rows,
        "cols": list(cols),
        "manual_ms": manual_ms,
        "builtin_ms": builtin_ms,
        "speedup": speedup,
        "manual_kernels": manual_kernels,
        "builtin_kernels": builtin_kernels,
        "manual_kernel_names": manual_names,
        "builtin_kernel_names": builtin_names,
    }



def benchmark_softmax(
    save_path: Path | None = None,
    n_rows: int = 4096,
    cols: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384),
    show: bool = False,
) -> dict:
    """Benchmark Fused Triton Softmax vs Eager PyTorch and torch.softmax (FP16)."""
    device = get_device()
    gpu = get_gpu_info()
    triton_gbps, eager_gbps, torch_gbps = [], [], []

    for n_cols in cols:
        x = torch.randn((n_rows, n_cols), device=device, dtype=torch.float16)
        moved_bytes = 2 * x.numel() * x.element_size()  # ideal 1 read + 1 write

        _ = triton_softmax(x)
        torch.cuda.synchronize()

        ms_eager = triton.testing.do_bench(lambda: naive_pytorch_softmax(x))
        ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
        ms_triton = triton.testing.do_bench(lambda: triton_softmax(x))

        eager_gbps.append(moved_bytes * 1e-9 / (ms_eager * 1e-3))
        torch_gbps.append(moved_bytes * 1e-9 / (ms_torch * 1e-3))
        triton_gbps.append(moved_bytes * 1e-9 / (ms_triton * 1e-3))

    if save_path is not None or show:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        ax.plot(cols, triton_gbps, marker="o", lw=2.5, color="#38bdf8", label="Fused Triton Softmax")
        ax.plot(cols, torch_gbps, marker="^", lw=2.2, ls="-.", color="#34d399", label="PyTorch torch.softmax")
        ax.plot(cols, eager_gbps, marker="s", lw=2.2, ls="--", color="#f43f5e", label="Naive Eager PyTorch (5 ops)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(cols)
        ax.set_xticklabels([str(c) for c in cols])
        ax.set_xlabel("Row Width N (FP16 elements, M = 4096 rows)")
        ax.set_ylabel("Effective Bandwidth (GB/s)")
        ax.set_title(f"Fused Softmax Bandwidth: Controlling DRAM Writes\n{gpu['name']}")
        ax.grid(True, which="both")
        ax.legend(loc="lower right")
        fig.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    speedups = [t / e for t, e in zip(triton_gbps, eager_gbps)]
    return {
        "n_rows": n_rows,
        "cols": list(cols),
        "triton_gbps": triton_gbps,
        "torch_gbps": torch_gbps,
        "eager_gbps": eager_gbps,
        "peak_triton_gbps": max(triton_gbps),
        "peak_torch_gbps": max(torch_gbps),
        "peak_eager_gbps": max(eager_gbps),
        "max_speedup_vs_eager": max(speedups),
    }


if __name__ == "__main__":
    print("Softmax verification:", verify_softmax())
    mb = benchmark_softmax_manual_vs_builtin(PLOTS_DIR / "softmax_manual_vs_builtin.png")
    for c, mm, bm, mk, bk in zip(mb["cols"], mb["manual_ms"], mb["builtin_ms"], mb["manual_kernels"], mb["builtin_kernels"]):
        print(f"N={c:5d}: manual={mm:.3f} ms ({mk} kernels) | torch.softmax={bm:.3f} ms ({bk} kernel) | {mm/bm:.1f}x")
    sm_res = benchmark_softmax(PLOTS_DIR / "softmax_benchmark.png")
    for c, tr, tc, eg in zip(sm_res["cols"], sm_res["triton_gbps"], sm_res["torch_gbps"], sm_res["eager_gbps"]):
        print(f"N={c:5d}: Triton={tr:6.1f} GB/s | torch.softmax={tc:6.1f} GB/s | Naive Eager={eg:6.1f} GB/s ({tr/eg:.2f}x vs eager)")
