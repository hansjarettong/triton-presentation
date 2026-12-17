"""Case study: a tiled FP16 matmul in OpenAI Triton.

One kernel, three ideas from the talk:
  1. 2D output tiling: each program computes one BLOCK_M x BLOCK_N tile of C.
  2. A K-loop: stream BLOCK_K-wide slices of A and B through SRAM and accumulate
     tl.dot(a, b) into an FP32 register tile (Tensor Cores).
  3. Strides are passed in, loads/stores are masked, so any shape / layout works.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import torch
import triton
import triton.language as tl

from src.utils import PLOTS_DIR, apply_plot_style, get_device, get_gpu_info


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_stages=4, num_warps=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # which row-tile of C
    pid_n = tl.program_id(1)  # which column-tile of C
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak  # [BLOCK_M, BLOCK_K]
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn  # [BLOCK_K, BLOCK_N]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)  # FP32 accumulator in registers
    for k in range(0, tl.cdiv(K, BLOCK_K)):  # walk along K
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)  # Tensor Core MMA: acc += a @ b
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """C = A @ B for FP16 matrices using the tiled Triton kernel."""
    assert a.shape[1] == b.shape[0] and a.dtype == b.dtype == torch.float16
    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
    )
    return c


def verify_matmul(shapes: tuple[tuple[int, int, int], ...] = ((512, 512, 512), (500, 777, 613))) -> dict:
    """Verify Triton matmul against PyTorch (cuBLAS) on a square and a ragged (non-multiple-of-block) shape."""
    device = get_device()
    torch.manual_seed(0)
    diffs = {}
    for M, K, N in shapes:
        a = torch.randn((M, K), device=device, dtype=torch.float16) * 0.1
        b = torch.randn((K, N), device=device, dtype=torch.float16) * 0.1
        ref = torch.matmul(a, b)
        out = triton_matmul(a, b)
        max_diff = float(torch.max(torch.abs(ref - out)).item())
        assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2), (
            f"Matmul mismatch for {(M, K, N)}: max_diff={max_diff}"
        )
        diffs[f"{M}x{K}x{N}"] = max_diff
    return diffs


def benchmark_matmul(
    save_path: Path | None = None,
    sizes: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384),
    show: bool = False,
) -> dict:
    """Benchmark Triton vs PyTorch (cuBLAS) FP16 square matmul; returns TFLOP/s per size."""
    device = get_device()
    gpu = get_gpu_info()
    triton_tflops, torch_tflops = [], []

    for n in sizes:
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        flops = 2.0 * n * n * n

        _ = triton_matmul(a, b)  # triggers autotuning for this (M, N, K)
        torch.cuda.synchronize()

        ms_torch = triton.testing.do_bench(lambda: torch.matmul(a, b), warmup=15, rep=40)
        ms_triton = triton.testing.do_bench(lambda: triton_matmul(a, b), warmup=15, rep=40)

        torch_tflops.append(flops * 1e-12 / (ms_torch * 1e-3))
        triton_tflops.append(flops * 1e-12 / (ms_triton * 1e-3))
        del a, b
        torch.cuda.empty_cache()

    if save_path is not None or show:
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8.6, 4.4))
        ax.plot(sizes, triton_tflops, marker="o", lw=2.5, color="#38bdf8", label="Triton (tiled K-loop + tl.dot)")
        ax.plot(sizes, torch_tflops, marker="s", lw=2.2, ls="--", color="#34d399", label="PyTorch / cuBLAS")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(s) for s in sizes])
        ax.set_xlabel("Square Matrix Dimension M = N = K")
        ax.set_ylabel("Throughput (TFLOP/s)")
        ax.set_ylim(0, max(triton_tflops + torch_tflops) * 1.12)
        ax.set_title(f"FP16 Matmul: Triton vs. cuBLAS\n{gpu['name']}")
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
        "sizes": list(sizes),
        "triton_tflops": triton_tflops,
        "torch_tflops": torch_tflops,
        "ratio": [t / c for t, c in zip(triton_tflops, torch_tflops)],
        "peak_triton_tflops": max(triton_tflops),
        "peak_torch_tflops": max(torch_tflops),
    }


if __name__ == "__main__":
    print("Matmul verification:", verify_matmul())
    res = benchmark_matmul(PLOTS_DIR / "matmul_triton_vs_torch.png")
    for s, tr, tc in zip(res["sizes"], res["triton_tflops"], res["torch_tflops"]):
        print(f"N={s:5d}: Triton={tr:6.1f} | cuBLAS={tc:6.1f} TFLOP/s ({tr / tc:.0%})")
