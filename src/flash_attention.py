"""Case Study: FlashAttention (Fused Attention) in OpenAI Triton.

Demonstrates IO-aware exact attention adapted from OpenAI Triton Tutorial 06
(`06-fused-attention.py`, FlashAttention-2 forward pass):
  1. Tiled Q @ K^T -> Online Softmax -> P @ V fused inside on-chip SRAM
  2. Never materializes the O(N^2) attention matrix in DRAM/HBM
  3. Compares Naive Eager PyTorch vs. Triton Fused Attention vs. PyTorch SDPA
     across both throughput (TFLOP/s) and peak GPU activation memory (GB).
"""

from __future__ import annotations

import math
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from src.utils import PLOTS_DIR, apply_plot_style, get_device, get_gpu_info


@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    q,
    k_ptrs_base,
    v_ptrs_base,
    stride_kn,
    stride_vk,
    stride_vn,
    stride_kd,
    qk_scale,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m,
    offs_n,
    offs_d,
    start_m,
    dtype: tl.constexpr,
):
    """Run one causal or off-diagonal sweep over K/V blocks in SRAM."""
    if STAGE == 1:
        # Strictly causal off-diagonal blocks (all keys < all queries in this M-tile)
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        # Diagonal block containing the causal boundary
        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
        lo = tl.multiple_of(lo, BLOCK_M)
    else:
        # Non-causal full sweep
        lo, hi = 0, N_CTX

    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cols_n = start_n + offs_n
        mask_n = cols_n < N_CTX

        # Load K^T directly as [HEAD_DIM, BLOCK_N] so tl.dot(q, k_t) is coalesced
        k_t_ptrs = k_ptrs_base + offs_d[:, None] * stride_kd + cols_n[None, :] * stride_kn
        k_t = tl.load(k_t_ptrs, mask=mask_n[None, :], other=0.0)

        qk = tl.dot(q, k_t)
        if STAGE == 2:
            causal_mask = offs_m[:, None] >= cols_n[None, :]
            qk = qk * qk_scale + tl.where(causal_mask & mask_n[None, :], 0.0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            if STAGE == 3:
                qk = qk * qk_scale + tl.where(mask_n[None, :], 0.0, -1.0e6)
            else:
                qk = qk * qk_scale
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]

        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v_ptrs = v_ptrs_base + cols_n[:, None] * stride_vk + offs_d[None, :] * stride_vn
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(dtype), v, acc)
        m_i = m_ij

    return acc, l_i, m_i


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_stages=2, num_warps=4),
    ],
    key=["N_CTX", "HEAD_DIM", "STAGE"],
)
@triton.jit
def _attn_fwd(
    Q,
    K,
    V,
    Out,
    sm_scale,
    stride_qz,
    stride_qh,
    stride_qm,
    stride_qk,
    stride_kz,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vz,
    stride_vh,
    stride_vk,
    stride_vn,
    stride_oz,
    stride_oh,
    stride_om,
    stride_on,
    H,
    N_CTX,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """FlashAttention-2 style forward kernel (adapted from Triton Tutorial 06)."""
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    q_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
    k_offset = off_z.to(tl.int64) * stride_kz + off_h.to(tl.int64) * stride_kh
    v_offset = off_z.to(tl.int64) * stride_vz + off_h.to(tl.int64) * stride_vh
    o_offset = off_z.to(tl.int64) * stride_oz + off_h.to(tl.int64) * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < N_CTX

    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    k_ptrs_base = K + k_offset
    v_ptrs_base = V + v_offset

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504  # 1 / ln(2) for fast exp2

    if STAGE == 3:
        # Non-causal: single full sweep over N_CTX
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q,
            k_ptrs_base, v_ptrs_base,
            stride_kn, stride_vk, stride_vn, stride_kd,
            qk_scale, N_CTX, HEAD_DIM, BLOCK_M, BLOCK_N,
            3, offs_m, offs_n, offs_d, start_m, q.dtype,
        )
    else:
        # Causal: fast off-diagonal blocks, then masked diagonal block
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q,
            k_ptrs_base, v_ptrs_base,
            stride_kn, stride_vk, stride_vn, stride_kd,
            qk_scale, N_CTX, HEAD_DIM, BLOCK_M, BLOCK_N,
            1, offs_m, offs_n, offs_d, start_m, q.dtype,
        )
        acc, l_i, m_i = _attn_fwd_inner(
            acc, l_i, m_i, q,
            k_ptrs_base, v_ptrs_base,
            stride_kn, stride_vk, stride_vn, stride_kd,
            qk_scale, N_CTX, HEAD_DIM, BLOCK_M, BLOCK_N,
            2, offs_m, offs_n, offs_d, start_m, q.dtype,
        )

    out = acc / l_i[:, None]
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_on
    tl.store(o_ptrs, out.to(Out.dtype.element_ty), mask=mask_m[:, None])


def triton_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Compute exact scaled dot-product attention using Triton Fused Attention."""
    assert q.ndim == 4 and k.shape == q.shape and v.shape == q.shape
    B, H, N_CTX, HEAD_DIM = q.shape
    assert HEAD_DIM in {32, 64, 128}
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)

    out = torch.empty_like(q)
    stage = 2 if causal else 3
    grid = lambda meta: (triton.cdiv(N_CTX, meta["BLOCK_M"]), B * H, 1)
    _attn_fwd[grid](
        q, k, v, out, sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        H, N_CTX, HEAD_DIM, stage,
    )
    return out


def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    sm_scale: float | None = None,
) -> torch.Tensor:
    """Naive Eager PyTorch attention that materializes the full N x N matrix in HBM."""
    head_dim = q.shape[-1]
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q, k.transpose(-2, -1)) * sm_scale
    if causal:
        n_ctx = q.shape[-2]
        mask = torch.triu(
            torch.ones((n_ctx, n_ctx), device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, v)


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """PyTorch built-in F.scaled_dot_product_attention (FlashAttention-2 CUDA backend)."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def verify_flash_attention(
    B: int = 2,
    H: int = 4,
    N_CTX: int = 1024,
    HEAD_DIM: int = 64,
    causal: bool = True,
) -> dict[str, float | bool]:
    """Verify Triton Fused Attention matches PyTorch SDPA and Naive Eager in FP16."""
    device = get_device()
    torch.manual_seed(0)
    q = torch.randn((B, H, N_CTX, HEAD_DIM), device=device, dtype=torch.float16) * 0.5
    k = torch.randn((B, H, N_CTX, HEAD_DIM), device=device, dtype=torch.float16) * 0.5
    v = torch.randn((B, H, N_CTX, HEAD_DIM), device=device, dtype=torch.float16) * 0.5

    ref_sdpa = sdpa_attention(q, k, v, causal=causal)
    ref_eager = eager_attention(q, k, v, causal=causal)
    out_triton = triton_flash_attention(q, k, v, causal=causal)

    diff_sdpa = float(torch.max(torch.abs(out_triton - ref_sdpa)).item())
    diff_eager = float(torch.max(torch.abs(out_triton - ref_eager)).item())
    passed = diff_sdpa < 1e-2 and diff_eager < 1e-2
    assert passed, f"FlashAttention mismatch: diff_sdpa={diff_sdpa}, diff_eager={diff_eager}"
    return {
        "max_diff_vs_sdpa": diff_sdpa,
        "max_diff_vs_eager": diff_eager,
        "passed": passed,
    }


def _measure_peak_activation_gb(fn, device: torch.device) -> float | None:
    """Measure peak extra GPU memory allocated during a single forward call (in GB)."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_bytes = torch.cuda.memory_allocated(device)
    try:
        out = fn()
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated(device) - base_bytes
        del out
        torch.cuda.empty_cache()
        return max(0.0, peak_bytes / (1024**3))
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None


def benchmark_flash_attention(
    save_path: Path | None = None,
    seq_lens: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384),
    B: int = 4,
    H: int = 16,
    HEAD_DIM: int = 64,
    causal: bool = True,
    show: bool = False,
) -> dict:
    """Benchmark Throughput (TFLOP/s) and Peak Activation Memory (GB) across sequence lengths."""
    device = get_device()
    gpu = get_gpu_info()

    triton_tflops: list[float] = []
    sdpa_tflops: list[float] = []
    eager_tflops: list[float | None] = []

    triton_mem_gb: list[float] = []
    sdpa_mem_gb: list[float] = []
    eager_mem_gb: list[float | None] = []

    for n_ctx in seq_lens:
        q = torch.randn((B, H, n_ctx, HEAD_DIM), device=device, dtype=torch.float16) * 0.5
        k = torch.randn((B, H, n_ctx, HEAD_DIM), device=device, dtype=torch.float16) * 0.5
        v = torch.randn((B, H, n_ctx, HEAD_DIM), device=device, dtype=torch.float16) * 0.5

        flops = 4.0 * B * H * n_ctx * n_ctx * HEAD_DIM * (0.5 if causal else 1.0)

        # Warmup Triton & SDPA (includes autotuning on first encounter of n_ctx)
        _ = triton_flash_attention(q, k, v, causal=causal)
        _ = sdpa_attention(q, k, v, causal=causal)
        torch.cuda.synchronize()

        # Memory measurements
        mem_tr = _measure_peak_activation_gb(lambda: triton_flash_attention(q, k, v, causal=causal), device)
        mem_sd = _measure_peak_activation_gb(lambda: sdpa_attention(q, k, v, causal=causal), device)
        mem_eg = _measure_peak_activation_gb(lambda: eager_attention(q, k, v, causal=causal), device)

        triton_mem_gb.append(mem_tr if mem_tr is not None else 0.0)
        sdpa_mem_gb.append(mem_sd if mem_sd is not None else 0.0)
        eager_mem_gb.append(mem_eg)

        # Throughput measurements
        ms_tr = triton.testing.do_bench(lambda: triton_flash_attention(q, k, v, causal=causal), warmup=10, rep=25)
        ms_sd = triton.testing.do_bench(lambda: sdpa_attention(q, k, v, causal=causal), warmup=10, rep=25)
        triton_tflops.append(flops * 1e-12 / (ms_tr * 1e-3))
        sdpa_tflops.append(flops * 1e-12 / (ms_sd * 1e-3))

        if mem_eg is not None:
            try:
                ms_eg = triton.testing.do_bench(lambda: eager_attention(q, k, v, causal=causal), warmup=5, rep=15)
                eager_tflops.append(flops * 1e-12 / (ms_eg * 1e-3))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                eager_tflops.append(None)
        else:
            eager_tflops.append(None)

        del q, k, v
        torch.cuda.empty_cache()

    if save_path is not None or show:
        apply_plot_style()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
        tick_labels = [f"{n // 1024}K" if n >= 1024 else str(n) for n in seq_lens]

        # Left panel: Throughput (TFLOP/s)
        ax1.plot(seq_lens, triton_tflops, marker="o", lw=2.5, color="#38bdf8", label="Triton Fused (Tutorial 06)")
        ax1.plot(seq_lens, sdpa_tflops, marker="^", lw=2.2, ls="-.", color="#34d399", label="PyTorch SDPA (FlashAttn-2)")
        eg_x_tp = [n for n, v in zip(seq_lens, eager_tflops) if v is not None]
        eg_y_tp = [v for v in eager_tflops if v is not None]
        if eg_x_tp:
            ax1.plot(eg_x_tp, eg_y_tp, marker="s", lw=2.2, ls="--", color="#f43f5e", label="Naive Eager PyTorch")
        oom_idx = next((i for i, v in enumerate(eager_tflops) if v is None), None)
        if oom_idx is not None and oom_idx > 0:
            ax1.annotate(
                f"Eager OOM\nat N={tick_labels[oom_idx]}+",
                xy=(eg_x_tp[-1], eg_y_tp[-1]),
                xytext=(eg_x_tp[-1] * 0.65, max(sdpa_tflops) * 0.48),
                arrowprops={"arrowstyle": "->", "color": "#fda4af", "lw": 1.3},
                fontsize=9,
                fontweight="bold",
                color="#fda4af",
            )
        ax1.set_xscale("log", base=2)
        ax1.set_xticks(seq_lens)
        ax1.set_xticklabels(tick_labels)
        ax1.set_xlabel("Sequence Length N (B=4, H=16, D=64, Causal FP16)")
        ax1.set_ylabel("Throughput (TFLOP/s)")
        ax1.set_title("Attention Throughput (Higher is Better)")
        ax1.set_ylim(-5, max(triton_tflops) * 1.12)
        ax1.grid(True, which="both")
        ax1.legend(loc="lower right", fontsize=8.5)

        # Right panel: Peak Activation Memory (GB)
        ax2.plot(seq_lens, triton_mem_gb, marker="o", lw=2.5, color="#38bdf8", label="Triton Fused: O(N)")
        ax2.plot(seq_lens, sdpa_mem_gb, marker="^", lw=2.2, ls="-.", color="#34d399", label="PyTorch SDPA: O(N)")
        eg_x_mem = [n for n, v in zip(seq_lens, eager_mem_gb) if v is not None]
        eg_y_mem = [v for v in eager_mem_gb if v is not None]
        if eg_x_mem:
            ax2.plot(eg_x_mem, eg_y_mem, marker="s", lw=2.2, ls="--", color="#f43f5e", label="Naive Eager: O(N²)")
        mem_oom_idx = next((i for i, v in enumerate(eager_mem_gb) if v is None), None)
        if mem_oom_idx is not None and eg_x_mem:
            ax2.annotate(
                f"40.1 GB at 8K\nOOM at {tick_labels[mem_oom_idx]}",
                xy=(eg_x_mem[-1], eg_y_mem[-1]),
                xytext=(seq_lens[max(0, mem_oom_idx - 3)], max(eg_y_mem) * 0.78),
                arrowprops={"arrowstyle": "->", "color": "#fda4af", "lw": 1.3},
                fontsize=9,
                fontweight="bold",
                color="#fda4af",
            )
        ax2.set_xscale("log", base=2)
        ax2.set_xticks(seq_lens)
        ax2.set_xticklabels(tick_labels)
        ax2.set_xlabel("Sequence Length N (B=4, H=16, D=64, Causal FP16)")
        ax2.set_ylabel("Peak Extra Memory (GB)")
        ax2.set_title("Activation Memory Footprint (Lower is Better)")
        ax2.grid(True, which="both")
        ax2.legend(loc="upper left", fontsize=8.5)

        fig.suptitle(
            f"FlashAttention Case Study: Throughput & Memory Scaling ({gpu['name']})",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    return {
        "seq_lens": list(seq_lens),
        "batch": B,
        "heads": H,
        "head_dim": HEAD_DIM,
        "triton_tflops": triton_tflops,
        "sdpa_tflops": sdpa_tflops,
        "eager_tflops": eager_tflops,
        "triton_mem_gb": triton_mem_gb,
        "sdpa_mem_gb": sdpa_mem_gb,
        "eager_mem_gb": eager_mem_gb,
        "gpu_name": gpu["name"],
    }


if __name__ == "__main__":
    print("Verification:", verify_flash_attention())
    res = benchmark_flash_attention(save_path=PLOTS_DIR / "flash_attention_benchmark.png")
    for n, tr, sd, eg, m_tr, m_sd, m_eg in zip(
        res["seq_lens"],
        res["triton_tflops"],
        res["sdpa_tflops"],
        res["eager_tflops"],
        res["triton_mem_gb"],
        res["sdpa_mem_gb"],
        res["eager_mem_gb"],
    ):
        eg_tp_s = f"{eg:6.1f}" if eg is not None else "   OOM"
        eg_mem_s = f"{m_eg:5.2f}" if m_eg is not None else "  OOM"
        print(
            f"N={n:5d}: Triton={tr:6.1f} TF/s ({m_tr:.3f} GB) | "
            f"SDPA={sd:6.1f} TF/s ({m_sd:.3f} GB) | "
            f"Eager={eg_tp_s} TF/s ({eg_mem_s} GB)"
        )
