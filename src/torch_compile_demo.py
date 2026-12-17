"""torch.compile demo: let Inductor write the Triton kernels for you.

Three cases, each compared eager vs ``torch.compile`` (Inductor backend, which emits Triton):
  (a) elementwise chain   relu((x + y) * scale)             2^26 FP32 elements
  (b) naive 5-op softmax  max / sub / exp / sum / div        4096 x 4096 FP16
      (also compared with our hand-written fused Triton softmax)
  (c) a small model block  x + gelu(LayerNorm(x)) * sigmoid(LayerNorm(x))   (8192, 4096) FP16
      (the memory-bound norm/activation/residual "glue" found between the matmuls of a transformer layer)
  (d) optional: a matmul-dominated MLP block (LayerNorm -> Linear -> GELU -> Linear -> + residual),
      to show that torch.compile helps memory-bound code much more than matmul-bound code.

Also exposes the Triton source Inductor generated for (a) and (b).
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import triton
from torch import nn

from src.softmax_fusion import count_cuda_kernels, naive_pytorch_softmax, triton_softmax
from src.utils import PLOTS_DIR, apply_plot_style, get_device, get_gpu_info

ELEMENTWISE_N = 2**26
SOFTMAX_SHAPE = (4096, 4096)
BLOCK_SHAPE = (8192, 4096)
SCALE = 0.5


# ---------------------------------------------------------------------------
# Functions / models under test
# ---------------------------------------------------------------------------

def elementwise_chain(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """relu((x + y) * scale): 3 eager kernels, 1 fused kernel after torch.compile."""
    return torch.relu((x + y) * SCALE)


class NormGateBlock(nn.Module):
    """Memory-bound transformer 'glue': pre-norm, gated activation and residual add (no matmul)."""

    def __init__(self, dim: int = 4096):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + torch.nn.functional.gelu(h) * torch.sigmoid(h)


class MLPBlock(nn.Module):
    """Matmul-dominated pre-norm MLP block: x + Linear2(GELU(Linear1(LayerNorm(x))))."""

    def __init__(self, dim: int = 4096, hidden: int = 4096):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sync_time(fn, *args) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*args)
    torch.cuda.synchronize()
    del out
    return time.perf_counter() - t0


def _reset_compiler() -> None:
    import torch._dynamo

    torch._dynamo.reset()


def _bench_case(eager_fn, args, extra: dict[str, callable] | None = None) -> dict:
    """Compile ``eager_fn``, time the first call (compile cost), then steady state."""
    _reset_compiler()
    compiled = torch.compile(eager_fn)
    compile_s = _sync_time(compiled, *args)  # first call = trace + Inductor codegen + Triton compile
    for _ in range(3):
        compiled(*args)  # extra warmup (autotune / cudagraph-free steady state)
    torch.testing.assert_close(compiled(*args), eager_fn(*args), rtol=2e-2, atol=2e-2)

    eager_ms = triton.testing.do_bench(lambda: eager_fn(*args))
    compiled_ms = triton.testing.do_bench(lambda: compiled(*args))
    eager_k, _ = count_cuda_kernels(lambda: eager_fn(*args))
    compiled_k, _ = count_cuda_kernels(lambda: compiled(*args))
    out = {
        "eager_ms": eager_ms,
        "compiled_ms": compiled_ms,
        "speedup": eager_ms / compiled_ms,
        "compile_seconds": compile_s,
        "eager_kernels": eager_k,
        "compiled_kernels": compiled_k,
    }
    for name, fn in (extra or {}).items():
        out[name] = triton.testing.do_bench(lambda: fn(*args))
    return out


def _warm_up_compiler(device) -> float:
    """Pay one-off import/initialisation costs (returns their seconds) so per-case compile times are representative."""
    _reset_compiler()
    t = torch.randn(1024, device=device)
    seconds = _sync_time(torch.compile(lambda a: torch.relu(a * 2.0 + 1.0)), t)
    _reset_compiler()
    return seconds


# ---------------------------------------------------------------------------
# Verification + benchmark
# ---------------------------------------------------------------------------

def verify_torch_compile() -> dict[str, float]:
    """Check that compiled outputs match eager (and that our Triton softmax matches too)."""
    device = get_device()
    torch.manual_seed(0)
    diffs = {}

    x = torch.randn(2**20, device=device)
    y = torch.randn(2**20, device=device)
    _reset_compiler()
    out = torch.compile(elementwise_chain)(x, y)
    torch.testing.assert_close(out, elementwise_chain(x, y))
    diffs["elementwise"] = float((out - elementwise_chain(x, y)).abs().max())

    s = torch.randn(512, 1000, device=device, dtype=torch.float16) * 10
    _reset_compiler()
    out = torch.compile(naive_pytorch_softmax)(s)
    torch.testing.assert_close(out, torch.softmax(s, dim=-1), rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(triton_softmax(s), torch.softmax(s, dim=-1), rtol=1e-2, atol=1e-3)
    diffs["softmax"] = float((out - torch.softmax(s, dim=-1)).abs().max())

    h = torch.randn(64, 256, device=device, dtype=torch.float16)
    for key, model in (("block", NormGateBlock(256)), ("mlp_block", MLPBlock(256, 256))):
        model = model.to(device, torch.float16).eval()
        _reset_compiler()
        with torch.no_grad():
            out = torch.compile(model)(h)
            torch.testing.assert_close(out, model(h), rtol=2e-2, atol=2e-2)
            diffs[key] = float((out - model(h)).abs().max())
    return diffs


def benchmark_torch_compile(
    save_path: Path | None = None, show: bool = False, include_mlp: bool = False
) -> dict:
    """Eager vs torch.compile on three cases (elementwise, softmax, MLP block).

    Returns (lists are ordered like ``cases``): cases, eager_ms, compiled_ms, speedup, compile_seconds,
    eager_kernels, compiled_kernels, plus ``triton_softmax_ms`` / ``triton_softmax_speedup`` for the
    hand-written Triton softmax (case b), and ``process_warmup_seconds`` (the one-off cost of the very first
    torch.compile call in the process, excluded from ``compile_seconds``). With ``include_mlp=True`` a fourth,
    matmul-dominated case is appended. Compile seconds are first-call latency; they are much smaller
    when Inductor / Triton on-disk caches are already warm (e.g. a re-run of this cell).
    """
    device = get_device()
    gpu = get_gpu_info()
    torch.manual_seed(0)
    warmup_s = _warm_up_compiler(device)

    names = ["Elementwise chain\nrelu((x+y)*s), 2²⁶ FP32", "Naive softmax\n4096×4096 FP16", "Norm + gating block\n(8192×4096) FP16"]
    results = []

    with torch.no_grad():
        x = torch.randn(ELEMENTWISE_N, device=device)
        y = torch.randn(ELEMENTWISE_N, device=device)
        results.append(_bench_case(elementwise_chain, (x, y)))
        del x, y

        s = torch.randn(SOFTMAX_SHAPE, device=device, dtype=torch.float16)
        results.append(_bench_case(naive_pytorch_softmax, (s,), extra={"triton_ms": triton_softmax}))
        torch.testing.assert_close(triton_softmax(s), naive_pytorch_softmax(s), rtol=1e-2, atol=1e-3)
        del s

        h = torch.randn(BLOCK_SHAPE, device=device, dtype=torch.float16)
        model = NormGateBlock(BLOCK_SHAPE[1]).to(device, torch.float16).eval()
        results.append(_bench_case(model, (h,)))
        if include_mlp:
            names.append("MLP block (matmul-bound)\n(8192×4096) FP16")
            model = MLPBlock(BLOCK_SHAPE[1], BLOCK_SHAPE[1]).to(device, torch.float16).eval()
            results.append(_bench_case(model, (h,)))
        del model, h
    torch.cuda.empty_cache()

    eager = [r["eager_ms"] for r in results]
    compiled = [r["compiled_ms"] for r in results]
    speedup = [r["speedup"] for r in results]
    tri_ms = results[1]["triton_ms"]

    if save_path is not None or show:
        apply_plot_style()
        fig, axes = plt.subplots(1, len(results), figsize=(3.9 * len(results), 4.4))
        for i, (ax, name, r) in enumerate(zip(axes, names, results)):
            labels = ["Eager", "torch.compile"]
            vals = [r["eager_ms"], r["compiled_ms"]]
            colors = ["#f43f5e", "#38bdf8"]
            if i == 1:
                labels.append("Hand-written\nTriton")
                vals.append(r["triton_ms"])
                colors.append("#34d399")
            bars = ax.bar(labels, vals, color=colors, width=0.62)
            top = max(vals)
            for j, (b, v) in enumerate(zip(bars, vals)):
                txt = f"{v:.2f} ms" if j == 0 else f"{v:.2f} ms\n{vals[0] / v:.2f}x"
                ax.text(b.get_x() + b.get_width() / 2, v + top * 0.02, txt, ha="center", va="bottom",
                        fontsize=9.5, fontweight="bold")
            ax.set_ylim(0, top * 1.28)
            ax.set_title(name, fontsize=11)
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(True, axis="y")
        axes[0].set_ylabel("Time per call (ms, lower is better)")
        fig.suptitle(f"Eager PyTorch vs. torch.compile (Inductor → Triton) · {gpu['name']}",
                     fontsize=13, fontweight="bold", color="#f8fafc")
        fig.tight_layout()
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path)
        if show:
            plt.show()
        plt.close(fig)

    return {
        "cases": [n.replace("\n", " ") for n in names],
        "eager_ms": eager,
        "compiled_ms": compiled,
        "speedup": speedup,
        "compile_seconds": [r["compile_seconds"] for r in results],
        "eager_kernels": [r["eager_kernels"] for r in results],
        "compiled_kernels": [r["compiled_kernels"] for r in results],
        "triton_softmax_ms": tri_ms,
        "triton_softmax_speedup": results[1]["eager_ms"] / tri_ms,
        "process_warmup_seconds": warmup_s,
    }


# ---------------------------------------------------------------------------
# Inductor-generated Triton code
# ---------------------------------------------------------------------------

def get_generated_code() -> dict[str, str]:
    """Return the full Python/Triton source Inductor generates.

    Keys: 'elementwise' (2^26 FP32), 'softmax' (4096 x 4096 FP16, looped reduction) and
    'softmax_persistent' (4096 x 1024 FP16, whole row held in one tile).
    """
    from torch._inductor.utils import run_and_get_code

    device = get_device()
    out: dict[str, str] = {}
    x = torch.randn(ELEMENTWISE_N, device=device)
    y = torch.randn(ELEMENTWISE_N, device=device)
    _reset_compiler()
    _, codes = run_and_get_code(torch.compile(elementwise_chain), x, y)
    out["elementwise"] = "\n".join(codes)
    del x, y

    s = torch.randn(*SOFTMAX_SHAPE, device=device, dtype=torch.float16)
    _reset_compiler()
    _, codes = run_and_get_code(torch.compile(naive_pytorch_softmax), s)
    out["softmax"] = "\n".join(codes)

    # Narrow rows: Inductor switches to a single-pass "persistent" reduction (whole row in one tile).
    s = torch.randn(SOFTMAX_SHAPE[0], 1024, device=device, dtype=torch.float16)
    _reset_compiler()
    _, codes = run_and_get_code(torch.compile(naive_pytorch_softmax), s)
    out["softmax_persistent"] = "\n".join(codes)
    return out


def trim_generated_code(src: str) -> str:
    """Keep only the ``@triton.jit`` kernel(s) from Inductor's generated module (drop wrapper/boilerplate)."""
    blocks = re.findall(r"(@triton\.jit\ndef triton_.*?)(?=\n\'\'\', device_str|\n\n\n|\Z)", src, flags=re.S)
    return "\n\n".join(b.rstrip() for b in blocks)


if __name__ == "__main__":
    print("Verification:", verify_torch_compile())
    res = benchmark_torch_compile(PLOTS_DIR / "torch_compile_benchmark.png")
    for k, v in res.items():
        print(k, v)
    for name, code in get_generated_code().items():
        print(f"\n===== {name} =====\n{trim_generated_code(code)}")
