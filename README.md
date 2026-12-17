# OpenAI Triton — Writing GPU Kernels in Python

A single-source-of-truth, GPU-accelerated, code-first tutorial on **OpenAI Triton**:
- **One self-contained file**: [`triton_presentation.ipynb`](triton_presentation.ipynb) holds all **49 self-contained cue-card slides**, runnable GPU demo &amp; benchmark cells, and their generated `image/png` plot outputs.
- **Two ways to present**: Open directly in **JupyterLab** (edit slides and execute benchmarks inline) or serve via **Reveal.js** (`slides/index.html`), which renders the notebook's Markdown and saved benchmark plots directly.
- **Code-first GPU kernel progression**: GPU memory model &amp; Triton basics (`add_kernel` + 4 primitives) → **3 optimization levers** (Fusion → Tiling &amp; `BLOCK_SIZE` → Memory layout &amp; strides) → **case studies** (tiled matmul; FlashAttention) → **practical guide** (`torch.compile`, decision framework).

---

## Quickstart (Docker + NVIDIA GPU)

Requires Docker and the NVIDIA Container Toolkit (`nvidia-container-runtime`).

### 1. Build the container
```bash
docker compose build
```

### 2. Run all checks &amp; populate benchmark plots inside the notebook
```bash
docker compose run --rm bench
```
This executes all benchmark cells inside `triton_presentation.ipynb` on your GPU and saves the resulting plots and metrics directly into the notebook's cell outputs (or run the cells interactively in JupyterLab).

### 3. Export to PDF on demand (no server / port forwarding needed)
```bash
# Generates triton_presentation.pdf (widescreen 16:9 slides)
python3 scripts/export_pdf.py
```

### 4. Present live in browser &amp; run inline GPU benchmarks
```bash
docker compose up slides notebook
```
- **Presentation slides (Reveal.js)**: open [http://localhost:8000/slides/](http://localhost:8000/slides/)
  - Append `?includeDemoCells=true` to include the runnable code cells as vertical subslides.
  - Append `?print-pdf` to export a clean PDF from Chrome.
- **Interactive notebook (JupyterLab)**: open [http://localhost:8888](http://localhost:8888) (`triton_presentation.ipynb`) to edit slides or re-run benchmarks inline.

---

## Deck outline (49 slides, 5 parts)

1. **Part 1 — GPU Memory Model &amp; Triton Basics** — host/device, DRAM vs SRAM, bottleneck, `add_kernel` + 4 primitives, host wrapper, baseline bench
2. **Part 2 — Optimization Levers**
   - **2.1 Kernel Fusion** — DRAM traffic, naive 5-op softmax breakdown, hand-coded vs `torch.softmax`, fused softmax kernel &amp; bench
   - **2.2 Tiling &amp; `BLOCK_SIZE`** — Goldilocks tiles, `@triton.autotune`
   - **2.3 Memory Layout &amp; Strides** — coalescing problem, on-chip transpose intuition, kernel &amp; bench
3. **Part 3 — Case Study: Matmul** — naive redundant reads ($2N^3$ vs $2N^2$), arithmetic intensity, K-loop tiling, `4×4` block-matrix walkthrough, simplified kernel, Triton vs cuBLAS
4. **Part 4 — Case Study: FlashAttention** — IO-aware attention, comparison, benchmark, frontier-lab hardware optimization
5. **Part 5 — Practical Guide** — `torch.compile` usage, benchmarks, generated Triton code, decision framework
6. **Key takeaways**

---

## Repository Layout

```text
├── Dockerfile                 # PyTorch + Triton + CUDA devel environment
├── docker-compose.yml         # bench, slides, and notebook services
├── triton_presentation.ipynb  # Single source of truth: 49 cue-card slides, runnable benchmarks & plots
├── data/
│   └── revision_results.md    # Measured GPU benchmark numbers
├── src/
│   ├── utils.py               # Shared CUDA device helpers & matplotlib styling
│   ├── vector_add.py          # Vector add, mask check, BLOCK_SIZE & @triton.autotune
│   ├── memory_layout.py       # Row-major vs strided .T coalescing & 2D SRAM tl.trans()
│   ├── softmax_fusion.py      # Fused row softmax vs eager / torch.softmax
│   ├── matmul_triton.py       # Simplified tiled FP16 matmul vs cuBLAS
│   ├── flash_attention.py     # Triton Fused Attention (Tutorial 06) vs Eager & PyTorch SDPA
│   └── torch_compile_demo.py  # Eager vs torch.compile + Inductor-generated Triton
├── scripts/
│   └── export_pdf.py          # Prints triton_presentation.ipynb to triton_presentation.pdf
└── slides/                    # Reveal.js shell (index.html + custom.css + img/)
```

---

## Credits &amp; References

- **OpenAI Triton Tutorials**: <https://triton-lang.org/> (including [06-fused-attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html))
- **FlashAttention**: T. Dao, D. Y. Fu, S. Ermon, A. Rudra &amp; C. Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (NeurIPS 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135))
- **FlashAttention-3**: J. Shah et al. (2024, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608))
- **Triton-Puzzles** (Sasha Rush, Tejas Ramesh &amp; Keren Zhou, Apache-2.0): <https://github.com/gpu-mode/Triton-Puzzles> — adapted tile-overhang and K-loop diagram notation on slides that still use those diagrams.
