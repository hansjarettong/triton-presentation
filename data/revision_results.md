# Triton deck revision results

## Environment

- GPU: NVIDIA RTX 6000 Ada Generation
- torch: 2.5.1+cu124
- triton: 3.1.0
- cuda (torch.version.cuda): 12.4
- cuda available: True
- device capability: (8, 9)

## Softmax verification

- max abs diffs vs torch.softmax: {'fp32': 2.384185791015625e-07, 'fp16': 0.0}

## Softmax: hand-written 5-op vs torch.softmax (FP16)

- rows M = 4096

| N | manual ms | manual kernels | torch.softmax ms | torch kernels | speedup |
|---|-----------|----------------|------------------|---------------|---------|
| 256 | 0.027 | 5 | 0.012 | 1 | 2.31x |
| 512 | 0.034 | 5 | 0.016 | 1 | 2.13x |
| 1024 | 0.076 | 5 | 0.033 | 1 | 2.30x |
| 2048 | 0.144 | 5 | 0.119 | 1 | 1.21x |
| 4096 | 0.315 | 5 | 0.112 | 1 | 2.80x |
| 8192 | 1.382 | 5 | 0.182 | 1 | 7.61x |
| 16384 | 3.428 | 5 | 0.578 | 1 | 5.93x |

### Kernel names (representative)

At N=4096:

- manual kernels (5):
  - `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::MaxOps<c10::Half>, unsigned int, c10::Half, 4> >(at::native::ReduceOp<c10::Half, at::native::MaxOps<c10::Half>, unsigned int, c10::Half, 4>)`
  - `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::Half> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<c10::Half> const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::Half> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<c10::Half> const&)::{lambda(int)#1})`
  - `void at::native::vectorized_elementwise_kernel<4, at::native::exp_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, at::detail::Array<char*, 2> >(int, at::native::exp_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, at::detail::Array<char*, 2>)`
  - `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::func_wrapper_t<c10::Half, at::native::sum_functor<c10::Half, float, c10::Half>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, c10::Half, 4> >(at::native::ReduceOp<c10::Half, at::native::func_wrapper_t<c10::Half, at::native::sum_functor<c10::Half, float, c10::Half>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, c10::Half, 4>)`
  - `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > const&)::{lambda(int)#1})`
- torch.softmax kernels (1):
  - `void at::native::(anonymous namespace)::cunn_SoftMaxForwardSmem<8, c10::Half, float, c10::Half, at::native::(anonymous namespace)::SoftMaxForwardEpilogue, long>(c10::Half*, c10::Half const*, long)`

At N=256: manual=['void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::MaxOps<c10::Half>, unsigned int, c10::Half, 4> >(at::native::ReduceOp<c10::Half, at::native::MaxOps<c10::Half>, unsigned int, c10::Half, 4>)', 'void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::Half> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<c10::Half> const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::Half> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<c10::Half> const&)::{lambda(int)#1})', 'void at::native::vectorized_elementwise_kernel<4, at::native::exp_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, at::detail::Array<char*, 2> >(int, at::native::exp_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, at::detail::Array<char*, 2>)', 'void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::func_wrapper_t<c10::Half, at::native::sum_functor<c10::Half, float, c10::Half>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, c10::Half, 4> >(at::native::ReduceOp<c10::Half, at::native::func_wrapper_t<c10::Half, at::native::sum_functor<c10::Half, float, c10::Half>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, c10::Half, 4>)', 'void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > const&)::{lambda(int)#1})']; builtin=['void (anonymous namespace)::softmax_warp_forward<c10::Half, c10::Half, float, 8, false, false>(c10::Half*, c10::Half const*, int, int, int, bool const*, int, bool)']
At N=16384: manual=['void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::MaxOps<c10::Half>, unsigned int, c10::Half, 4> >(at::native::ReduceOp<c10::Half, at::native::MaxOps<c10::Half>, unsigned int, c10::Half, 4>)', 'void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::Half> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<c10::Half> const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::Half> >(at::TensorIteratorBase&, at::native::CUDAFunctor_add<c10::Half> const&)::{lambda(int)#1})', 'void at::native::vectorized_elementwise_kernel<4, at::native::exp_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, at::detail::Array<char*, 2> >(int, at::native::exp_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda()#3}::operator()() const::{lambda(c10::Half)#1}, at::detail::Array<char*, 2>)', 'void at::native::reduce_kernel<512, 1, at::native::ReduceOp<c10::Half, at::native::func_wrapper_t<c10::Half, at::native::sum_functor<c10::Half, float, c10::Half>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, c10::Half, 4> >(at::native::ReduceOp<c10::Half, at::native::func_wrapper_t<c10::Half, at::native::sum_functor<c10::Half, float, c10::Half>::operator()(at::TensorIterator&)::{lambda(float, float)#1}>, unsigned int, c10::Half, 4>)', 'void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > const&)::{lambda(int)#1}>(int, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > >(at::TensorIteratorBase&, at::native::BinaryFunctor<c10::Half, c10::Half, c10::Half, at::native::binary_internal::DivFunctor<c10::Half> > const&)::{lambda(int)#1})']; builtin=['void at::native::(anonymous namespace)::cunn_SoftMaxForwardSmem<8, c10::Half, float, c10::Half, at::native::(anonymous namespace)::SoftMaxForwardEpilogue, long>(c10::Half*, c10::Half const*, long)']

## Softmax three-way bandwidth (GB/s, FP16)

| N | Triton GB/s | torch.softmax GB/s | eager GB/s | Triton/torch | Triton/eager |
|---|-------------|--------------------|------------|--------------|--------------|
| 256 | 319.2 | 209.3 | 156.6 | 1.53x | 2.04x |
| 512 | 284.7 | 184.4 | 105.4 | 1.54x | 2.70x |
| 1024 | 415.5 | 432.7 | 131.2 | 0.96x | 3.17x |
| 2048 | 454.8 | 307.4 | 383.0 | 1.48x | 1.19x |
| 4096 | 435.6 | 572.1 | 169.3 | 0.76x | 2.57x |
| 8192 | 420.0 | 650.2 | 88.4 | 0.65x | 4.75x |
| 16384 | 595.7 | 762.8 | 121.4 | 0.78x | 4.91x |

- peaks: Triton 595.7 / torch.softmax 762.8 / eager 383.0 GB/s
- max Triton vs eager speedup: 4.91x

## Investigation: why Triton vs torch.softmax

| N | Triton ms | torch ms | Triton GB/s | torch GB/s | ratio | Triton kernel names | torch.softmax kernel names |
|---|-----------|----------|-------------|------------|-------|---------------------|----------------------------|
| 256 | 0.014 | 0.029 | 297.1 | 145.8 | 2.04x | `softmax_kernel` | `void (anonymous namespace)::softmax_warp_forward<c10::Half, c10::Half, float, 8, false, false>(c10::Half*, c10::Half const*, int, int, int, bool const*, int, bool)` |
| 1024 | 0.046 | 0.045 | 361.8 | 371.5 | 0.97x | `softmax_kernel` | `void (anonymous namespace)::softmax_warp_forward<c10::Half, c10::Half, float, 10, false, false>(c10::Half*, c10::Half const*, int, int, int, bool const*, int, bool)` |
| 4096 | 0.109 | 0.103 | 615.6 | 651.6 | 0.94x | `softmax_kernel` | `void at::native::(anonymous namespace)::cunn_SoftMaxForwardSmem<8, c10::Half, float, c10::Half, at::native::(anonymous namespace)::SoftMaxForwardEpilogue, long>(c10::Half*, c10::Half const*, long)` |
| 16384 | 0.342 | 0.353 | 785.0 | 760.0 | 1.03x | `softmax_kernel` | `void at::native::(anonymous namespace)::cunn_SoftMaxForwardSmem<8, c10::Half, float, c10::Half, at::native::(anonymous namespace)::SoftMaxForwardEpilogue, long>(c10::Half*, c10::Half const*, long)` |

### Evidence summary

- torch.softmax kernel names seen: ['void (anonymous namespace)::softmax_warp_forward<c10::Half, c10::Half, float, 10, false, false>(c10::Half*, c10::Half const*, int, int, int, bool const*, int, bool)', 'void (anonymous namespace)::softmax_warp_forward<c10::Half, c10::Half, float, 8, false, false>(c10::Half*, c10::Half const*, int, int, int, bool const*, int, bool)', 'void at::native::(anonymous namespace)::cunn_SoftMaxForwardSmem<8, c10::Half, float, c10::Half, at::native::(anonymous namespace)::SoftMaxForwardEpilogue, long>(c10::Half*, c10::Half const*, long)']
- Triton softmax kernel names seen: ['softmax_kernel']
- average Triton/torch GB/s ratio at N≤4096: 1.32x
- average Triton/torch GB/s ratio at N>4096: 1.03x

### Speaker-friendly why (2–4 sentences; only what evidence supports)

- Profiler shows both paths launch a single CUDA kernel per call: our `softmax_kernel` versus PyTorch's built-in (`softmax_warp_forward` at narrow N, `cunn_SoftMaxForwardSmem` at wider N).
- The three-way bandwidth table is mixed vs `torch.softmax`: Triton wins at some narrow widths (e.g. N=256/512) and loses or ties at others (N=1024, 4096, 8192+). Do **not** claim a clean win at all N≤4096.
- The decisive, evidence-backed win is vs naive eager: **5 CUDA kernels → 1**, up to ~4.9× effective bandwidth at N=16384.
- Takeaway for the talk: fusion is the lever (5→1); against an already-fused built-in, treat Triton as matching or slightly beating at some shapes — prefer `torch.softmax` for plain softmax.

SLIDE_WHY_CALLOUT:
Both Triton and `torch.softmax` are already **one** CUDA kernel (profiler). The big win is vs eager (**5 kernels → 1**, up to ~4.9× bandwidth). Against the built-in, Triton **matches or slightly beats** at some narrow widths and is often a bit behind on wider rows — so for plain softmax, call `torch.softmax`.

## Matmul Triton vs cuBLAS (FP16 TFLOP/s)

- verification max diffs: {'512x512x512': 0.0, '500x777x613': 0.0009765625}

| N | Triton TFLOP/s | cuBLAS TFLOP/s | Triton/cuBLAS |
|---|----------------|----------------|---------------|
| 1024 | 90.0 | 23.4 | 385% |
| 2048 | 127.4 | 134.1 | 95% |
| 4096 | 168.2 | 73.8 | 228% |
| 8192 | 100.5 | 69.8 | 144% |
| 16384 | 101.8 | 75.5 | 135% |

- peak Triton: 168.2 TFLOP/s; peak cuBLAS: 134.1 TFLOP/s

### Exact kernel source (`src/matmul_triton.py`)

```python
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
```

## torch.compile benchmarks

- verification diffs: {'elementwise': 0.0, 'softmax': 0.00048828125, 'block': 0.00390625, 'mlp_block': 0.001953125}
- process warmup (first ever compile in process): 0.48s

| case | eager ms | compiled ms | speedup | compile s (first call) | eager kernels | compiled kernels |
|------|----------|-------------|---------|------------------------|---------------|------------------|
| Elementwise chain relu((x+y)*s), 2²⁶ FP32 | 4.448 | 2.249 | 1.98x | 0.58 | 3 | 1 |
| Naive softmax 4096×4096 FP16 | 0.321 | 0.097 | 3.29x | 0.40 | 5 | 1 |
| Norm + gating block (8192×4096) FP16 | 1.969 | 0.195 | 10.07x | 0.48 | 5 | 1 |

- hand-written Triton softmax on same 4096×4096: 0.112 ms (2.88x vs eager)

## Inductor-generated Triton (trimmed)

### elementwise

```python
@triton.jit
def triton_(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 67108864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tl.load(in_ptr1 + (x0), None)
    tmp2 = tmp0 + tmp1
    tmp3 = 0.5
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 0, tl.int32)
    tmp6 = triton_helpers.maximum(tmp5, tmp4)
    tl.store(out_ptr0 + (x0), tmp6, None)
```

### softmax_persistent

```python
@triton.jit
def triton_(in_ptr0, out_ptr2, xnumel, rnumel):
    xnumel = 4096
    XBLOCK: tl.constexpr = 1
    rnumel = 1024
    RBLOCK: tl.constexpr = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = tl.full([1], xoffset, tl.int32)
    xmask = tl.full([RBLOCK], True, tl.int1)
    rindex = tl.arange(0, RBLOCK)[:]
    roffset = 0
    rmask = tl.full([RBLOCK], True, tl.int1)
    r1 = rindex
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r1 + (1024*x0)), None).to(tl.float32)
    tmp1 = tl.broadcast_to(tmp0, [RBLOCK])
    tmp3 = triton_helpers.promote_to_tensor(triton_helpers.max2(tmp1, 0))
    tmp4 = tmp0 - tmp3
    tmp5 = tl_math.exp(tmp4)
    tmp6 = tl.broadcast_to(tmp5, [RBLOCK])
    tmp8 = triton_helpers.promote_to_tensor(tl.sum(tmp6, 0))
    tmp9 = tmp5 / tmp8
    tl.store(out_ptr2 + (r1 + (1024*x0)), tmp9, None)
```

### softmax

```python
@triton.jit
def triton_(in_ptr0, out_ptr2, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 4096
    rnumel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, RBLOCK], True, tl.int1)
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp2 = tl.full([XBLOCK, RBLOCK], float("-inf"), tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, RBLOCK])
        tmp3 = triton_helpers.maximum(_tmp2, tmp1)
        _tmp2 = tl.where(rmask, tmp3, _tmp2)
    tmp2 = triton_helpers.max2(_tmp2, 1)[:, None]
    _tmp8 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp4 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp5 = tmp4 - tmp2
        tmp6 = tl_math.exp(tmp5)
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, RBLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(rmask, tmp9, _tmp8)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp10 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp11 = tmp10 - tmp2
        tmp12 = tl_math.exp(tmp11)
        tmp13 = tmp12 / tmp8
        tl.store(out_ptr2 + (r1 + (4096*x0)), tmp13, rmask)
```

### Annotation map (talk concepts)

- `tl.program_id` / pid → which tile this program owns (same idea as Part 1 ②)
- `BLOCK_*` / `RBLOCK` / `XBLOCK` → tile size constexpr (Part 1 ③ / Part 2.2)
- offsets via `tl.arange` + broadcasting → pointer arithmetic
- `mask=` on `tl.load`/`tl.store` → overhang (Part 1 ④)
- `tl.load` → DRAM→SRAM; fused compute (`+`, `*`, `relu` / `tl.max`/`tl.exp`/`tl.sum`) stays on-chip
- `tl.store` → single writeback (fusion lever)
- persistent softmax: whole row in one tile → same pattern as our hand-written `softmax_kernel`



## Notebook-embedded run (authoritative for slide numbers)

Re-executed via `scripts/exec_revision_benches.py` and embedded as `image/png` in the notebook. PHASE2 slide text uses these numbers.

### Softmax manual vs builtin (embedded)
| N | manual ms | kernels | torch.softmax ms | kernels | speedup |
|---|-----------|---------|------------------|---------|---------|
| 256 | 0.106 | 5 | 0.015 | 1 | 7.0x |
| 512 | 0.036 | 5 | 0.019 | 1 | 1.9x |
| 1024 | 0.112 | 5 | 0.031 | 1 | 3.6x |
| 2048 | 0.088 | 5 | 0.134 | 1 | 0.7x |
| 4096 | 0.283 | 5 | 0.120 | 1 | 2.3x |
| 8192 | 1.142 | 5 | 0.207 | 1 | 5.5x |
| 16384 | 2.756 | 5 | 0.516 | 1 | 5.3x |

### Softmax three-way GB/s (embedded)
| N | Triton | torch.softmax | eager | Triton/eager |
|---|--------|---------------|-------|--------------|
| 256 | 189.3 | 174.5 | 89.1 | 2.12x |
| 512 | 352.5 | 419.8 | 228.7 | 1.54x |
| 1024 | 564.5 | 573.7 | 214.9 | 2.63x |
| 2048 | 679.5 | 472.9 | 314.7 | 2.16x |
| 4096 | 742.8 | 719.3 | 356.3 | 2.08x |
| 8192 | 774.8 | 768.4 | 258.3 | 3.00x |
| 16384 | 785.7 | 787.1 | 209.3 | 3.75x |

### Matmul TFLOP/s (embedded)
| N | Triton | cuBLAS |
|---|--------|--------|
| 1024 | 70.8 | 98.0 |
| 2048 | 113.8 | 138.4 |
| 4096 | 136.8 | 115.2 |
| 8192 | 116.7 | 107.9 |
| 16384 | 81.4 | 64.2 |

### torch.compile (embedded)
| case | eager ms | compiled ms | speedup | compile s |
|------|----------|-------------|---------|-----------|
| elementwise | 5.643 | 2.251 | 2.51x | 0.71 |
| naive softmax | 0.242 | 0.115 | 2.11x | 0.61 |
| norm+gating | 1.111 | 0.218 | 5.09x | 0.78 |

Hand-written Triton softmax: 0.116 ms (~2.08x vs eager).
