"""
Triton Benchmark Suite (Intel XPU / NVIDIA CUDA)

Triton forces you to think from the perspective of a single GPU "thread block."
Instead of writing loops over individual elements, you write logic for a TILE
(block) of data. Triton's compiler handles the complex scheduling, memory
coalescing, and synchronization across the GPU.

On Intel GPUs, Triton uses the XPU backend (via intel-extension-for-pytorch)
to compile kernels into Intel GPU machine code through SYCL/Level Zero.
"""

import os
import time

import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

# ---------------------------------------------------------------------------
# Conditional imports — Triton needs PyTorch + GPU
# ---------------------------------------------------------------------------
try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


def _suppress_output():
    old_out = os.dup(1)
    old_err = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    os.close(devnull)

    def restore():
        os.dup2(old_out, 1)
        os.dup2(old_err, 2)
        os.close(old_out)
        os.close(old_err)

    return restore


def _gpu_device():
    if not HAS_TRITON:
        return None
    if torch.xpu.is_available():
        return "xpu", torch.xpu.get_device_name(0), torch.xpu.synchronize
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0), torch.cuda.synchronize
    return None


# ---------------------------------------------------------------------------
# Triton kernels must be defined at module level so the JIT can resolve them
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _gemm_kernel(
        a_ptr, b_ptr, c_ptr, M, N, K,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # Each program instance computes one BLOCK_M x BLOCK_N tile of C
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        # Calculate which rows/cols of A and B this tile needs
        offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        # Pointers to the first tile of A and B
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

        # Accumulate tiles along K dimension
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        # Write the completed tile to C
        c_ptrs = c_ptr + (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * stride_cm \
                       + (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))[None, :] * stride_cn
        tl.store(c_ptrs, acc)

    @triton.jit
    def _softmax_kernel(
        input_ptr, output_ptr, n_cols,
        input_row_stride, output_row_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        # One program per row — the entire row fits in one block
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Load entire row, compute max, exp, sum, normalize — all fused!
        row = tl.load(
            input_ptr + row_idx * input_row_stride + col_offsets,
            mask=mask,
            other=-float("inf"),
        )
        row_max = tl.max(row, axis=0)
        numerator = tl.exp(row - row_max)
        denominator = tl.sum(numerator, axis=0)
        result = numerator / denominator

        tl.store(
            output_ptr + row_idx * output_row_stride + col_offsets,
            result,
            mask=mask,
        )

    @triton.jit
    def _spmv_kernel(
        row_ptr_ptr, col_idx_ptr, vals_ptr, x_ptr, y_ptr,
        N, BLOCK_SIZE: tl.constexpr,
    ):
        # One program per row — iterate over non-zeros in BLOCK_SIZE chunks
        row = tl.program_id(0)
        start = tl.load(row_ptr_ptr + row)
        end = tl.load(row_ptr_ptr + row + 1)

        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for blk_start in range(
            0,
            (end - start + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE,
            BLOCK_SIZE,
        ):
            offsets = tl.arange(0, BLOCK_SIZE)
            idx = start + blk_start + offsets
            mask = idx < end

            v = tl.load(vals_ptr + idx, mask=mask, other=0.0)
            c = tl.load(col_idx_ptr + idx, mask=mask, other=0)
            xv = tl.load(x_ptr + c, mask=mask, other=0.0)  # scattered read!
            acc += v * xv

        tl.store(y_ptr + row, tl.sum(acc, axis=0))


class TritonBench(BenchmarkSuite):
    name = "Triton"

    def _available(self):
        return _gpu_device() is not None

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        flops = 2.0 * M * N * K

        BLOCK = 64
        A_t = torch.tensor(A, device=device)
        B_t = torch.tensor(B, device=device)
        C_t = torch.zeros((M, N), device=device, dtype=torch.float32)
        grid = (M // BLOCK, N // BLOCK)

        # Warmup (suppress SYCL compilation warnings)
        restore = _suppress_output()
        try:
            _gemm_kernel[grid](
                A_t, B_t, C_t, M, N, K,
                A_t.stride(0), A_t.stride(1),
                B_t.stride(0), B_t.stride(1),
                C_t.stride(0), C_t.stride(1),
                BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
            )
            sync()
        finally:
            restore()

        # Benchmark
        vram_mb = (A_t.nbytes + B_t.nbytes + C_t.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            C_t.zero_()
            sync()
            t0 = time.perf_counter_ns()
            _gemm_kernel[grid](
                A_t, B_t, C_t, M, N, K,
                A_t.stride(0), A_t.stride(1),
                B_t.stride(0), B_t.stride(1),
                C_t.stride(0), C_t.stride(1),
                BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_t[0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = 2.0 * M * N * 4

        X_t = torch.tensor(X, device=device)
        O_t = torch.empty_like(X_t)
        BLOCK = triton.next_power_of_2(N)

        restore = _suppress_output()
        try:
            _softmax_kernel[(M,)](
                X_t, O_t, N, X_t.stride(0), O_t.stride(0), BLOCK_SIZE=BLOCK,
            )
            sync()
        finally:
            restore()

        vram_mb = (X_t.nbytes + O_t.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _softmax_kernel[(M,)](
                X_t, O_t, N, X_t.stride(0), O_t.stride(0), BLOCK_SIZE=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_t[0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = nnz * 8.0 + N * 8.0

        row_ptr_t = torch.tensor(row_ptr, device=device, dtype=torch.int32)
        col_idx_t = torch.tensor(col_idx, device=device, dtype=torch.int32)
        vals_t = torch.tensor(values, device=device)
        x_t = torch.tensor(x, device=device)
        y_t = torch.zeros(N, device=device, dtype=torch.float32)
        BLOCK = 128

        restore = _suppress_output()
        try:
            _spmv_kernel[(N,)](
                row_ptr_t, col_idx_t, vals_t, x_t, y_t, N, BLOCK_SIZE=BLOCK,
            )
            sync()
        finally:
            restore()

        vram_mb = (row_ptr_t.nbytes + col_idx_t.nbytes + vals_t.nbytes + x_t.nbytes + y_t.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _spmv_kernel[(N,)](
                row_ptr_t, col_idx_t, vals_t, x_t, y_t, N, BLOCK_SIZE=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_t[0].cpu()),
            vram_mb=vram_mb,
        )
