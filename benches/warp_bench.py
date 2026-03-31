"""
NVIDIA Warp Benchmark Suite

Warp is NVIDIA's Python framework for high-performance GPU simulation and
spatial computing. You write regular Python functions decorated with @wp.kernel,
and Warp JIT-compiles them to efficient CUDA code.

Warp's philosophy is "Python syntax, GPU performance" — kernels look like plain
Python with explicit per-thread logic, while the compiler handles memory layout,
thread scheduling, and device management. Warp also supports tile-based
programming for dense linear algebra via wp.tile_* operations.
"""

import os
import time

import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

# ---------------------------------------------------------------------------
# Conditional import — Warp needs CUDA GPU
# ---------------------------------------------------------------------------
try:
    import warp as wp

    HAS_WARP = True
except ImportError:
    HAS_WARP = False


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


_warp_initialized = False
_warp_device = None


def _init_warp():
    """Initialize Warp and return the CUDA device name, or None if unavailable."""
    global _warp_initialized, _warp_device
    if _warp_initialized:
        return _warp_device
    _warp_initialized = True
    if not HAS_WARP:
        return None
    restore = _suppress_output()
    try:
        wp.init()
        if not wp.is_cuda_available():
            return None
        _warp_device = wp.get_cuda_device(0).name
    except Exception:
        _warp_device = None
    finally:
        restore()
    return _warp_device


# ---------------------------------------------------------------------------
# Warp kernels — defined at module level for JIT compilation
# ---------------------------------------------------------------------------
if HAS_WARP:

    # ── Element-wise GEMM (naive, one thread per output element) ──────
    @wp.kernel
    def _gemm_kernel(
        A: wp.array2d(dtype=wp.float32),
        B: wp.array2d(dtype=wp.float32),
        C: wp.array2d(dtype=wp.float32),
        K_dim: int,
    ):
        i, j = wp.tid()
        acc = wp.float32(0.0)
        for k in range(K_dim):
            acc = acc + A[i, k] * B[k, j]
        C[i, j] = acc

    # ── Fused Softmax (one thread per row) ────────────────────────────
    @wp.kernel
    def _softmax_kernel(
        X: wp.array2d(dtype=wp.float32),
        O: wp.array2d(dtype=wp.float32),
        N_cols: int,
    ):
        i = wp.tid()
        # Pass 1: find row max
        row_max = X[i, 0]
        for j in range(1, N_cols):
            val = X[i, j]
            if val > row_max:
                row_max = val
        # Pass 2: exp and sum
        row_sum = wp.float32(0.0)
        for j in range(N_cols):
            e = wp.exp(X[i, j] - row_max)
            O[i, j] = e
            row_sum = row_sum + e
        # Pass 3: normalize
        for j in range(N_cols):
            O[i, j] = O[i, j] / row_sum

    # ── Sparse MatVec CSR (one thread per row) ────────────────────────
    @wp.kernel
    def _spmv_kernel(
        row_ptr: wp.array(dtype=wp.int32),
        col_idx: wp.array(dtype=wp.int32),
        values: wp.array(dtype=wp.float32),
        x: wp.array(dtype=wp.float32),
        y: wp.array(dtype=wp.float32),
    ):
        i = wp.tid()
        start = int(row_ptr[i])
        end = int(row_ptr[i + 1])
        acc = wp.float32(0.0)
        for j in range(start, end):
            acc = acc + values[j] * x[col_idx[j]]
        y[i] = acc


class WarpBench(BenchmarkSuite):
    name = "Warp"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        gpu_name = _init_warp()
        if gpu_name is None:
            return None
        flops = 2.0 * M * N * K

        A_wp = wp.array(A, dtype=wp.float32, device="cuda:0")
        B_wp = wp.array(B, dtype=wp.float32, device="cuda:0")
        C_wp = wp.zeros((M, N), dtype=wp.float32, device="cuda:0")

        # Warmup
        restore = _suppress_output()
        try:
            wp.launch(_gemm_kernel, dim=(M, N), inputs=[A_wp, B_wp, C_wp, K], device="cuda:0")
            wp.synchronize_device("cuda:0")
        finally:
            restore()

        vram_mb = (A_wp.size * 4 + B_wp.size * 4 + C_wp.size * 4) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            C_wp.zero_()
            wp.synchronize_device("cuda:0")
            t0 = time.perf_counter_ns()
            wp.launch(_gemm_kernel, dim=(M, N), inputs=[A_wp, B_wp, C_wp, K], device="cuda:0")
            wp.synchronize_device("cuda:0")
            best = min(best, time.perf_counter_ns() - t0)

        C_np = C_wp.numpy()
        return BenchmarkResult(
            framework="Warp",
            device=f"({wp.__version__}, {gpu_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_np[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        gpu_name = _init_warp()
        if gpu_name is None:
            return None
        bytes_moved = 2.0 * M * N * 4

        X_wp = wp.array(X, dtype=wp.float32, device="cuda:0")
        O_wp = wp.zeros((M, N), dtype=wp.float32, device="cuda:0")

        # Warmup
        restore = _suppress_output()
        try:
            wp.launch(_softmax_kernel, dim=M, inputs=[X_wp, O_wp, N], device="cuda:0")
            wp.synchronize_device("cuda:0")
        finally:
            restore()

        vram_mb = (X_wp.size * 4 + O_wp.size * 4) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            wp.launch(_softmax_kernel, dim=M, inputs=[X_wp, O_wp, N], device="cuda:0")
            wp.synchronize_device("cuda:0")
            best = min(best, time.perf_counter_ns() - t0)

        O_np = O_wp.numpy()
        return BenchmarkResult(
            framework="Warp",
            device=f"({wp.__version__}, {gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_np[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        gpu_name = _init_warp()
        if gpu_name is None:
            return None
        bytes_moved = nnz * 8.0 + N * 8.0

        row_ptr_wp = wp.array(row_ptr, dtype=wp.int32, device="cuda:0")
        col_idx_wp = wp.array(col_idx, dtype=wp.int32, device="cuda:0")
        vals_wp = wp.array(values, dtype=wp.float32, device="cuda:0")
        x_wp = wp.array(x, dtype=wp.float32, device="cuda:0")
        y_wp = wp.zeros(N, dtype=wp.float32, device="cuda:0")

        # Warmup
        restore = _suppress_output()
        try:
            wp.launch(_spmv_kernel, dim=N, inputs=[row_ptr_wp, col_idx_wp, vals_wp, x_wp, y_wp], device="cuda:0")
            wp.synchronize_device("cuda:0")
        finally:
            restore()

        vram_mb = (row_ptr_wp.size * 4 + col_idx_wp.size * 4 + vals_wp.size * 4 + x_wp.size * 4 + y_wp.size * 4) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            wp.launch(_spmv_kernel, dim=N, inputs=[row_ptr_wp, col_idx_wp, vals_wp, x_wp, y_wp], device="cuda:0")
            wp.synchronize_device("cuda:0")
            best = min(best, time.perf_counter_ns() - t0)

        y_np = y_wp.numpy()
        return BenchmarkResult(
            framework="Warp",
            device=f"({wp.__version__}, {gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_np[0]),
            vram_mb=vram_mb,
        )
