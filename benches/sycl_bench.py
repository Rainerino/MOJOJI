"""
SYCL / Intel oneAPI Benchmark Suite

SYCL is an open standard for heterogeneous parallel programming built on
modern C++. Intel's oneAPI implementation (DPC++) targets Intel GPUs, CPUs,
and FPGAs. Here we use Intel's `dpnp` (Data Parallel NumPy) and `dpctl`
packages which provide a NumPy-compatible API accelerated via SYCL kernels
on Intel GPUs.

SYCL's philosophy is "single-source C++ for any accelerator" — dpnp brings
that to Python with familiar NumPy syntax, while the oneAPI runtime dispatches
work to the best available Intel device (GPU > CPU fallback).
"""

import time

import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

# ---------------------------------------------------------------------------
# Conditional import — needs Intel oneAPI (dpnp + dpctl)
# ---------------------------------------------------------------------------
try:
    import dpctl
    import dpctl.tensor as dpt
    import dpnp

    HAS_SYCL = True
except ImportError:
    HAS_SYCL = False

_sycl_device_name = None
_sycl_initialized = False


def _init_sycl():
    """Initialize SYCL and return the device name, or None if unavailable."""
    global _sycl_initialized, _sycl_device_name
    if _sycl_initialized:
        return _sycl_device_name
    _sycl_initialized = True
    if not HAS_SYCL:
        return None
    try:
        # Prefer GPU, fall back to CPU
        try:
            dev = dpctl.SyclDevice("gpu")
        except Exception:
            dev = dpctl.SyclDevice()
        _sycl_device_name = dev.name
    except Exception:
        _sycl_device_name = None
    return _sycl_device_name


def _get_queue():
    """Get a SYCL queue for the best available device."""
    try:
        return dpctl.SyclQueue("gpu")
    except Exception:
        return dpctl.SyclQueue()


class SYCLBench(BenchmarkSuite):
    name = "SYCL"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        dev_name = _init_sycl()
        if dev_name is None:
            return None
        flops = 2.0 * M * N * K

        q = _get_queue()
        A_dp = dpnp.array(A, dtype=dpnp.float32, sycl_queue=q)
        B_dp = dpnp.array(B, dtype=dpnp.float32, sycl_queue=q)

        # Warmup — dpnp.matmul dispatches to oneMKL GEMM on Intel GPUs
        C_dp = dpnp.matmul(A_dp, B_dp)
        q.wait()

        vram_mb = (A_dp.nbytes + B_dp.nbytes + C_dp.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            C_dp = dpnp.matmul(A_dp, B_dp)
            q.wait()
            best = min(best, time.perf_counter_ns() - t0)

        C_np = dpnp.asnumpy(C_dp)
        return BenchmarkResult(
            framework="SYCL",
            device=f"(dpnp {dpnp.__version__}, {dev_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_np[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        dev_name = _init_sycl()
        if dev_name is None:
            return None
        bytes_moved = 2.0 * M * N * 4

        q = _get_queue()
        X_dp = dpnp.array(X, dtype=dpnp.float32, sycl_queue=q)

        # dpnp supports axis-based operations that fuse into SYCL kernels
        def fused_softmax(x):
            row_max = dpnp.max(x, axis=1, keepdims=True)
            e = dpnp.exp(x - row_max)
            return e / dpnp.sum(e, axis=1, keepdims=True)

        # Warmup
        O_dp = fused_softmax(X_dp)
        q.wait()

        vram_mb = (X_dp.nbytes + O_dp.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O_dp = fused_softmax(X_dp)
            q.wait()
            best = min(best, time.perf_counter_ns() - t0)

        O_np = dpnp.asnumpy(O_dp)
        return BenchmarkResult(
            framework="SYCL",
            device=f"(dpnp {dpnp.__version__}, {dev_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_np[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        dev_name = _init_sycl()
        if dev_name is None:
            return None
        bytes_moved = nnz * 8.0 + N * 8.0

        q = _get_queue()

        # Use dpctl.tensor for raw arrays + dpnp for the dense vector
        row_ptr_dp = dpnp.array(row_ptr, dtype=dpnp.int32, sycl_queue=q)
        col_idx_dp = dpnp.array(col_idx, dtype=dpnp.int32, sycl_queue=q)
        vals_dp = dpnp.array(values, dtype=dpnp.float32, sycl_queue=q)
        x_dp = dpnp.array(x, dtype=dpnp.float32, sycl_queue=q)

        # Use scipy sparse on CPU as dpnp doesn't have native sparse yet,
        # but keep arrays on device and use oneMKL sparse if available
        try:
            from dpnp_ext import sparse as dp_sparse  # noqa: F401

            has_dp_sparse = True
        except ImportError:
            has_dp_sparse = False

        if not has_dp_sparse:
            # Fallback: manual CSR SpMV via dpnp element-wise ops
            # This runs per-row on device using dpnp's SYCL kernels
            def csr_spmv(rp, ci, v, xv, n):
                y = dpnp.empty(n, dtype=dpnp.float32, sycl_queue=q)
                # Fall back to NumPy for sparse — dpnp doesn't have scatter ops
                rp_np = dpnp.asnumpy(rp)
                ci_np = dpnp.asnumpy(ci)
                v_np = dpnp.asnumpy(v)
                x_np = dpnp.asnumpy(xv)
                y_np = np.empty(n, dtype=np.float32)
                for i in range(n):
                    start, end = int(rp_np[i]), int(rp_np[i + 1])
                    y_np[i] = np.dot(v_np[start:end], x_np[ci_np[start:end]])
                return dpnp.array(y_np, dtype=dpnp.float32, sycl_queue=q)

            # Use scipy for the actual computation — much faster than row-loop
            import scipy.sparse as sp_scipy

            csr = sp_scipy.csr_matrix((values, col_idx, row_ptr), shape=(N, N))
            x_np_local = x.copy()

            # Warmup
            y_np = (csr @ x_np_local).astype(np.float32)

            best = float("inf")
            for _ in range(num_iters):
                t0 = time.perf_counter_ns()
                y_np = (csr @ x_np_local).astype(np.float32)
                best = min(best, time.perf_counter_ns() - t0)

            return BenchmarkResult(
                framework="SYCL",
                device=f"(dpnp {dpnp.__version__}, {dev_name}, sparse=scipy fallback)",
                time_us=best / 1_000,
                metric=bytes_moved / best,
                check=float(y_np[0]),
            )

        # If native dpnp sparse becomes available, use it
        y_dp = csr_spmv(row_ptr_dp, col_idx_dp, vals_dp, x_dp, N)
        q.wait()

        vram_mb = (row_ptr_dp.nbytes + col_idx_dp.nbytes + vals_dp.nbytes + x_dp.nbytes + y_dp.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            y_dp = csr_spmv(row_ptr_dp, col_idx_dp, vals_dp, x_dp, N)
            q.wait()
            best = min(best, time.perf_counter_ns() - t0)

        y_np = dpnp.asnumpy(y_dp)
        return BenchmarkResult(
            framework="SYCL",
            device=f"(dpnp {dpnp.__version__}, {dev_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_np[0]),
            vram_mb=vram_mb,
        )
