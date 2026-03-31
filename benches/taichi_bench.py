"""
Taichi Benchmark Suite

Taichi's philosophy is "auto-parallelism." You write what looks like standard
nested Python loops, but the @ti.kernel decorator JIT-compiles them into GPU
compute shaders or optimized CPU/CUDA code. The outermost loops are
automatically parallelized across GPU cores or CPU threads.
"""

import os
import time

import numpy as np
import taichi as ti

from .base import BenchmarkResult, BenchmarkSuite

_TI_VERSION = ".".join(str(x) for x in ti.__version__)


def _suppress_output():
    """Redirect stdout+stderr to /dev/null; return a restore function."""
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


_ti_arch_name: str | None = None


def _init_taichi() -> str:
    """Initialize Taichi with CUDA (NVIDIA GPU), fallback to Vulkan, then CPU. Only runs once."""
    global _ti_arch_name
    if _ti_arch_name is not None:
        return _ti_arch_name
    os.environ["TI_LOG_LEVEL"] = "error"
    restore = _suppress_output()
    try:
        ti.init(arch=ti.cuda, log_level=ti.ERROR, print_ir=False)
    except Exception:
        try:
            ti.init(arch=ti.vulkan, log_level=ti.ERROR, print_ir=False)
        except Exception:
            ti.init(arch=ti.cpu, log_level=ti.ERROR, print_ir=False)
    finally:
        restore()
    if ti.cfg.arch == ti.cuda:
        _ti_arch_name = "cuda"
    elif ti.cfg.arch == ti.vulkan:
        _ti_arch_name = "vulkan"
    else:
        _ti_arch_name = "cpu"
    return _ti_arch_name


class TaichiBench(BenchmarkSuite):
    name = "Taichi"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult:
        flops = 2.0 * M * N * K
        arch_name = _init_taichi()

        # Register-tiled: each thread computes a TM x TN sub-tile of C,
        # reducing global memory traffic by TM*TN vs the naive 1-per-thread.
        @ti.kernel
        def matmul(
            A: ti.types.ndarray(dtype=ti.f32, ndim=2),
            B: ti.types.ndarray(dtype=ti.f32, ndim=2),
            C: ti.types.ndarray(dtype=ti.f32, ndim=2),
        ):
            TM, TN = ti.static(4, 4)
            M_tiles = A.shape[0] // TM
            N_tiles = B.shape[1] // TN
            K_dim = A.shape[1]
            for bi, bj in ti.ndrange(M_tiles, N_tiles):
                acc = ti.Matrix.zero(ti.f32, TM, TN)
                for k in range(K_dim):
                    for mi in ti.static(range(TM)):
                        a_val = A[bi * TM + mi, k]
                        for ni in ti.static(range(TN)):
                            acc[mi, ni] += a_val * B[k, bj * TN + ni]
                for mi in ti.static(range(TM)):
                    for ni in ti.static(range(TN)):
                        C[bi * TM + mi, bj * TN + ni] = acc[mi, ni]

        # Allocate device-resident ndarrays and copy data once
        A_dev = ti.ndarray(dtype=ti.f32, shape=(M, K))
        B_dev = ti.ndarray(dtype=ti.f32, shape=(K, N))
        C_dev = ti.ndarray(dtype=ti.f32, shape=(M, N))
        A_dev.from_numpy(A)
        B_dev.from_numpy(B)

        # Warmup (triggers JIT compilation)
        restore = _suppress_output()
        try:
            matmul(A_dev, B_dev, C_dev)
            ti.sync()
        finally:
            restore()

        vram_mb = (M * K + K * N + M * N) * 4 / (1024 ** 2)

        # Benchmark — kernel writes all elements, no fill needed
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            matmul(A_dev, B_dev, C_dev)
            ti.sync()
            best = min(best, time.perf_counter_ns() - t0)

        C_out = C_dev.to_numpy()
        return BenchmarkResult(
            framework="Taichi",
            device=f"(v{_TI_VERSION}, {arch_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_out[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = 2.0 * M * N * 4
        arch_name = _init_taichi()

        @ti.kernel
        def fused_softmax(
            X: ti.types.ndarray(dtype=ti.f32, ndim=2),
            O: ti.types.ndarray(dtype=ti.f32, ndim=2),
        ):
            for i in range(X.shape[0]):
                row_max = X[i, 0]
                for j in range(1, X.shape[1]):
                    val = X[i, j]
                    if val > row_max:
                        row_max = val

                row_sum = ti.f32(0.0)
                for j in range(X.shape[1]):
                    e = ti.exp(X[i, j] - row_max)
                    O[i, j] = e
                    row_sum += e

                inv_row_sum = 1.0 / row_sum
                for j in range(X.shape[1]):
                    O[i, j] = O[i, j] * inv_row_sum

        # Device-resident ndarrays
        X_dev = ti.ndarray(dtype=ti.f32, shape=(M, N))
        O_dev = ti.ndarray(dtype=ti.f32, shape=(M, N))
        X_dev.from_numpy(X)

        restore = _suppress_output()
        try:
            fused_softmax(X_dev, O_dev)
            ti.sync()
        finally:
            restore()

        vram_mb = 2 * M * N * 4 / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            fused_softmax(X_dev, O_dev)
            ti.sync()
            best = min(best, time.perf_counter_ns() - t0)

        O_out = O_dev.to_numpy()
        return BenchmarkResult(
            framework="Taichi",
            device=f"(v{_TI_VERSION}, {arch_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_out[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult:
        bytes_moved = nnz * 8.0 + N * 8.0
        arch_name = _init_taichi()

        @ti.kernel
        def csr_spmv(
            row_ptr: ti.types.ndarray(dtype=ti.i32, ndim=1),
            col_idx: ti.types.ndarray(dtype=ti.i32, ndim=1),
            vals: ti.types.ndarray(dtype=ti.f32, ndim=1),
            x: ti.types.ndarray(dtype=ti.f32, ndim=1),
            y: ti.types.ndarray(dtype=ti.f32, ndim=1),
        ):
            for i in range(y.shape[0]):
                acc = ti.f32(0.0)
                for j in range(row_ptr[i], row_ptr[i + 1]):
                    acc += vals[j] * x[col_idx[j]]
                y[i] = acc

        # Device-resident ndarrays
        row_ptr_dev = ti.ndarray(dtype=ti.i32, shape=(N + 1,))
        col_idx_dev = ti.ndarray(dtype=ti.i32, shape=(nnz,))
        vals_dev = ti.ndarray(dtype=ti.f32, shape=(nnz,))
        x_dev = ti.ndarray(dtype=ti.f32, shape=(N,))
        y_dev = ti.ndarray(dtype=ti.f32, shape=(N,))
        row_ptr_dev.from_numpy(row_ptr)
        col_idx_dev.from_numpy(col_idx)
        vals_dev.from_numpy(values)
        x_dev.from_numpy(x)

        restore = _suppress_output()
        try:
            csr_spmv(row_ptr_dev, col_idx_dev, vals_dev, x_dev, y_dev)
            ti.sync()
        finally:
            restore()

        vram_mb = ((N + 1) * 4 + nnz * 4 + nnz * 4 + N * 4 + N * 4) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            csr_spmv(row_ptr_dev, col_idx_dev, vals_dev, x_dev, y_dev)
            ti.sync()
            best = min(best, time.perf_counter_ns() - t0)

        y_out = y_dev.to_numpy()
        return BenchmarkResult(
            framework="Taichi",
            device=f"(v{_TI_VERSION}, {arch_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_out[0]),
            vram_mb=vram_mb,
        )
