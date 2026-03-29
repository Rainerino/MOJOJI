"""
Taichi Benchmark Suite

Taichi's philosophy is "auto-parallelism." You write what looks like standard
nested Python loops, but the @ti.kernel decorator JIT-compiles them into GPU
compute shaders (Vulkan/OpenGL) or optimized CPU code. The outermost loops are
automatically parallelized across GPU cores or CPU threads.

On Intel GPUs, Taichi uses the Vulkan backend to dispatch compute shaders.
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
    """Initialize Taichi with Vulkan (Intel GPU), fallback to CPU. Only runs once."""
    global _ti_arch_name
    if _ti_arch_name is not None:
        return _ti_arch_name
    os.environ["TI_LOG_LEVEL"] = "error"
    restore = _suppress_output()
    try:
        ti.init(arch=ti.vulkan, log_level=ti.ERROR, print_ir=False)
    except Exception:
        ti.init(arch=ti.cpu, log_level=ti.ERROR, print_ir=False)
    finally:
        restore()
    _ti_arch_name = "vulkan" if ti.cfg.arch == ti.vulkan else "cpu"
    return _ti_arch_name


class TaichiBench(BenchmarkSuite):
    name = "Taichi"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult:
        flops = 2.0 * M * N * K
        arch_name = _init_taichi()

        @ti.kernel
        def matmul(
            A: ti.types.ndarray(dtype=ti.f32, ndim=2),
            B: ti.types.ndarray(dtype=ti.f32, ndim=2),
            C: ti.types.ndarray(dtype=ti.f32, ndim=2),
        ):
            # Taichi auto-parallelizes the outermost loop across GPU cores
            for i, j in ti.ndrange(A.shape[0], B.shape[1]):
                acc = ti.f32(0.0)
                for k in range(A.shape[1]):
                    acc += A[i, k] * B[k, j]
                C[i, j] = acc

        C_out = np.zeros((M, N), dtype=np.float32)

        # Warmup (triggers JIT compilation)
        restore = _suppress_output()
        try:
            matmul(A, B, C_out)
            ti.sync()
        finally:
            restore()

        # Benchmark
        best = float("inf")
        for _ in range(num_iters):
            C_out[:] = 0.0
            t0 = time.perf_counter_ns()
            matmul(A, B, C_out)
            ti.sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Taichi",
            device=f"(v{_TI_VERSION}, {arch_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_out[0, 0]),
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
            # Each row is processed by one GPU thread — all three passes
            # (max, exp+sum, normalize) happen without writing intermediates
            # back to global memory.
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

                for j in range(X.shape[1]):
                    O[i, j] = O[i, j] / row_sum

        O_out = np.zeros_like(X)
        restore = _suppress_output()
        try:
            fused_softmax(X, O_out)
            ti.sync()
        finally:
            restore()

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            fused_softmax(X, O_out)
            ti.sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Taichi",
            device=f"(v{_TI_VERSION}, {arch_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_out[0, 0]),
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
            # Each row is one parallel work item — the GPU thread iterates
            # over the sparse entries in that row sequentially.
            for i in range(y.shape[0]):
                acc = ti.f32(0.0)
                for j in range(row_ptr[i], row_ptr[i + 1]):
                    acc += vals[j] * x[col_idx[j]]
                y[i] = acc

        y_out = np.zeros(N, dtype=np.float32)
        restore = _suppress_output()
        try:
            csr_spmv(row_ptr, col_idx, values, x, y_out)
            ti.sync()
        finally:
            restore()

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            csr_spmv(row_ptr, col_idx, values, x, y_out)
            ti.sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Taichi",
            device=f"(v{_TI_VERSION}, {arch_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_out[0]),
        )
