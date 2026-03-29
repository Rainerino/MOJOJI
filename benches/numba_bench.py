"""
Numba Benchmark Suite

Numba is a JIT compiler for Python that translates a subset of Python and
NumPy code into fast machine code using LLVM. You decorate a plain Python
function with @numba.njit (or @numba.prange for parallel loops) and Numba
compiles it to native code on first call.

Numba's philosophy is "accelerate Python with minimal changes" — the code
looks like regular Python with NumPy, but runs at near-C speed. It supports
automatic parallelization via prange and SIMD vectorization.
"""

import time

import numba
import numpy as np

from .base import BenchmarkResult, BenchmarkSuite


class NumbaBench(BenchmarkSuite):
    name = "Numba"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult:
        flops = 2.0 * M * N * K

        # Use ikj loop order for cache-friendly access to B rows,
        # and parallelize outer loop across cores
        @numba.njit(parallel=True, fastmath=True)
        def matmul(A, B, C):
            for i in numba.prange(A.shape[0]):
                for k in range(A.shape[1]):
                    a_ik = A[i, k]
                    for j in range(B.shape[1]):
                        C[i, j] += a_ik * B[k, j]

        C_out = np.zeros((M, N), dtype=np.float32)

        # Warmup (triggers JIT compilation)
        matmul(A, B, C_out)

        best = float("inf")
        for _ in range(num_iters):
            C_out[:] = 0.0
            t0 = time.perf_counter_ns()
            matmul(A, B, C_out)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Numba",
            device=f"({numba.__version__}, {numba.config.NUMBA_NUM_THREADS} threads)",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_out[0, 0]),
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = 2.0 * M * N * 4

        @numba.njit(parallel=True, fastmath=True)
        def fused_softmax(X, O):
            for i in numba.prange(X.shape[0]):
                # Fused: max, exp-subtract, sum, normalize — all in one pass
                row_max = X[i, 0]
                for j in range(1, X.shape[1]):
                    if X[i, j] > row_max:
                        row_max = X[i, j]
                row_sum = np.float32(0.0)
                for j in range(X.shape[1]):
                    e = np.exp(X[i, j] - row_max)
                    O[i, j] = e
                    row_sum += e
                for j in range(X.shape[1]):
                    O[i, j] = O[i, j] / row_sum

        O_out = np.zeros_like(X)

        # Warmup
        fused_softmax(X, O_out)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            fused_softmax(X, O_out)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Numba",
            device=f"({numba.__version__}, {numba.config.NUMBA_NUM_THREADS} threads)",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_out[0, 0]),
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult:
        bytes_moved = nnz * 8.0 + N * 8.0

        @numba.njit(parallel=True, fastmath=True)
        def csr_spmv(row_ptr, col_idx, vals, x, y):
            for i in numba.prange(y.shape[0]):
                acc = np.float32(0.0)
                for j in range(row_ptr[i], row_ptr[i + 1]):
                    acc += vals[j] * x[col_idx[j]]
                y[i] = acc

        y_out = np.zeros(N, dtype=np.float32)

        # Warmup
        csr_spmv(row_ptr, col_idx, values, x, y_out)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            csr_spmv(row_ptr, col_idx, values, x, y_out)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Numba",
            device=f"({numba.__version__}, {numba.config.NUMBA_NUM_THREADS} threads)",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_out[0]),
        )
