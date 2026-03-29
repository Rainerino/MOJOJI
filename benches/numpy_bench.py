"""
NumPy / SciPy Benchmark Suite

NumPy delegates heavy lifting to optimized BLAS libraries (OpenBLAS or MKL)
under the hood. The user writes clean, high-level array expressions and gets
near-C performance for free — but has no control over tiling, vectorization,
or parallelism.
"""

import time

import numpy as np
import scipy.sparse

from .base import BenchmarkResult, BenchmarkSuite


class NumPyBench(BenchmarkSuite):
    name = "NumPy"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult:
        flops = 2.0 * M * N * K

        # Warmup
        _ = A @ B

        # Benchmark
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            C = A @ B
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=flops / best,  # GFLOPS
            check=float(C[0, 0]),
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = 2.0 * M * N * 4  # read X + write output

        def _softmax(x):
            mx = x.max(axis=1, keepdims=True)
            e = np.exp(x - mx)
            return e / e.sum(axis=1, keepdims=True)

        # Warmup
        _ = _softmax(X)

        # Benchmark
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = _softmax(X)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=bytes_moved / best,  # GB/s
            check=float(O[0, 0]),
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult:
        bytes_moved = nnz * 8.0 + N * 8.0  # vals+col_idx per nnz + x+y

        # Build SciPy CSR matrix
        csr = scipy.sparse.csr_matrix((values, col_idx, row_ptr), shape=(N, N))

        # Warmup
        _ = csr @ x

        # Benchmark
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            y = csr @ x
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy/SciPy",
            device=f"(scipy {scipy.__version__})",
            time_us=best / 1_000,
            metric=bytes_moved / best,  # GB/s
            check=float(y[0]),
        )
