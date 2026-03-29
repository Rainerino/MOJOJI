"""
JAX Benchmark Suite

JAX is Google's functional array computation library with automatic
differentiation and XLA compilation. When you call a function decorated
with @jax.jit, JAX traces the computation graph and compiles it via XLA
into optimized machine code for CPU, GPU, or TPU.

JAX's philosophy is "write math, not kernels" — you express operations as
pure functions on arrays, and the XLA compiler handles tiling, fusion,
vectorization, and parallelism automatically.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

_JAX_DEVICE = str(jax.devices()[0])


class JAXBench(BenchmarkSuite):
    name = "JAX"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult:
        flops = 2.0 * M * N * K

        A_j = jnp.array(A)
        B_j = jnp.array(B)

        # JIT-compiled matmul
        @jax.jit
        def matmul(a, b):
            return a @ b

        # Warmup (triggers XLA compilation)
        C = matmul(A_j, B_j).block_until_ready()

        vram_mb = (A_j.nbytes + B_j.nbytes + C.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            C = matmul(A_j, B_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = 2.0 * M * N * 4

        X_j = jnp.array(X)

        # XLA automatically fuses the max/exp/sum/divide into one kernel
        @jax.jit
        def fused_softmax(x):
            return jax.nn.softmax(x, axis=1)

        # Warmup
        O = fused_softmax(X_j).block_until_ready()

        vram_mb = (X_j.nbytes + O.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = fused_softmax(X_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult:
        bytes_moved = nnz * 8.0 + N * 8.0

        # JAX has native sparse support via jax.experimental.sparse
        from jax.experimental import sparse as jsparse

        # Build JAX BCSR matrix from CSR arrays
        sp = jsparse.BCSR.from_scipy_sparse(
            __import__("scipy").sparse.csr_matrix(
                (values, col_idx, row_ptr), shape=(N, N)
            )
        )
        x_j = jnp.array(x)

        @jax.jit
        def spmv_fn(mat, vec):
            return mat @ vec

        # Warmup
        y = spmv_fn(sp, x_j).block_until_ready()

        vram_mb = (sp.data.nbytes + sp.indices.nbytes + x_j.nbytes + y.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            y = spmv_fn(sp, x_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y[0]),
            vram_mb=vram_mb,
        )
