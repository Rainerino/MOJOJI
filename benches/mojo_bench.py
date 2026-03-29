"""
Mojo Benchmark Suite (imported as a Python module)

Mojo gives you systems-level control over the hardware. Instead of hiding
parallelism behind a decorator, it provides explicit primitives:

  - `parallelize[func](N)` — split work across OS threads
  - SIMD vectors — process 8/16 floats in a single CPU instruction
  - `UnsafePointer` — direct memory access without bounds checking

Unlike the other frameworks, Mojo code is compiled to a native shared library
via `mojo build --emit shared-lib` and loaded into the Python process through
the mojo.importer hook. The kernels live in mojo_kernels.mojo and are called
directly — no subprocess overhead.
"""

import os
import sys

from .base import BenchmarkResult, BenchmarkSuite

# Load the Mojo kernels module via the mojo importer hook
_mojo_kernels = None
_mojo_error = None


def _get_kernels():
    global _mojo_kernels, _mojo_error
    if _mojo_kernels is not None:
        return _mojo_kernels
    if _mojo_error is not None:
        return None
    try:
        # Suppress Mojo compiler stderr noise during compilation
        old_err = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        try:
            import mojo.importer  # registers sys.meta_path hook
            import mojo_kernels

            _mojo_kernels = mojo_kernels
        finally:
            os.dup2(old_err, 2)
            os.close(old_err)
        return _mojo_kernels
    except Exception as e:
        _mojo_error = str(e)
        return None


class MojoBench(BenchmarkSuite):
    name = "Mojo"

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    #
    # See mojo_kernels.mojo bench_gemm():
    #   - `parallelize[compute_row](M)` splits rows across threads
    #   - Manual SIMD: `SIMD[DType.float32, nelts]` for vectorized FMA
    #   - `UnsafePointer.load[width=nelts]` / `.store` for bulk memory ops
    #
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        k = _get_kernels()
        if k is None:
            return None
        r = k.bench_gemm()
        return BenchmarkResult(
            framework="Mojo",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    #
    # See mojo_kernels.mojo bench_softmax():
    #   Each row processed by one parallel worker — max, exp, sum, normalize
    #   all stay in registers without intermediate writes to DRAM.
    #
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_kernels()
        if k is None:
            return None
        r = k.bench_softmax()
        return BenchmarkResult(
            framework="Mojo",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    #
    # See mojo_kernels.mojo bench_spmv():
    #   - `parallelize[compute_row](N)` distributes rows across threads
    #   - Scattered reads from x[col_idx[j]] — irregular access pattern
    #
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        k = _get_kernels()
        if k is None:
            return None
        r = k.bench_spmv()
        return BenchmarkResult(
            framework="Mojo",
            device=f"({r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )
