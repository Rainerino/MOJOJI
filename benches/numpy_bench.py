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

    # ── 4. FlashAttention (naive — materializes full N×N matrix) ─────────
    def flash_attention(self, Q, K, V, batch, heads, seq_len, head_dim, num_iters) -> BenchmarkResult:
        flops = 4.0 * batch * heads * seq_len * seq_len * head_dim
        scale = 1.0 / np.sqrt(head_dim)

        def _attention(Q, K, V):
            scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale
            mx = scores.max(axis=-1, keepdims=True)
            e = np.exp(scores - mx)
            attn = e / e.sum(axis=-1, keepdims=True)
            return np.matmul(attn, V)

        _ = _attention(Q, K, V)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = _attention(Q, K, V)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(O[0, 0, 0, 0]),
        )

    # ── 5. PagedAttention (decode) ───────────────────────────────────────
    def paged_attention(self, Q, K_cache, V_cache, page_table,
                        num_seqs, heads, context_len, head_dim, page_size,
                        num_iters) -> BenchmarkResult:
        bytes_moved = 2.0 * num_seqs * heads * context_len * head_dim * 4
        scale = 1.0 / np.sqrt(head_dim)

        def _paged_attn():
            # Gather from non-contiguous pages
            K_g = K_cache[page_table].reshape(num_seqs, context_len, heads, head_dim)
            K_g = K_g.transpose(0, 2, 1, 3)  # (seqs, heads, ctx, dim)
            V_g = V_cache[page_table].reshape(num_seqs, context_len, heads, head_dim)
            V_g = V_g.transpose(0, 2, 1, 3)
            # scores: (seqs, heads, ctx)
            scores = np.einsum("shd,shcd->shc", Q, K_g) * scale
            mx = scores.max(axis=-1, keepdims=True)
            e = np.exp(scores - mx)
            attn = e / e.sum(axis=-1, keepdims=True)
            return np.einsum("shc,shcd->shd", attn, V_g)

        _ = _paged_attn()

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = _paged_attn()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0, 0]),
        )

    # ── 6. RMSNorm ───────────────────────────────────────────────────────
    def rmsnorm(self, X, weight, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = (2.0 * M * N + N) * 4
        eps = 1e-6

        def _rmsnorm(x, w):
            rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            return (x / rms) * w

        _ = _rmsnorm(X, weight)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = _rmsnorm(X, weight)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0]),
        )

    # ── 7. SwiGLU ────────────────────────────────────────────────────────
    def swiglu(self, gate, up, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = 3.0 * M * N * 4

        def _swiglu(g, u):
            sig = 1.0 / (1.0 + np.exp(-g))
            return (g * sig) * u

        _ = _swiglu(gate, up)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = _swiglu(gate, up)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0]),
        )

    # ── 8. Conv2D + Bias + ReLU ──────────────────────────────────────────
    def conv2d_bias_relu(self, X, W, bias, batch, in_ch, out_ch,
                         H, W_dim, kH, kW, num_iters) -> BenchmarkResult:
        out_H, out_W = H - kH + 1, W_dim - kW + 1
        flops = 2.0 * batch * out_ch * out_H * out_W * in_ch * kH * kW

        def _conv2d_bias_relu(X, W, bias):
            # im2col
            K_dim = in_ch * kH * kW
            col = np.empty((batch, K_dim, out_H * out_W), dtype=np.float32)
            idx = 0
            for c in range(in_ch):
                for i in range(kH):
                    for j in range(kW):
                        col[:, idx] = X[:, c, i:i + out_H, j:j + out_W].reshape(batch, -1)
                        idx += 1
            # GEMM + bias + ReLU
            W_mat = W.reshape(out_ch, K_dim)
            out = np.matmul(W_mat[None], col)  # (1, CO, K) @ (B, K, HW) -> (B, CO, HW)
            out += bias[None, :, None]
            return np.maximum(out, 0).reshape(batch, out_ch, out_H, out_W)

        _ = _conv2d_bias_relu(X, W, bias)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = _conv2d_bias_relu(X, W, bias)
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="NumPy",
            device=f"({np.__version__})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(O[0, 0, 0, 0]),
        )
