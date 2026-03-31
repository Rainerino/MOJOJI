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

    # ── 4. FlashAttention (Forward) ──────────────────────────────────────
    def flash_attention(self, Q, K, V, batch, heads, seq_len, head_dim, num_iters) -> BenchmarkResult:
        flops = 4.0 * batch * heads * seq_len * seq_len * head_dim
        scale = 1.0 / (head_dim ** 0.5)

        Q_j = jnp.array(Q)
        K_j = jnp.array(K)
        V_j = jnp.array(V)

        @jax.jit
        def attention(q, k, v):
            scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) * scale
            attn = jax.nn.softmax(scores, axis=-1)
            return jnp.matmul(attn, v)

        O = attention(Q_j, K_j, V_j).block_until_ready()
        vram_mb = (Q_j.nbytes + K_j.nbytes + V_j.nbytes + O.nbytes) / (1024**2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = attention(Q_j, K_j, V_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(O[0, 0, 0, 0]),
            vram_mb=vram_mb,
        )

    # ── 5. PagedAttention (Decode) ───────────────────────────────────────
    def paged_attention(self, Q, K_cache, V_cache, page_table,
                        num_seqs, heads, context_len, head_dim, page_size,
                        num_iters) -> BenchmarkResult:
        bytes_moved = 2.0 * num_seqs * heads * context_len * head_dim * 4
        scale = 1.0 / (head_dim ** 0.5)

        Q_j = jnp.array(Q)
        K_j = jnp.array(K_cache)
        V_j = jnp.array(V_cache)
        pt_j = jnp.array(page_table)

        @jax.jit
        def paged_attn(q, kc, vc, pt):
            K_g = kc[pt].reshape(num_seqs, context_len, heads, head_dim)
            K_g = jnp.transpose(K_g, (0, 2, 1, 3))
            V_g = vc[pt].reshape(num_seqs, context_len, heads, head_dim)
            V_g = jnp.transpose(V_g, (0, 2, 1, 3))
            scores = jnp.einsum("shd,shcd->shc", q, K_g) * scale
            attn = jax.nn.softmax(scores, axis=-1)
            return jnp.einsum("shc,shcd->shd", attn, V_g)

        O = paged_attn(Q_j, K_j, V_j, pt_j).block_until_ready()
        vram_mb = (Q_j.nbytes + K_j.nbytes + V_j.nbytes + O.nbytes) / (1024**2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = paged_attn(Q_j, K_j, V_j, pt_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0, 0]),
            vram_mb=vram_mb,
        )

    # ── 6. RMSNorm ───────────────────────────────────────────────────────
    def rmsnorm(self, X, weight, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = (2.0 * M * N + N) * 4

        X_j = jnp.array(X)
        W_j = jnp.array(weight)

        @jax.jit
        def rms_norm(x, w):
            rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
            return (x / rms) * w

        O = rms_norm(X_j, W_j).block_until_ready()
        vram_mb = (X_j.nbytes + W_j.nbytes + O.nbytes) / (1024**2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = rms_norm(X_j, W_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 7. SwiGLU ────────────────────────────────────────────────────────
    def swiglu(self, gate, up, M, N, num_iters) -> BenchmarkResult:
        bytes_moved = 3.0 * M * N * 4

        gate_j = jnp.array(gate)
        up_j = jnp.array(up)

        @jax.jit
        def swiglu_fn(g, u):
            return jax.nn.silu(g) * u

        O = swiglu_fn(gate_j, up_j).block_until_ready()
        vram_mb = (gate_j.nbytes + up_j.nbytes + O.nbytes) / (1024**2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = swiglu_fn(gate_j, up_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O[0, 0]),
            vram_mb=vram_mb,
        )

    # ── 8. Conv2D + Bias + ReLU ──────────────────────────────────────────
    def conv2d_bias_relu(self, X, W, bias, batch, in_ch, out_ch,
                         H, W_dim, kH, kW, num_iters) -> BenchmarkResult:
        out_H, out_W = H - kH + 1, W_dim - kW + 1
        flops = 2.0 * batch * out_ch * out_H * out_W * in_ch * kH * kW

        X_j = jnp.array(X)
        W_j = jnp.array(W)
        b_j = jnp.array(bias)

        @jax.jit
        def conv_bias_relu(x, w, b):
            # JAX conv: lax.conv_general_dilated with NCHW layout
            out = jax.lax.conv_general_dilated(
                x, w, window_strides=(1, 1), padding="VALID",
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            return jax.nn.relu(out + b[None, :, None, None])

        O = conv_bias_relu(X_j, W_j, b_j).block_until_ready()
        vram_mb = (X_j.nbytes + W_j.nbytes + b_j.nbytes + O.nbytes) / (1024**2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O = conv_bias_relu(X_j, W_j, b_j).block_until_ready()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="JAX",
            device=f"({jax.__version__}, {_JAX_DEVICE})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(O[0, 0, 0, 0]),
            vram_mb=vram_mb,
        )
