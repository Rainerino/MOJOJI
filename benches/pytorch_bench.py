"""
PyTorch Benchmark Suite (CUDA with CUDAGraph acceleration)

PyTorch is the dominant deep-learning framework, offering both eager-mode
execution and torch.compile for graph-level optimizations. For benchmarking
we use CUDA Graphs (torch.cuda.CUDAGraph) to eliminate CPU launch overhead:
the entire kernel sequence is captured once and replayed with a single
GPU-side submission.
"""

import os
import time

import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

try:
    import torch

    HAS_TORCH_CUDA = torch.cuda.is_available()
except ImportError:
    HAS_TORCH_CUDA = False


def _gpu_info():
    if not HAS_TORCH_CUDA:
        return None
    return torch.cuda.get_device_name(0)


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


class PyTorchBench(BenchmarkSuite):
    name = "PyTorch"

    def _result(self, time_ns, metric_val, check, vram_mb=0.0):
        return BenchmarkResult(
            framework="PyTorch",
            device=f"({_gpu_info()})",
            time_us=time_ns / 1_000,
            metric=metric_val,
            check=check,
            vram_mb=vram_mb,
        )

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        flops = 2.0 * M * N * K

        A_t = torch.tensor(A, device="cuda")
        B_t = torch.tensor(B, device="cuda")
        C_t = torch.empty(M, N, device="cuda", dtype=torch.float32)

        # Warmup
        C_t = torch.mm(A_t, B_t)
        torch.cuda.synchronize()

        # Capture CUDA graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            C_t = torch.mm(A_t, B_t)
        torch.cuda.synchronize()

        vram = (A_t.nbytes + B_t.nbytes + C_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, flops / best, float(C_t[0, 0].cpu()), vram)

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        bytes_moved = 2.0 * M * N * 4

        X_t = torch.tensor(X, device="cuda")
        O_t = torch.empty_like(X_t)

        # Warmup
        O_t = torch.softmax(X_t, dim=1)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            O_t = torch.softmax(X_t, dim=1)
        torch.cuda.synchronize()

        vram = (X_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, bytes_moved / best, float(O_t[0, 0].cpu()), vram)

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        bytes_moved = nnz * 8.0 + N * 8.0

        crow = torch.tensor(row_ptr, device="cuda", dtype=torch.int64)
        col = torch.tensor(col_idx, device="cuda", dtype=torch.int64)
        vals = torch.tensor(values, device="cuda", dtype=torch.float32)
        x_t = torch.tensor(x, device="cuda", dtype=torch.float32)

        sp = torch.sparse_csr_tensor(crow, col, vals, size=(N, N))

        # Warmup
        y = torch.mv(sp, x_t)
        torch.cuda.synchronize()

        # Sparse ops may not be capturable in CUDA graphs — fall back to eager
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            y = torch.mv(sp, x_t)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        vram = (crow.nbytes + col.nbytes + vals.nbytes + x_t.nbytes + y.nbytes) / (1024**2)
        return self._result(best, bytes_moved / best, float(y[0].cpu()), vram)

    # ── 4. FlashAttention (Forward) ──────────────────────────────────────
    def flash_attention(self, Q, K, V, batch, heads, seq_len, head_dim, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        flops = 4.0 * batch * heads * seq_len * seq_len * head_dim

        Q_t = torch.tensor(Q, device="cuda")
        K_t = torch.tensor(K, device="cuda")
        V_t = torch.tensor(V, device="cuda")

        # Warmup — use PyTorch's built-in SDPA which dispatches to FlashAttention-2
        restore = _suppress_output()
        try:
            O_t = torch.nn.functional.scaled_dot_product_attention(Q_t, K_t, V_t)
            torch.cuda.synchronize()
        finally:
            restore()

        # Capture CUDA graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            O_t = torch.nn.functional.scaled_dot_product_attention(Q_t, K_t, V_t)
        torch.cuda.synchronize()

        vram = (Q_t.nbytes + K_t.nbytes + V_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, flops / best, float(O_t[0, 0, 0, 0].cpu()), vram)

    # ── 5. PagedAttention (Decode) ───────────────────────────────────────
    def paged_attention(self, Q, K_cache, V_cache, page_table,
                        num_seqs, heads, context_len, head_dim, page_size,
                        num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        bytes_moved = 2.0 * num_seqs * heads * context_len * head_dim * 4
        pages_per_seq = context_len // page_size

        Q_t = torch.tensor(Q, device="cuda")
        K_c = torch.tensor(K_cache, device="cuda")
        V_c = torch.tensor(V_cache, device="cuda")
        pt = torch.tensor(page_table, device="cuda", dtype=torch.long)
        scale = 1.0 / (head_dim ** 0.5)

        def _paged_attn():
            # Gather KV from non-contiguous pages
            K_g = K_c[pt].reshape(num_seqs, context_len, heads, head_dim).permute(0, 2, 1, 3)
            V_g = V_c[pt].reshape(num_seqs, context_len, heads, head_dim).permute(0, 2, 1, 3)
            # Q: (num_seqs, heads, head_dim) -> (num_seqs, heads, 1, head_dim)
            scores = torch.matmul(Q_t.unsqueeze(2), K_g.transpose(-2, -1)).squeeze(2) * scale
            attn = torch.softmax(scores, dim=-1)
            return torch.matmul(attn.unsqueeze(2), V_g).squeeze(2)

        # Warmup
        O_t = _paged_attn()
        torch.cuda.synchronize()

        # Capture CUDA graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            O_t = _paged_attn()
        torch.cuda.synchronize()

        vram = (Q_t.nbytes + K_c.nbytes + V_c.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, bytes_moved / best, float(O_t[0, 0, 0].cpu()), vram)

    # ── 6. RMSNorm ───────────────────────────────────────────────────────
    def rmsnorm(self, X, weight, M, N, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        bytes_moved = (2.0 * M * N + N) * 4

        X_t = torch.tensor(X, device="cuda")
        W_t = torch.tensor(weight, device="cuda")
        eps = 1e-6

        def _rmsnorm():
            rms = torch.sqrt(torch.mean(X_t * X_t, dim=-1, keepdim=True) + eps)
            return (X_t / rms) * W_t

        # Warmup
        O_t = _rmsnorm()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            O_t = _rmsnorm()
        torch.cuda.synchronize()

        vram = (X_t.nbytes + W_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, bytes_moved / best, float(O_t[0, 0].cpu()), vram)

    # ── 7. SwiGLU ────────────────────────────────────────────────────────
    def swiglu(self, gate, up, M, N, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        bytes_moved = 3.0 * M * N * 4

        gate_t = torch.tensor(gate, device="cuda")
        up_t = torch.tensor(up, device="cuda")

        def _swiglu():
            return torch.nn.functional.silu(gate_t) * up_t

        # Warmup
        O_t = _swiglu()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            O_t = _swiglu()
        torch.cuda.synchronize()

        vram = (gate_t.nbytes + up_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, bytes_moved / best, float(O_t[0, 0].cpu()), vram)

    # ── 8. Conv2D + Bias + ReLU ──────────────────────────────────────────
    def conv2d_bias_relu(self, X, W, bias, batch, in_ch, out_ch,
                         H, W_dim, kH, kW, num_iters) -> BenchmarkResult | None:
        if not HAS_TORCH_CUDA:
            return None
        out_H, out_W = H - kH + 1, W_dim - kW + 1
        flops = 2.0 * batch * out_ch * out_H * out_W * in_ch * kH * kW

        X_t = torch.tensor(X, device="cuda")
        W_t = torch.tensor(W, device="cuda")
        b_t = torch.tensor(bias, device="cuda")

        def _conv_bias_relu():
            out = torch.nn.functional.conv2d(X_t, W_t, bias=b_t)
            return torch.nn.functional.relu(out, inplace=False)

        # Warmup
        restore = _suppress_output()
        try:
            O_t = _conv_bias_relu()
            torch.cuda.synchronize()
        finally:
            restore()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            O_t = _conv_bias_relu()
        torch.cuda.synchronize()

        vram = (X_t.nbytes + W_t.nbytes + b_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            g.replay()
            torch.cuda.synchronize()
            best = min(best, time.perf_counter_ns() - t0)

        return self._result(best, flops / best, float(O_t[0, 0, 0, 0].cpu()), vram)
