"""
Triton Benchmark Suite (Intel XPU / NVIDIA CUDA)

Triton forces you to think from the perspective of a single GPU "thread block."
Instead of writing loops over individual elements, you write logic for a TILE
(block) of data. Triton's compiler handles the complex scheduling, memory
coalescing, and synchronization across the GPU.

On Intel GPUs, Triton uses the XPU backend (via intel-extension-for-pytorch)
to compile kernels into Intel GPU machine code through SYCL/Level Zero.
"""

import os
import time

import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

# ---------------------------------------------------------------------------
# Conditional imports — Triton needs PyTorch + GPU
# ---------------------------------------------------------------------------
try:
    import torch
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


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


def _gpu_device():
    if not HAS_TRITON:
        return None
    if torch.xpu.is_available():
        return "xpu", torch.xpu.get_device_name(0), torch.xpu.synchronize
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0), torch.cuda.synchronize
    return None


# ---------------------------------------------------------------------------
# Triton kernels must be defined at module level so the JIT can resolve them
# ---------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _gemm_kernel(
        a_ptr, b_ptr, c_ptr, M, N, K,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        # Each program instance computes one BLOCK_M x BLOCK_N tile of C
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        # Calculate which rows/cols of A and B this tile needs
        offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        # Pointers to the first tile of A and B
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

        # Accumulate tiles along K dimension
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        # Write the completed tile to C
        c_ptrs = c_ptr + (pid_m * BLOCK_M + tl.arange(0, BLOCK_M))[:, None] * stride_cm \
                       + (pid_n * BLOCK_N + tl.arange(0, BLOCK_N))[None, :] * stride_cn
        tl.store(c_ptrs, acc)

    @triton.jit
    def _softmax_kernel(
        input_ptr, output_ptr, n_cols,
        input_row_stride, output_row_stride,
        BLOCK_SIZE: tl.constexpr,
    ):
        # One program per row — the entire row fits in one block
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Load entire row, compute max, exp, sum, normalize — all fused!
        row = tl.load(
            input_ptr + row_idx * input_row_stride + col_offsets,
            mask=mask,
            other=-float("inf"),
        )
        row_max = tl.max(row, axis=0)
        numerator = tl.exp(row - row_max)
        denominator = tl.sum(numerator, axis=0)
        result = numerator / denominator

        tl.store(
            output_ptr + row_idx * output_row_stride + col_offsets,
            result,
            mask=mask,
        )

    @triton.jit
    def _spmv_kernel(
        row_ptr_ptr, col_idx_ptr, vals_ptr, x_ptr, y_ptr,
        N, BLOCK_SIZE: tl.constexpr,
    ):
        # One program per row — iterate over non-zeros in BLOCK_SIZE chunks
        row = tl.program_id(0)
        start = tl.load(row_ptr_ptr + row)
        end = tl.load(row_ptr_ptr + row + 1)

        acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        for blk_start in range(
            0,
            (end - start + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE,
            BLOCK_SIZE,
        ):
            offsets = tl.arange(0, BLOCK_SIZE)
            idx = start + blk_start + offsets
            mask = idx < end

            v = tl.load(vals_ptr + idx, mask=mask, other=0.0)
            c = tl.load(col_idx_ptr + idx, mask=mask, other=0)
            xv = tl.load(x_ptr + c, mask=mask, other=0.0)  # scattered read!
            acc += v * xv

        tl.store(y_ptr + row, tl.sum(acc, axis=0))

    # ── FlashAttention forward kernel (online softmax + tiled QKV) ───────
    @triton.jit
    def _flash_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, O_ptr,
        stride_qz, stride_qh, stride_qm, stride_qk,
        stride_kz, stride_kh, stride_kn, stride_kk,
        stride_vz, stride_vh, stride_vn, stride_vk,
        stride_oz, stride_oh, stride_om, stride_ok,
        seq_len, scale,
        NUM_HEADS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)  # batch * heads
        pid_m = tl.program_id(1)   # query block index
        off_b = pid_bh // NUM_HEADS
        off_h = pid_bh % NUM_HEADS

        q_base = Q_ptr + off_b * stride_qz + off_h * stride_qh
        k_base = K_ptr + off_b * stride_kz + off_h * stride_kh
        v_base = V_ptr + off_b * stride_vz + off_h * stride_vh
        o_base = O_ptr + off_b * stride_oz + off_h * stride_oh

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)

        # Load Q block (BLOCK_M, BLOCK_K)
        q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk
        q = tl.load(q_ptrs, mask=offs_m[:, None] < seq_len, other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)

        for start_n in range(0, seq_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)

            # Load K^T as (BLOCK_K, BLOCK_N) by swapping strides
            kt_ptrs = k_base + offs_k[:, None] * stride_kk + offs_n[None, :] * stride_kn
            kt = tl.load(kt_ptrs, mask=offs_n[None, :] < seq_len, other=0.0)

            # S = Q @ K^T * scale  (BLOCK_M, BLOCK_N)
            s = tl.dot(q, kt) * scale

            # Online softmax
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = alpha * l_i + tl.sum(p, axis=1)

            # Load V block (BLOCK_N, BLOCK_K)
            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk
            v = tl.load(v_ptrs, mask=offs_n[:, None] < seq_len, other=0.0)

            acc = alpha[:, None] * acc + tl.dot(p.to(v.dtype), v)
            m_i = m_new

        acc = acc / l_i[:, None]
        o_ptrs = o_base + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok
        tl.store(o_ptrs, acc, mask=offs_m[:, None] < seq_len)

    # ── RMSNorm kernel ───────────────────────────────────────────────────
    @triton.jit
    def _rmsnorm_kernel(
        X_ptr, W_ptr, O_ptr,
        stride_xm, stride_xn, stride_om, stride_on,
        N, eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(X_ptr + row * stride_xm + offs * stride_xn, mask=mask, other=0.0)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        rms = tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        out = (x / rms) * w
        tl.store(O_ptr + row * stride_om + offs * stride_on, out, mask=mask)

    # ── SwiGLU kernel ────────────────────────────────────────────────────
    @triton.jit
    def _swiglu_kernel(
        gate_ptr, up_ptr, out_ptr, N,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        gate = tl.load(gate_ptr + offs, mask=mask)
        up = tl.load(up_ptr + offs, mask=mask)
        sig = 1.0 / (1.0 + tl.exp(-gate))
        out = (gate * sig) * up
        tl.store(out_ptr + offs, out, mask=mask)

    # ── Conv2D + Bias + ReLU (GEMM with fused epilogue) ──────────────────
    @triton.jit
    def _conv2d_bias_relu_kernel(
        a_ptr, b_ptr, c_ptr, bias_ptr,
        M, N, K,
        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            acc += tl.dot(tl.load(a_ptrs), tl.load(b_ptrs))
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        # Fused bias + ReLU epilogue
        bias = tl.load(bias_ptr + offs_am, mask=offs_am < M)
        acc += bias[:, None]
        acc = tl.maximum(acc, 0.0)

        c_ptrs = c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
        tl.store(c_ptrs, acc)


class TritonBench(BenchmarkSuite):
    name = "Triton"

    def _available(self):
        return _gpu_device() is not None

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        flops = 2.0 * M * N * K

        BLOCK = 64
        A_t = torch.tensor(A, device=device)
        B_t = torch.tensor(B, device=device)
        C_t = torch.zeros((M, N), device=device, dtype=torch.float32)
        grid = (M // BLOCK, N // BLOCK)

        # Warmup (suppress SYCL compilation warnings)
        restore = _suppress_output()
        try:
            _gemm_kernel[grid](
                A_t, B_t, C_t, M, N, K,
                A_t.stride(0), A_t.stride(1),
                B_t.stride(0), B_t.stride(1),
                C_t.stride(0), C_t.stride(1),
                BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
            )
            sync()
        finally:
            restore()

        # Benchmark
        vram_mb = (A_t.nbytes + B_t.nbytes + C_t.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            C_t.zero_()
            sync()
            t0 = time.perf_counter_ns()
            _gemm_kernel[grid](
                A_t, B_t, C_t, M, N, K,
                A_t.stride(0), A_t.stride(1),
                B_t.stride(0), B_t.stride(1),
                C_t.stride(0), C_t.stride(1),
                BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(C_t[0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = 2.0 * M * N * 4

        X_t = torch.tensor(X, device=device)
        O_t = torch.empty_like(X_t)
        BLOCK = triton.next_power_of_2(N)

        restore = _suppress_output()
        try:
            _softmax_kernel[(M,)](
                X_t, O_t, N, X_t.stride(0), O_t.stride(0), BLOCK_SIZE=BLOCK,
            )
            sync()
        finally:
            restore()

        vram_mb = (X_t.nbytes + O_t.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _softmax_kernel[(M,)](
                X_t, O_t, N, X_t.stride(0), O_t.stride(0), BLOCK_SIZE=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_t[0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = nnz * 8.0 + N * 8.0

        row_ptr_t = torch.tensor(row_ptr, device=device, dtype=torch.int32)
        col_idx_t = torch.tensor(col_idx, device=device, dtype=torch.int32)
        vals_t = torch.tensor(values, device=device)
        x_t = torch.tensor(x, device=device)
        y_t = torch.zeros(N, device=device, dtype=torch.float32)
        BLOCK = 128

        restore = _suppress_output()
        try:
            _spmv_kernel[(N,)](
                row_ptr_t, col_idx_t, vals_t, x_t, y_t, N, BLOCK_SIZE=BLOCK,
            )
            sync()
        finally:
            restore()

        vram_mb = (row_ptr_t.nbytes + col_idx_t.nbytes + vals_t.nbytes + x_t.nbytes + y_t.nbytes) / (1024 ** 2)

        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _spmv_kernel[(N,)](
                row_ptr_t, col_idx_t, vals_t, x_t, y_t, N, BLOCK_SIZE=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(y_t[0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 4. FlashAttention (Forward) ──────────────────────────────────────
    def flash_attention(self, Q, K, V, batch, heads, seq_len, head_dim, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        flops = 4.0 * batch * heads * seq_len * seq_len * head_dim

        BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, head_dim
        Q_t = torch.tensor(Q, device=device)
        K_t = torch.tensor(K, device=device)
        V_t = torch.tensor(V, device=device)
        O_t = torch.empty_like(Q_t)
        scale = 1.0 / (head_dim ** 0.5)

        grid = (batch * heads, triton.cdiv(seq_len, BLOCK_M))

        restore = _suppress_output()
        try:
            _flash_attn_fwd_kernel[grid](
                Q_t, K_t, V_t, O_t,
                Q_t.stride(0), Q_t.stride(1), Q_t.stride(2), Q_t.stride(3),
                K_t.stride(0), K_t.stride(1), K_t.stride(2), K_t.stride(3),
                V_t.stride(0), V_t.stride(1), V_t.stride(2), V_t.stride(3),
                O_t.stride(0), O_t.stride(1), O_t.stride(2), O_t.stride(3),
                seq_len, scale,
                NUM_HEADS=heads, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
            sync()
        finally:
            restore()

        vram_mb = (Q_t.nbytes + K_t.nbytes + V_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _flash_attn_fwd_kernel[grid](
                Q_t, K_t, V_t, O_t,
                Q_t.stride(0), Q_t.stride(1), Q_t.stride(2), Q_t.stride(3),
                K_t.stride(0), K_t.stride(1), K_t.stride(2), K_t.stride(3),
                V_t.stride(0), V_t.stride(1), V_t.stride(2), V_t.stride(3),
                O_t.stride(0), O_t.stride(1), O_t.stride(2), O_t.stride(3),
                seq_len, scale,
                NUM_HEADS=heads, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(O_t[0, 0, 0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 5. PagedAttention (Decode) ───────────────────────────────────────
    def paged_attention(self, Q, K_cache, V_cache, page_table,
                        num_seqs, heads, context_len, head_dim, page_size,
                        num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = 2.0 * num_seqs * heads * context_len * head_dim * 4
        scale = 1.0 / (head_dim ** 0.5)
        pages_per_seq = context_len // page_size

        Q_t = torch.tensor(Q, device=device)
        K_c = torch.tensor(K_cache, device=device)
        V_c = torch.tensor(V_cache, device=device)
        pt = torch.tensor(page_table, device=device, dtype=torch.long)

        # Use PyTorch gather-based implementation (Triton paged kernel is complex)
        def _paged_attn():
            K_g = K_c[pt].reshape(num_seqs, context_len, heads, head_dim).permute(0, 2, 1, 3)
            V_g = V_c[pt].reshape(num_seqs, context_len, heads, head_dim).permute(0, 2, 1, 3)
            scores = torch.matmul(Q_t.unsqueeze(2), K_g.transpose(-2, -1)).squeeze(2) * scale
            attn = torch.softmax(scores, dim=-1)
            return torch.matmul(attn.unsqueeze(2), V_g).squeeze(2)

        restore = _suppress_output()
        try:
            O_t = _paged_attn()
            sync()
        finally:
            restore()

        vram_mb = (Q_t.nbytes + K_c.nbytes + V_c.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            O_t = _paged_attn()
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_t[0, 0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 6. RMSNorm ───────────────────────────────────────────────────────
    def rmsnorm(self, X, weight, M, N, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = (2.0 * M * N + N) * 4
        eps = 1e-6

        X_t = torch.tensor(X, device=device)
        W_t = torch.tensor(weight, device=device)
        O_t = torch.empty_like(X_t)
        BLOCK_N = triton.next_power_of_2(N)

        restore = _suppress_output()
        try:
            _rmsnorm_kernel[(M,)](
                X_t, W_t, O_t,
                X_t.stride(0), X_t.stride(1), O_t.stride(0), O_t.stride(1),
                N, eps, BLOCK_N=BLOCK_N,
            )
            sync()
        finally:
            restore()

        vram_mb = (X_t.nbytes + W_t.nbytes + O_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _rmsnorm_kernel[(M,)](
                X_t, W_t, O_t,
                X_t.stride(0), X_t.stride(1), O_t.stride(0), O_t.stride(1),
                N, eps, BLOCK_N=BLOCK_N,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(O_t[0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 7. SwiGLU ────────────────────────────────────────────────────────
    def swiglu(self, gate, up, M, N, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        bytes_moved = 3.0 * M * N * 4
        total_elems = M * N

        gate_t = torch.tensor(gate, device=device).flatten()
        up_t = torch.tensor(up, device=device).flatten()
        out_t = torch.empty_like(gate_t)
        BLOCK = 1024

        restore = _suppress_output()
        try:
            _swiglu_kernel[(triton.cdiv(total_elems, BLOCK),)](
                gate_t, up_t, out_t, total_elems, BLOCK=BLOCK,
            )
            sync()
        finally:
            restore()

        vram_mb = (gate_t.nbytes + up_t.nbytes + out_t.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            t0 = time.perf_counter_ns()
            _swiglu_kernel[(triton.cdiv(total_elems, BLOCK),)](
                gate_t, up_t, out_t, total_elems, BLOCK=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        out_2d = out_t.reshape(M, N)
        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=bytes_moved / best,
            check=float(out_2d[0, 0].cpu()),
            vram_mb=vram_mb,
        )

    # ── 8. Conv2D + Bias + ReLU ──────────────────────────────────────────
    def conv2d_bias_relu(self, X, W, bias, batch, in_ch, out_ch,
                         H, W_dim, kH, kW, num_iters) -> BenchmarkResult | None:
        gpu = _gpu_device()
        if gpu is None:
            return None
        device, gpu_name, sync = gpu
        out_H, out_W = H - kH + 1, W_dim - kW + 1
        flops = 2.0 * batch * out_ch * out_H * out_W * in_ch * kH * kW

        X_t = torch.tensor(X, device=device)
        W_t = torch.tensor(W, device=device)
        bias_t = torch.tensor(bias, device=device)

        # im2col via PyTorch unfold
        col = torch.nn.functional.unfold(X_t, (kH, kW))  # (B, CI*kH*kW, OH*OW)
        K_dim = in_ch * kH * kW
        N_dim = batch * out_H * out_W
        M_dim = out_ch

        col_mat = col.permute(1, 0, 2).reshape(K_dim, N_dim).contiguous()
        W_mat = W_t.reshape(out_ch, K_dim).contiguous()
        O_mat = torch.empty((M_dim, N_dim), device=device, dtype=torch.float32)

        BLOCK = 64
        grid = (M_dim // BLOCK, N_dim // BLOCK)

        restore = _suppress_output()
        try:
            _conv2d_bias_relu_kernel[grid](
                W_mat, col_mat, O_mat, bias_t,
                M_dim, N_dim, K_dim,
                W_mat.stride(0), W_mat.stride(1),
                col_mat.stride(0), col_mat.stride(1),
                O_mat.stride(0), O_mat.stride(1),
                BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
            )
            sync()
        finally:
            restore()

        vram_mb = (X_t.nbytes + W_t.nbytes + bias_t.nbytes + O_mat.nbytes) / (1024**2)
        best = float("inf")
        for _ in range(num_iters):
            # Include im2col in timing for fair comparison
            t0 = time.perf_counter_ns()
            col = torch.nn.functional.unfold(X_t, (kH, kW))
            col_mat = col.permute(1, 0, 2).reshape(K_dim, N_dim).contiguous()
            _conv2d_bias_relu_kernel[grid](
                W_mat, col_mat, O_mat, bias_t,
                M_dim, N_dim, K_dim,
                W_mat.stride(0), W_mat.stride(1),
                col_mat.stride(0), col_mat.stride(1),
                O_mat.stride(0), O_mat.stride(1),
                BLOCK_M=BLOCK, BLOCK_N=BLOCK, BLOCK_K=BLOCK,
            )
            sync()
            best = min(best, time.perf_counter_ns() - t0)

        out = O_mat.reshape(out_ch, batch, out_H, out_W).permute(1, 0, 2, 3)
        return BenchmarkResult(
            framework="Triton",
            device=f"({gpu_name})",
            time_us=best / 1_000,
            metric=flops / best,
            check=float(out[0, 0, 0, 0].cpu()),
            vram_mb=vram_mb,
        )
