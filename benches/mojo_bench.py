"""
Mojo Benchmark Suites (CPU and GPU, imported as Python modules)

Mojo gives you systems-level control over the hardware with explicit primitives:

  CPU: `parallelize[func](N)` + SIMD vectors + UnsafePointer
  GPU: `DeviceContext` + `LayoutTensor` + `enqueue_function`

Mojo code is compiled to a native shared library via `mojo build --emit
shared-lib` and loaded into the Python process through the mojo.importer hook.
"""

import os
import sys

from .base import BenchmarkResult, BenchmarkSuite

# Add benches/ dir to sys.path so mojo.importer can find .mojo files here
_benches_dir = os.path.dirname(os.path.abspath(__file__))
if _benches_dir not in sys.path:
    sys.path.insert(0, _benches_dir)


# ── Lazy loaders for Mojo kernel modules ─────────────────────────────────

def _suppress_stderr():
    """Redirect stderr to /dev/null; return a restore function."""
    old_err = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    os.close(devnull)

    def restore():
        os.dup2(old_err, 2)
        os.close(old_err)

    return restore


_mojo_cpu_kernels = None
_mojo_cpu_error = None


def _get_cpu_kernels():
    global _mojo_cpu_kernels, _mojo_cpu_error
    if _mojo_cpu_kernels is not None:
        return _mojo_cpu_kernels
    if _mojo_cpu_error is not None:
        return None
    try:
        restore = _suppress_stderr()
        try:
            import mojo.importer  # registers sys.meta_path hook
            import mojo_kernels

            _mojo_cpu_kernels = mojo_kernels
        finally:
            restore()
        return _mojo_cpu_kernels
    except Exception as e:
        _mojo_cpu_error = str(e)
        return None


_mojo_gpu_kernels = None
_mojo_gpu_error = None


def _get_gpu_kernels():
    global _mojo_gpu_kernels, _mojo_gpu_error
    if _mojo_gpu_kernels is not None:
        return _mojo_gpu_kernels
    if _mojo_gpu_error is not None:
        return None
    try:
        restore = _suppress_stderr()
        try:
            import mojo.importer  # registers sys.meta_path hook
            import mojo_kernels_gpu

            # Check if GPU is actually available
            if not mojo_kernels_gpu.has_gpu():
                _mojo_gpu_error = "no GPU accelerator available"
                return None
            _mojo_gpu_kernels = mojo_kernels_gpu
        finally:
            restore()
        return _mojo_gpu_kernels
    except Exception as e:
        _mojo_gpu_error = str(e)
        return None


# ── Mojo CPU Benchmark ───────────────────────────────────────────────────

class MojoCPUBench(BenchmarkSuite):
    name = "Mojo CPU"

    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_gemm()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_softmax()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_spmv()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"({r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def flash_attention(self, Q, K, V, batch, heads, seq_len, head_dim, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_flash_attention()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def paged_attention(self, Q, K_cache, V_cache, page_table,
                        num_seqs, heads, context_len, head_dim, page_size,
                        num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_paged_attention()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"({r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def rmsnorm(self, X, weight, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_rmsnorm()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def swiglu(self, gate, up, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_swiglu()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )

    def conv2d_bias_relu(self, X, W, bias, batch, in_ch, out_ch,
                         H, W_dim, kH, kW, num_iters) -> BenchmarkResult | None:
        k = _get_cpu_kernels()
        if k is None:
            return None
        r = k.bench_conv2d_bias_relu()
        return BenchmarkResult(
            framework="Mojo CPU",
            device=f"(SIMD={r['simd_width']}, {r['cores']} cores)",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
        )


# ── Mojo GPU Benchmark ───────────────────────────────────────────────────

class MojoGPUBench(BenchmarkSuite):
    name = "Mojo GPU"

    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_gemm_gpu()
        vram_mb = (M * K + K * N + M * N) * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_softmax_gpu()
        vram_mb = 2 * M * N * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_spmv_gpu()
        vram_mb = ((N + 1) * 4 + nnz * 4 + nnz * 4 + N * 4 + N * 4) / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def flash_attention(self, Q, K, V, batch, heads, seq_len, head_dim, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_flash_attention_gpu()
        vram_mb = 4 * batch * heads * seq_len * head_dim * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def paged_attention(self, Q, K_cache, V_cache, page_table,
                        num_seqs, heads, context_len, head_dim, page_size,
                        num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_paged_attention_gpu()
        vram_mb = 2 * num_seqs * heads * context_len * head_dim * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def rmsnorm(self, X, weight, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_rmsnorm_gpu()
        vram_mb = (2 * M * N + N) * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def swiglu(self, gate, up, M, N, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_swiglu_gpu()
        vram_mb = 3 * M * N * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )

    def conv2d_bias_relu(self, X, W, bias, batch, in_ch, out_ch,
                         H, W_dim, kH, kW, num_iters) -> BenchmarkResult | None:
        k = _get_gpu_kernels()
        if k is None:
            return None
        r = k.bench_conv2d_bias_relu_gpu()
        out_H, out_W = H - kH + 1, W_dim - kW + 1
        vram_mb = (batch * in_ch * H * W_dim + out_ch * in_ch * kH * kW + out_ch + batch * out_ch * out_H * out_W) * 4 / (1024 ** 2)
        return BenchmarkResult(
            framework="Mojo GPU",
            device=f"({r['device_name']})",
            time_us=float(r["time_us"]),
            metric=float(r["metric"]),
            check=float(r["check"]),
            vram_mb=vram_mb,
        )
