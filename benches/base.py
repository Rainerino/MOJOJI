"""
Base class for benchmark suites.

Each framework (NumPy, Taichi, Triton, Mojo) implements this interface,
making it easy to compare both performance AND code readability side-by-side.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class BenchmarkResult:
    """Result from a single benchmark run."""

    framework: str  # e.g. "NumPy", "Triton"
    device: str  # e.g. "(2.4.4)", "(Intel Arc Pro B50)"
    time_us: float  # best time in microseconds
    metric: float  # GFLOPS for GEMM, GB/s for bandwidth tests
    check: float  # correctness checksum (C[0,0] or y[0])
    vram_mb: float = 0.0  # GPU VRAM usage in MB (0 for CPU-only)
    error: str | None = None  # error message if benchmark failed


class BenchmarkSuite(ABC):
    """
    Abstract base class that each framework must implement.

    Subclasses provide three benchmarks:
      1. gemm()     — Dense matrix multiplication (compute-bound)
      2. softmax()  — Fused row-wise softmax (bandwidth-bound)
      3. spmv()     — Sparse matrix-vector multiply in CSR format (scatter-bound)
    """

    name: str = "Unknown"

    @abstractmethod
    def gemm(
        self, A, B, M: int, N: int, K: int, num_iters: int
    ) -> BenchmarkResult:
        """
        Compute C = A @ B for dense float32 matrices.

        Args:
            A: input matrix (M x K), float32
            B: input matrix (K x N), float32
            M, N, K: matrix dimensions
            num_iters: number of timing iterations (report best)

        Returns:
            BenchmarkResult with metric = GFLOPS
        """
        ...

    @abstractmethod
    def softmax(
        self, X, M: int, N: int, num_iters: int
    ) -> BenchmarkResult:
        """
        Compute row-wise softmax: out[i] = exp(x[i] - max) / sum(exp(x - max))

        This should be a FUSED operation — max, exp, sum, normalize in one pass
        per row, without writing intermediate results to main memory.

        Args:
            X: input matrix (M x N), float32
            M, N: matrix dimensions
            num_iters: number of timing iterations (report best)

        Returns:
            BenchmarkResult with metric = GB/s effective bandwidth
        """
        ...

    @abstractmethod
    def spmv(
        self,
        row_ptr,
        col_idx,
        values,
        x,
        N: int,
        nnz: int,
        num_iters: int,
    ) -> BenchmarkResult:
        """
        Compute y = A @ x where A is sparse (CSR format).

        Args:
            row_ptr: CSR row pointers, int32, shape (N+1,)
            col_idx: CSR column indices, int32, shape (nnz,)
            values:  CSR non-zero values, float32, shape (nnz,)
            x:       dense vector, float32, shape (N,)
            N:       matrix dimension (NxN)
            nnz:     total number of non-zeros
            num_iters: number of timing iterations (report best)

        Returns:
            BenchmarkResult with metric = GB/s effective bandwidth
        """
        ...

    # ── LLM-specific benchmarks (optional — default returns None) ─────

    def flash_attention(
        self, Q, K, V, batch: int, heads: int, seq_len: int, head_dim: int,
        num_iters: int,
    ) -> BenchmarkResult | None:
        """
        Fused scaled dot-product attention (FlashAttention forward).

        Computes softmax(Q @ K^T / sqrt(d)) @ V without materializing the
        full N×N attention matrix, using tiling to keep intermediates in SRAM.

        Args:
            Q, K, V: float32 tensors of shape (batch, heads, seq_len, head_dim)
            num_iters: timing iterations

        Returns:
            BenchmarkResult with metric = GFLOPS
        """
        return None

    def paged_attention(
        self, Q, K_cache, V_cache, page_table,
        num_seqs: int, heads: int, context_len: int, head_dim: int,
        page_size: int, num_iters: int,
    ) -> BenchmarkResult | None:
        """
        Paged KV-cache attention decode step.

        Keys/Values are stored in non-contiguous pages to prevent memory
        fragmentation. Tests scattered memory gather and coalescing.

        Args:
            Q:          (num_seqs, heads, head_dim) float32 — single-token queries
            K_cache:    (total_pages, page_size, heads, head_dim) float32
            V_cache:    (total_pages, page_size, heads, head_dim) float32
            page_table: (num_seqs, pages_per_seq) int32
            num_iters:  timing iterations

        Returns:
            BenchmarkResult with metric = GB/s
        """
        return None

    def rmsnorm(
        self, X, weight, M: int, N: int, num_iters: int,
    ) -> BenchmarkResult | None:
        """
        RMSNorm: out = x / sqrt(mean(x^2) + eps) * weight

        Tests fused reduction + normalization across the hidden dimension.

        Args:
            X:      (M, N) float32 input
            weight: (N,) float32 learnable scale
            num_iters: timing iterations

        Returns:
            BenchmarkResult with metric = GB/s
        """
        return None

    def swiglu(
        self, gate, up, M: int, N: int, num_iters: int,
    ) -> BenchmarkResult | None:
        """
        SwiGLU activation: out = SiLU(gate) * up = (gate * sigmoid(gate)) * up

        The standard activation in LLaMA-style models. Tests fused
        element-wise compute and register usage.

        Args:
            gate: (M, N) float32
            up:   (M, N) float32
            num_iters: timing iterations

        Returns:
            BenchmarkResult with metric = GB/s
        """
        return None

    def conv2d_bias_relu(
        self, X, W, bias, batch: int, in_ch: int, out_ch: int,
        H: int, W_dim: int, kH: int, kW: int, num_iters: int,
    ) -> BenchmarkResult | None:
        """
        Conv2D + Bias + ReLU with fused epilogue.

        The classic CNN benchmark: fusing bias addition and ReLU directly
        into the convolution kernel epilogue.

        Args:
            X:    (batch, in_ch, H, W_dim) float32 input
            W:    (out_ch, in_ch, kH, kW) float32 filters
            bias: (out_ch,) float32
            num_iters: timing iterations

        Returns:
            BenchmarkResult with metric = GFLOPS
        """
        return None
