"""
GPU/CPU Compute Benchmark Suite

Runs three benchmark types across four frameworks to showcase their distinct
approaches to parallel programming:

  1. Dense GEMM      — compute throughput & memory tiling
  2. Fused Softmax   — memory bandwidth & kernel fusion
  3. Sparse MatVec   — scattered memory access & coalescing

Each framework lives in its own file under benches/, making it easy to compare
the code side-by-side and see how each one expresses the same algorithm.
"""

import gc
import os
import platform
import sys

# Prevent JAX from pre-allocating all GPU memory (lets other frameworks use it)
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
# Suppress Taichi's startup banner before importing it
os.environ["TI_LOG_LEVEL"] = "error"

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from benches import (
    BenchmarkResult,
    JAXBench,
    JuliaBench,
    MojoCPUBench,
    MojoGPUBench,
    NumbaBench,
    NumPyBench,
    PyTorchBench,
    SYCLBench,
    TaichiBench,
    TritonBench,
    WarpBench,
)

console = Console()
NUM_ITERS = 50
NUM_ROUNDS = 3


# ═══════════════════════════════════════════════════════════════════════════
# Hardware detection
# ═══════════════════════════════════════════════════════════════════════════
def _detect_hardware() -> str:
    lines = []
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    lines.append(f"CPU: {line.split(':')[1].strip()}")
                    break
    except Exception:
        lines.append(f"CPU: {platform.processor() or 'unknown'}")
    try:
        import torch

        if torch.xpu.is_available():
            for i in range(torch.xpu.device_count()):
                lines.append(f"GPU: {torch.xpu.get_device_name(i)} (XPU)")
        elif torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                lines.append(f"GPU: {torch.cuda.get_device_name(i)} (CUDA)")
    except ImportError:
        pass
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Test data (deterministic, shared across all frameworks)
# ═══════════════════════════════════════════════════════════════════════════
GEMM_M, GEMM_N, GEMM_K = 2048, 2048, 2048
GEMM_FLOPS = 2.0 * GEMM_M * GEMM_N * GEMM_K

SM_M, SM_N = 8192, 8192
_i = np.arange(SM_M)[:, None]
_j = np.arange(SM_N)[None, :]
X_sm = ((_i * 7 + _j * 3) % 100 - 50).astype(np.float32) * 0.01

SP_N = 1_000_000
SP_NNZ_PER_ROW = 200
SP_TOTAL_NNZ = SP_N * SP_NNZ_PER_ROW
del _i, _j


def _make_gemm_inputs():
    # Use low-range integer residues to avoid multi-GB temporary int64 buffers
    # while materializing the ~8 GiB A/B/C GEMM working set.
    a_row = (np.arange(GEMM_M, dtype=np.int32) % 7).astype(np.uint8)[:, None]
    a_col = (np.arange(GEMM_K, dtype=np.int32) % 7).astype(np.uint8)[None, :]
    A = ((a_row + a_col) % 7).astype(np.float32)
    A *= 0.1

    b_row = ((np.arange(GEMM_K, dtype=np.int32) * 2) % 5).astype(np.uint8)[:, None]
    b_col = (np.arange(GEMM_N, dtype=np.int32) % 5).astype(np.uint8)[None, :]
    B = ((b_row + b_col) % 5).astype(np.float32)
    B *= 0.1
    return A, B


def _make_spmv_inputs():
    sp_row_ptr = (np.arange(SP_N + 1, dtype=np.int64) * SP_NNZ_PER_ROW).astype(np.int32)
    sp_col_idx = np.empty(SP_TOTAL_NNZ, dtype=np.int32)
    sp_values = np.empty(SP_TOTAL_NNZ, dtype=np.float32)
    sp_x = ((np.arange(SP_N, dtype=np.int32) % 10 + 1).astype(np.float32) * 0.1)

    chunk_rows = 16_384
    col_offsets = (
        np.arange(SP_NNZ_PER_ROW, dtype=np.int64) * (SP_N // SP_NNZ_PER_ROW)
    ) % SP_N
    val_offsets = np.arange(SP_NNZ_PER_ROW, dtype=np.int64)[None, :]

    for start in range(0, SP_N, chunk_rows):
        end = min(start + chunk_rows, SP_N)
        rows = np.arange(start, end, dtype=np.int64)[:, None]
        sl = slice(start * SP_NNZ_PER_ROW, end * SP_NNZ_PER_ROW)

        col_chunk = ((rows * 7 + col_offsets) % SP_N).astype(np.int32)
        val_chunk = (((rows + val_offsets) % 5 + 1) * 0.1).astype(np.float32)
        sp_col_idx[sl] = col_chunk.reshape(-1)
        sp_values[sl] = val_chunk.reshape(-1)

    return sp_row_ptr, sp_col_idx, sp_values, sp_x

# ── 4. FlashAttention test data ──────────────────────────────────────
FA_BATCH, FA_HEADS, FA_SEQ, FA_DIM = 2, 8, 1024, 64
FA_FLOPS = 4.0 * FA_BATCH * FA_HEADS * FA_SEQ * FA_SEQ * FA_DIM
_n_fa = FA_BATCH * FA_HEADS * FA_SEQ * FA_DIM
_idx_fa = np.arange(_n_fa, dtype=np.float32)
Q_fa = ((_idx_fa % 7) * 0.01).reshape(FA_BATCH, FA_HEADS, FA_SEQ, FA_DIM)
K_fa = (((_idx_fa * 3 + 1) % 7) * 0.01).reshape(FA_BATCH, FA_HEADS, FA_SEQ, FA_DIM)
V_fa = (((_idx_fa * 5 + 2) % 7) * 0.01).reshape(FA_BATCH, FA_HEADS, FA_SEQ, FA_DIM)
del _idx_fa

# ── 5. PagedAttention test data ──────────────────────────────────────
PA_NSEQS, PA_HEADS, PA_CTX, PA_DIM, PA_PAGESZ = 8, 8, 2048, 64, 16
PA_PAGES_PER_SEQ = PA_CTX // PA_PAGESZ          # 128
PA_TOTAL_PAGES = PA_NSEQS * PA_PAGES_PER_SEQ    # 1024
PA_BYTES = 2.0 * PA_NSEQS * PA_HEADS * PA_CTX * PA_DIM * 4

# Deterministic shuffled page table (non-contiguous memory access)
_rng_pa = np.random.default_rng(42)
pa_page_table = _rng_pa.permutation(PA_TOTAL_PAGES).reshape(
    PA_NSEQS, PA_PAGES_PER_SEQ,
).astype(np.int32)

_n_kv = PA_TOTAL_PAGES * PA_PAGESZ * PA_HEADS * PA_DIM
_idx_kv = np.arange(_n_kv, dtype=np.float32)
K_pa = ((_idx_kv % 7) * 0.01).reshape(PA_TOTAL_PAGES, PA_PAGESZ, PA_HEADS, PA_DIM)
V_pa = (((_idx_kv * 3 + 1) % 7) * 0.01).reshape(PA_TOTAL_PAGES, PA_PAGESZ, PA_HEADS, PA_DIM)
del _idx_kv

_n_q = PA_NSEQS * PA_HEADS * PA_DIM
_idx_q = np.arange(_n_q, dtype=np.float32)
Q_pa = ((_idx_q % 5) * 0.01).reshape(PA_NSEQS, PA_HEADS, PA_DIM)
del _idx_q

# ── 6. RMSNorm test data ────────────────────────────────────────────
RN_M, RN_N = 4096, 4096
RN_BYTES = (2.0 * RN_M * RN_N + RN_N) * 4

_i_rn = np.arange(RN_M)[:, None]
_j_rn = np.arange(RN_N)[None, :]
X_rn = ((_i_rn * 3 + _j_rn * 7) % 100 - 50).astype(np.float32) * 0.01
W_rn = ((np.arange(RN_N) % 10 + 1) * 0.1).astype(np.float32)
del _i_rn, _j_rn

# ── 7. SwiGLU test data ─────────────────────────────────────────────
SG_M, SG_N = 4096, 4096
SG_BYTES = 3.0 * SG_M * SG_N * 4

_i_sg = np.arange(SG_M)[:, None]
_j_sg = np.arange(SG_N)[None, :]
gate_sg = ((_i_sg * 5 + _j_sg * 3) % 100 - 50).astype(np.float32) * 0.01
up_sg = ((_i_sg * 7 + _j_sg * 2) % 100 - 50).astype(np.float32) * 0.01
del _i_sg, _j_sg

# ── 8. Conv2D + Bias + ReLU test data ───────────────────────────────
CV_B, CV_CI, CV_CO = 8, 64, 128
CV_H, CV_W, CV_KH, CV_KW = 58, 58, 3, 3
CV_OH, CV_OW = CV_H - CV_KH + 1, CV_W - CV_KW + 1    # 56, 56
CV_FLOPS = 2.0 * CV_B * CV_CO * CV_OH * CV_OW * CV_CI * CV_KH * CV_KW

_rng_cv = np.random.default_rng(123)
X_cv = (_rng_cv.standard_normal((CV_B, CV_CI, CV_H, CV_W)) * 0.01).astype(np.float32)
W_cv = (_rng_cv.standard_normal((CV_CO, CV_CI, CV_KH, CV_KW)) * 0.01).astype(np.float32)
bias_cv = (_rng_cv.standard_normal(CV_CO) * 0.01).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# Result display
# ═══════════════════════════════════════════════════════════════════════════
def _show_results(title: str, results: list[BenchmarkResult], metric_unit: str):
    table = Table(title=title, show_lines=True, title_style="bold")
    table.add_column("Framework", style="bold", min_width=14)
    table.add_column("Device", min_width=18)
    table.add_column("Time", justify="right", min_width=12)
    table.add_column(metric_unit, justify="right", min_width=10)
    table.add_column("VRAM", justify="right", min_width=10)
    table.add_column("vs NumPy", justify="right", min_width=10)
    table.add_column("Check", justify="right", min_width=12)

    valid = [r for r in results if r.time_us > 0 and r.error is None]
    if not valid:
        console.print(f"  [dim]No results for {title}[/]")
        return

    baseline_us = results[0].time_us if results[0].time_us > 0 else 1.0
    fastest = min(valid, key=lambda r: r.time_us)

    for r in sorted(valid, key=lambda r: r.time_us):
        speedup = baseline_us / r.time_us
        time_str = f"{r.time_us:,.0f} us"
        metric_str = f"{r.metric:.2f}"
        speedup_str = f"{speedup:.2f}x"
        vram_str = f"{r.vram_mb:.1f} MB" if r.vram_mb > 0 else "—"
        style = "bold green" if r is fastest else ""

        table.add_row(
            Text(r.framework, style=style),
            Text(r.device, style=style),
            Text(time_str, style=style),
            Text(metric_str, style=style),
            Text(vram_str, style=style),
            Text(speedup_str, style=style),
            f"{r.check:.4f}",
        )

    console.print(table)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    hw_info = _detect_hardware()
    console.print(
        Panel(
            "[bold]Compute Benchmark Suite[/]\n"
            "[dim]GEMM | Softmax | SpMV | FlashAttn | PagedAttn | RMSNorm | SwiGLU | Conv2D[/]\n"
            f"[dim]Best of {NUM_ITERS} iters x {NUM_ROUNDS} rounds per test[/]\n"
            f"\n[dim]{hw_info}[/]",
            title="benchmark suite",
            border_style="bright_blue",
        )
    )

    suites = [
        cls()
        for cls in [
            NumPyBench, NumbaBench, JAXBench, TaichiBench,
            MojoCPUBench, MojoGPUBench, PyTorchBench, TritonBench,
            WarpBench, SYCLBench, JuliaBench,
        ]
        if cls is not None
    ]
    colors = {
        "NumPy": "cyan", "Numba": "blue", "JAX": "red",
        "Taichi": "green", "Mojo CPU": "magenta", "Mojo GPU": "bright_magenta",
        "PyTorch": "bright_red", "Triton": "yellow", "Warp": "bright_yellow",
        "SYCL": "bright_cyan", "Julia": "bright_green",
    }

    def _run_bench(label, description, bench_fn):
        """Run all suites for NUM_ROUNDS rounds, keeping the best result per suite."""
        console.print(f"  [dim]{description}[/]")
        best_results: dict[str, BenchmarkResult] = {}
        total = NUM_ROUNDS * len(suites)
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.fields[status]}", markup=True),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task(label, total=total, status="")
            for round_idx in range(NUM_ROUNDS):
                for suite in suites:
                    color = colors.get(suite.name, "white")
                    progress.update(
                        task,
                        status=f"Round {round_idx + 1}/{NUM_ROUNDS} [{color}]{suite.name}[/]",
                    )
                    try:
                        # Suppress any C++ runtime stdout noise
                        old_stdout = os.dup(1)
                        devnull = os.open(os.devnull, os.O_WRONLY)
                        os.dup2(devnull, 1)
                        os.close(devnull)
                        try:
                            r = bench_fn(suite)
                        finally:
                            os.dup2(old_stdout, 1)
                            os.close(old_stdout)
                        if r is not None:
                            prev = best_results.get(suite.name)
                            if prev is None or r.time_us < prev.time_us:
                                best_results[suite.name] = r
                    except Exception:
                        pass
                    progress.advance(task)
        return list(best_results.values())

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    A_gemm, B_gemm = _make_gemm_inputs()
    console.print(Rule(
        f"[bold]1. Dense GEMM[/]  [dim]({GEMM_M}x{GEMM_K}) @ ({GEMM_K}x{GEMM_N}), "
        f"float32, {GEMM_FLOPS/1e9:.1f}G FLOPs[/]",
        style="cyan",
    ))
    gemm_results = _run_bench(
        "GEMM",
        f"C = A @ B — dense matrix multiply measuring compute throughput",
        lambda s: s.gemm(A_gemm, B_gemm, GEMM_M, GEMM_N, GEMM_K, NUM_ITERS),
    )
    _show_results("Dense GEMM — Compute Throughput", gemm_results, "GFLOPS")
    del A_gemm, B_gemm
    gc.collect()

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    sm_bytes = 2.0 * SM_M * SM_N * 4
    console.print(Rule(
        f"[bold]2. Fused Softmax[/]  [dim]{SM_M}x{SM_N} matrix, "
        f"float32, {sm_bytes/1e6:.0f}MB moved[/]",
        style="green",
    ))
    sm_results = _run_bench(
        "Softmax",
        "out[i] = exp(x[i] - max) / Σexp(x - max) — fused row-wise softmax measuring memory bandwidth",
        lambda s: s.softmax(X_sm, SM_M, SM_N, NUM_ITERS),
    )
    _show_results("Fused Softmax — Memory Bandwidth", sm_results, "GB/s")

    # ── 3. Sparse MatVec ─────────────────────────────────────────────────
    sp_row_ptr, sp_col_idx, sp_values, sp_x = _make_spmv_inputs()
    console.print(Rule(
        f"[bold]3. Sparse MatVec (CSR)[/]  [dim]{SP_N:,}x{SP_N:,}, "
        f"{SP_NNZ_PER_ROW} nnz/row ({SP_TOTAL_NNZ/1e6:.0f}M nnz), float32[/]",
        style="magenta",
    ))
    sp_results = _run_bench(
        "SpMV",
        "y = A·x (CSR format) — sparse matrix-vector product measuring scattered memory access",
        lambda s: s.spmv(sp_row_ptr, sp_col_idx, sp_values, sp_x, SP_N, SP_TOTAL_NNZ, NUM_ITERS),
    )
    _show_results("Sparse MatVec — Scattered Memory Access", sp_results, "GB/s")
    del sp_row_ptr, sp_col_idx, sp_values, sp_x
    gc.collect()

    # ── 4. FlashAttention ────────────────────────────────────────────────
    console.print(Rule(
        f"[bold]4. FlashAttention[/]  [dim]batch={FA_BATCH}, heads={FA_HEADS}, "
        f"seq={FA_SEQ}, dim={FA_DIM}, {FA_FLOPS/1e9:.1f}G FLOPs[/]",
        style="red",
    ))
    fa_results = _run_bench(
        "FlashAttn",
        "softmax(Q·K^T/√d)·V — fused tiled attention keeping intermediates in SRAM",
        lambda s: s.flash_attention(Q_fa, K_fa, V_fa, FA_BATCH, FA_HEADS, FA_SEQ, FA_DIM, NUM_ITERS),
    )
    _show_results("FlashAttention — SRAM Tiling & Thread Sync", fa_results, "GFLOPS")

    # ── 5. PagedAttention ────────────────────────────────────────────────
    console.print(Rule(
        f"[bold]5. PagedAttention[/]  [dim]{PA_NSEQS} seqs, ctx={PA_CTX}, "
        f"page_size={PA_PAGESZ}, {PA_BYTES/1e6:.0f}MB KV cache[/]",
        style="bright_red",
    ))
    pa_results = _run_bench(
        "PagedAttn",
        "Decode attention with non-contiguous paged KV cache — scattered memory gather",
        lambda s: s.paged_attention(Q_pa, K_pa, V_pa, pa_page_table,
                                    PA_NSEQS, PA_HEADS, PA_CTX, PA_DIM, PA_PAGESZ, NUM_ITERS),
    )
    _show_results("PagedAttention — Non-Contiguous Memory Access", pa_results, "GB/s")

    # ── 6. RMSNorm ──────────────────────────────────────────────────────
    console.print(Rule(
        f"[bold]6. RMSNorm[/]  [dim]{RN_M}x{RN_N}, float32, "
        f"{RN_BYTES/1e6:.0f}MB moved[/]",
        style="yellow",
    ))
    rn_results = _run_bench(
        "RMSNorm",
        "out = x / √(mean(x²) + ε) · w — fused reduction + normalization",
        lambda s: s.rmsnorm(X_rn, W_rn, RN_M, RN_N, NUM_ITERS),
    )
    _show_results("RMSNorm — Fused Reduction & Normalization", rn_results, "GB/s")

    # ── 7. SwiGLU ────────────────────────────────────────────────────────
    console.print(Rule(
        f"[bold]7. SwiGLU[/]  [dim]{SG_M}x{SG_N}, float32, "
        f"{SG_BYTES/1e6:.0f}MB moved[/]",
        style="bright_yellow",
    ))
    sg_results = _run_bench(
        "SwiGLU",
        "out = SiLU(gate) · up = (gate · σ(gate)) · up — fused element-wise activation",
        lambda s: s.swiglu(gate_sg, up_sg, SG_M, SG_N, NUM_ITERS),
    )
    _show_results("SwiGLU — Fused Element-wise Activation", sg_results, "GB/s")

    # ── 8. Conv2D + Bias + ReLU ──────────────────────────────────────────
    console.print(Rule(
        f"[bold]8. Conv2D + Bias + ReLU[/]  [dim]{CV_B}x{CV_CI}x{CV_H}x{CV_W} * "
        f"{CV_CO}x{CV_CI}x{CV_KH}x{CV_KW}, {CV_FLOPS/1e9:.1f}G FLOPs[/]",
        style="bright_green",
    ))
    cv_results = _run_bench(
        "Conv2D",
        "Fused conv2d + bias + ReLU — epilogue fusion into convolution kernel",
        lambda s: s.conv2d_bias_relu(X_cv, W_cv, bias_cv, CV_B, CV_CI, CV_CO,
                                     CV_H, CV_W, CV_KH, CV_KW, NUM_ITERS),
    )
    _show_results("Conv2D + Bias + ReLU — Fused CNN Epilogue", cv_results, "GFLOPS")

    # ── Cross-framework result validation ────────────────────────────────
    console.print()
    console.print(Rule("[bold]Result Validation[/]", style="bright_blue"))
    all_benchmarks = [
        ("Dense GEMM", gemm_results),
        ("Fused Softmax", sm_results),
        ("Sparse MatVec", sp_results),
        ("FlashAttention", fa_results),
        ("PagedAttention", pa_results),
        ("RMSNorm", rn_results),
        ("SwiGLU", sg_results),
        ("Conv2D+Bias+ReLU", cv_results),
    ]

    failed_rows: list[tuple[str, str, float, float, str]] = []
    for bench_name, results in all_benchmarks:
        valid = [r for r in results if r.time_us > 0 and r.error is None]
        if len(valid) < 2:
            continue

        ref = valid[0]
        for r in valid:
            diff = abs(r.check - ref.check)
            ref_abs = abs(ref.check)
            if ref_abs > 1e-6:
                rel_err = diff / ref_abs
                ok = rel_err <= 0.01
                diff_str = f"{rel_err:.6f} rel"
            else:
                ok = diff <= 1e-4
                diff_str = f"{diff:.2e} abs"

            if r is not ref and not ok:
                failed_rows.append(
                    (bench_name, r.framework, r.check, ref.check, diff_str)
                )

    if not failed_rows:
        console.print(
            Panel(
                "[bold green]All frameworks produce matching results (< 1% relative error)[/]",
                border_style="green",
            )
        )
    else:
        table = Table(
            title="Result Validation Failures",
            show_lines=False,
            title_style="bold",
        )
        table.add_column("Benchmark", style="bold", min_width=18)
        table.add_column("Framework", style="bold", min_width=14)
        table.add_column("Check Value", justify="right", min_width=14)
        table.add_column("Ref Value", justify="right", min_width=14)
        table.add_column("Diff vs Ref", justify="right", min_width=12)
        for bench_name, framework, check, ref_check, diff_str in failed_rows:
            table.add_row(
                bench_name,
                framework,
                f"{check:.6f}",
                f"{ref_check:.6f}",
                diff_str,
            )
        console.print(table)
        console.print(
            Panel(
                "[bold red]Some frameworks produced mismatching results![/]",
                border_style="red",
            )
        )

    # ── Philosophy ───────────────────────────────────────────────────────
    console.print()
    console.print(
        Panel(
            "[bold bright_red]PyTorch[/] — CUDA Graphs + cuDNN: capture kernel sequences, replay with zero CPU overhead\n"
            "[bold yellow]Triton[/]  — Block-level GPU parallelism: you write tile logic, GPU schedules threads\n"
            "[bold bright_yellow]Warp[/]   — NVIDIA's GPU simulation framework: Python kernels JIT-compiled to CUDA\n"
            "[bold green]Taichi[/]  — Auto-parallelism: scalar loops auto-parallelized to GPU via Vulkan/CUDA\n"
            "[bold magenta]Mojo[/]    — Systems-level control: explicit SIMD + thread parallelism, compiled AOT\n"
            "[bold red]JAX[/]     — Functional transforms + XLA compiler: write math, XLA optimizes everything\n"
            "[bold blue]Numba[/]   — Python JIT via LLVM: decorate functions with @njit for native speed\n"
            "[bold bright_cyan]SYCL[/]    — Intel oneAPI: dpnp/dpctl NumPy API accelerated via SYCL on Intel GPUs\n"
            "[bold bright_green]Julia[/]   — JIT-compiled scientific computing: LLVM native code, optional CUDA.jl GPU\n"
            "[bold cyan]NumPy[/]   — Baseline: high-level array ops delegated to optimized BLAS/SciPy",
            title="Philosophy",
            border_style="dim",
        )
    )


if __name__ == "__main__":
    main()
