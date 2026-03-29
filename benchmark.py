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
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from benches import (
    BenchmarkResult,
    JAXBench,
    MojoCPUBench,
    MojoGPUBench,
    NumbaBench,
    NumPyBench,
    TaichiBench,
    TritonBench,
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

_i = np.arange(GEMM_M)[:, None]
_j = np.arange(GEMM_K)[None, :]
A_gemm = ((_i + _j) % 7).astype(np.float32) * 0.1

_i = np.arange(GEMM_K)[:, None]
_j = np.arange(GEMM_N)[None, :]
B_gemm = ((_i * 2 + _j) % 5).astype(np.float32) * 0.1

SM_M, SM_N = 8192, 8192
_i = np.arange(SM_M)[:, None]
_j = np.arange(SM_N)[None, :]
X_sm = ((_i * 7 + _j * 3) % 100 - 50).astype(np.float32) * 0.01

SP_N = 100_000
SP_NNZ_PER_ROW = 200
SP_TOTAL_NNZ = SP_N * SP_NNZ_PER_ROW
sp_row_ptr = (np.arange(SP_N + 1, dtype=np.int64) * SP_NNZ_PER_ROW).astype(np.int32)
_i_sp = np.repeat(np.arange(SP_N), SP_NNZ_PER_ROW)
_j_sp = np.tile(np.arange(SP_NNZ_PER_ROW), SP_N)
sp_col_idx = ((_i_sp * 7 + _j_sp * (SP_N // SP_NNZ_PER_ROW)) % SP_N).astype(np.int32)
sp_values = (((_i_sp + _j_sp) % 5 + 1) * 0.1).astype(np.float32)
sp_x = ((np.arange(SP_N) % 10 + 1) * 0.1).astype(np.float32)
del _i, _j, _i_sp, _j_sp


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
            "[dim]GEMM | Fused Softmax | Sparse MatVec[/]\n"
            f"[dim]Best of {NUM_ITERS} iters x {NUM_ROUNDS} rounds per test[/]\n"
            f"\n[dim]{hw_info}[/]",
            title="benchmark suite",
            border_style="bright_blue",
        )
    )

    suites = [
        NumPyBench(),
        NumbaBench(),
        JAXBench(),
        TaichiBench(),
        MojoCPUBench(),
        MojoGPUBench(),
        TritonBench(),
    ]
    colors = {
        "NumPy": "cyan", "Numba": "blue", "JAX": "red",
        "Taichi": "green", "Mojo CPU": "magenta", "Mojo GPU": "bright_magenta",
        "Triton": "yellow",
    }

    def _run_bench(label, bench_fn):
        """Run all suites for NUM_ROUNDS rounds, keeping the best result per suite."""
        best_results: dict[str, BenchmarkResult] = {}
        for round_idx in range(NUM_ROUNDS):
            console.print(f"  [dim]Round {round_idx + 1}/{NUM_ROUNDS}[/]")
            for suite in suites:
                color = colors.get(suite.name, "white")
                console.print(f"    [{color}]{suite.name}[/] ...", end=" ")
                sys.stdout.flush()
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
                    if r is None:
                        console.print("[dim]skipped[/]")
                        continue
                    # Keep the fastest result across rounds
                    prev = best_results.get(suite.name)
                    if prev is None or r.time_us < prev.time_us:
                        best_results[suite.name] = r
                    console.print(f"[green]{r.time_us:,.0f} us[/]")
                except Exception as e:
                    console.print(f"[red]{e}[/]")
        return list(best_results.values())

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    console.print(Rule(
        f"[bold]1. Dense GEMM[/]  [dim]({GEMM_M}x{GEMM_K}) @ ({GEMM_K}x{GEMM_N}), "
        f"float32, {GEMM_FLOPS/1e9:.1f}G FLOPs[/]",
        style="cyan",
    ))
    gemm_results = _run_bench(
        "GEMM",
        lambda s: s.gemm(A_gemm, B_gemm, GEMM_M, GEMM_N, GEMM_K, NUM_ITERS),
    )
    _show_results("Dense GEMM — Compute Throughput", gemm_results, "GFLOPS")

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    sm_bytes = 2.0 * SM_M * SM_N * 4
    console.print(Rule(
        f"[bold]2. Fused Softmax[/]  [dim]{SM_M}x{SM_N} matrix, "
        f"float32, {sm_bytes/1e6:.0f}MB moved[/]",
        style="green",
    ))
    sm_results = _run_bench(
        "Softmax",
        lambda s: s.softmax(X_sm, SM_M, SM_N, NUM_ITERS),
    )
    _show_results("Fused Softmax — Memory Bandwidth", sm_results, "GB/s")

    # ── 3. Sparse MatVec ─────────────────────────────────────────────────
    console.print(Rule(
        f"[bold]3. Sparse MatVec (CSR)[/]  [dim]{SP_N:,}x{SP_N:,}, "
        f"{SP_NNZ_PER_ROW} nnz/row ({SP_TOTAL_NNZ/1e6:.0f}M nnz), float32[/]",
        style="magenta",
    ))
    sp_results = _run_bench(
        "SpMV",
        lambda s: s.spmv(sp_row_ptr, sp_col_idx, sp_values, sp_x, SP_N, SP_TOTAL_NNZ, NUM_ITERS),
    )
    _show_results("Sparse MatVec — Scattered Memory Access", sp_results, "GB/s")

    # ── Cross-framework result validation ────────────────────────────────
    console.print()
    console.print(Rule("[bold]Result Validation[/]", style="bright_blue"))
    all_benchmarks = [
        ("Dense GEMM", gemm_results),
        ("Fused Softmax", sm_results),
        ("Sparse MatVec", sp_results),
    ]

    all_valid = True
    for bench_name, results in all_benchmarks:
        valid = [r for r in results if r.time_us > 0 and r.error is None]
        if len(valid) < 2:
            continue

        ref = valid[0]
        table = Table(
            title=f"{bench_name} — Check Values",
            show_lines=False,
            title_style="bold",
        )
        table.add_column("Framework", style="bold", min_width=14)
        table.add_column("Check Value", justify="right", min_width=14)
        table.add_column("Diff vs Ref", justify="right", min_width=12)
        table.add_column("Status", justify="center", min_width=8)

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

            if r is ref:
                diff_str = "(reference)"
                status = "[bold green]PASS[/]"
            elif ok:
                status = "[bold green]PASS[/]"
            else:
                status = "[bold red]FAIL[/]"
                all_valid = False

            table.add_row(r.framework, f"{r.check:.6f}", diff_str, status)

        console.print(table)

    if all_valid:
        console.print(
            Panel(
                "[bold green]All frameworks produce matching results (< 1% relative error)[/]",
                border_style="green",
            )
        )
    else:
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
            "[bold yellow]Triton[/] — Block-level GPU parallelism: you write tile logic, GPU schedules threads\n"
            "[bold green]Taichi[/] — Auto-parallelism: scalar loops auto-parallelized to GPU via Vulkan/CUDA\n"
            "[bold magenta]Mojo[/]   — Systems-level control: explicit SIMD + thread parallelism, compiled AOT\n"
            "[bold red]JAX[/]    — Functional transforms + XLA compiler: write math, XLA optimizes everything\n"
            "[bold blue]Numba[/]  — Python JIT via LLVM: decorate functions with @njit for native speed\n"
            "[bold cyan]NumPy[/]  — Baseline: high-level array ops delegated to optimized BLAS/SciPy",
            title="Philosophy",
            border_style="dim",
        )
    )


if __name__ == "__main__":
    main()
