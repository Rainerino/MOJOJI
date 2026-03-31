"""
Julia Benchmark Suite

Julia is a high-performance dynamic language designed for scientific computing.
It uses LLVM-based JIT compilation to produce efficient native code from
high-level syntax. For GPU acceleration, Julia uses CUDA.jl (NVIDIA) or
oneAPI.jl (Intel) or AMDGPU.jl (AMD).

Julia's philosophy is "solve the two-language problem" — write expressive
high-level code that compiles to performance matching C/Fortran, with optional
GPU offloading through the same syntax.

This benchmark shells out to a Julia script that performs the actual computation
and reports results back via JSON on stdout.
"""

import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .base import BenchmarkResult, BenchmarkSuite

_JULIA_BIN = shutil.which("julia")

# Julia script that runs all three benchmarks
# Data is passed via .npy files, results returned as JSON
_JULIA_SCRIPT = r"""
using LinearAlgebra
using JSON
using NPZ
using SparseArrays

# ── Try to use GPU via CUDA.jl ──────────────────────────────────────────
has_gpu = false
gpu_name = ""
try
    using CUDA
    if CUDA.functional()
        global has_gpu = true
        global gpu_name = CUDA.name(CUDA.device())
    end
catch e
    # CUDA.jl not available
end

function run_gemm(data_dir, num_iters)
    A = npzread(joinpath(data_dir, "A_gemm.npy"))
    B = npzread(joinpath(data_dir, "B_gemm.npy"))
    M, K = size(A)
    _, N = size(B)
    flops = 2.0 * M * N * K

    if has_gpu
        A_d = CUDA.CuArray(A)
        B_d = CUDA.CuArray(B)
        # Warmup
        C_d = A_d * B_d
        CUDA.synchronize()
        vram = (sizeof(A_d) + sizeof(B_d) + sizeof(C_d)) / (1024^2)
        best = Inf
        for _ in 1:num_iters
            CUDA.synchronize()
            t0 = time_ns()
            C_d = A_d * B_d
            CUDA.synchronize()
            elapsed = time_ns() - t0
            best = min(best, elapsed)
        end
        C = Array(C_d)
        device_str = "(Julia CUDA, $gpu_name)"
    else
        BLAS.set_num_threads(Threads.nthreads())
        # Warmup
        C = A * B
        vram = 0.0
        best = Inf
        for _ in 1:num_iters
            t0 = time_ns()
            C = A * B
            elapsed = time_ns() - t0
            best = min(best, elapsed)
        end
        nthreads = BLAS.get_num_threads()
        device_str = "(Julia $(VERSION), BLAS $nthreads threads)"
    end

    return Dict(
        "time_us" => best / 1_000,
        "metric" => flops / best,
        "check" => Float64(C[1, 1]),
        "vram_mb" => vram,
        "device" => device_str,
    )
end

function run_softmax(data_dir, num_iters)
    X = npzread(joinpath(data_dir, "X_sm.npy"))
    M, N = size(X)
    bytes_moved = 2.0 * M * N * 4

    function fused_softmax!(O, X)
        @inbounds for i in axes(X, 1)
            row_max = X[i, 1]
            for j in 2:size(X, 2)
                row_max = max(row_max, X[i, j])
            end
            row_sum = Float32(0.0)
            for j in axes(X, 2)
                e = exp(X[i, j] - row_max)
                O[i, j] = e
                row_sum += e
            end
            for j in axes(X, 2)
                O[i, j] /= row_sum
            end
        end
    end

    function fused_softmax_threaded!(O, X)
        Threads.@threads for i in axes(X, 1)
            @inbounds begin
                row_max = X[i, 1]
                for j in 2:size(X, 2)
                    row_max = max(row_max, X[i, j])
                end
                row_sum = Float32(0.0)
                for j in axes(X, 2)
                    e = exp(X[i, j] - row_max)
                    O[i, j] = e
                    row_sum += e
                end
                for j in axes(X, 2)
                    O[i, j] /= row_sum
                end
            end
        end
    end

    if has_gpu
        X_d = CUDA.CuArray(X)
        O_d = similar(X_d)
        # Use CUDA kernel via broadcast
        function gpu_softmax!(O, X)
            row_max = maximum(X, dims=2)
            e = exp.(X .- row_max)
            s = sum(e, dims=2)
            O .= e ./ s
        end
        # Warmup
        gpu_softmax!(O_d, X_d)
        CUDA.synchronize()
        vram = (sizeof(X_d) + sizeof(O_d)) / (1024^2)
        best = Inf
        for _ in 1:num_iters
            CUDA.synchronize()
            t0 = time_ns()
            gpu_softmax!(O_d, X_d)
            CUDA.synchronize()
            elapsed = time_ns() - t0
            best = min(best, elapsed)
        end
        O = Array(O_d)
        device_str = "(Julia CUDA, $gpu_name)"
    else
        O = similar(X)
        # Warmup
        fused_softmax_threaded!(O, X)
        vram = 0.0
        best = Inf
        for _ in 1:num_iters
            t0 = time_ns()
            fused_softmax_threaded!(O, X)
            elapsed = time_ns() - t0
            best = min(best, elapsed)
        end
        nthreads = Threads.nthreads()
        device_str = "(Julia $(VERSION), $nthreads threads)"
    end

    return Dict(
        "time_us" => best / 1_000,
        "metric" => bytes_moved / best,
        "check" => Float64(O[1, 1]),
        "vram_mb" => vram,
        "device" => device_str,
    )
end

function run_spmv(data_dir, num_iters)
    row_ptr = npzread(joinpath(data_dir, "sp_row_ptr.npy"))
    col_idx = npzread(joinpath(data_dir, "sp_col_idx.npy"))
    vals = npzread(joinpath(data_dir, "sp_values.npy"))
    x = npzread(joinpath(data_dir, "sp_x.npy"))
    N = length(x)
    nnz = length(vals)
    bytes_moved = nnz * 8.0 + N * 8.0

    # Convert 0-based CSR to Julia's 1-based SparseMatrixCSC via COO
    # Build COO from CSR
    rows = Vector{Int32}(undef, nnz)
    idx = 1
    for i in 1:N
        start = Int(row_ptr[i]) + 1  # 0-based to 1-based
        stop = Int(row_ptr[i + 1])
        for j in start:stop
            rows[idx] = Int32(i)
            idx += 1
        end
    end
    cols = col_idx .+ Int32(1)  # 0-based to 1-based

    A_sparse = sparse(rows, cols, vals, N, N)

    if has_gpu
        using CUDA.CUSPARSE
        A_d = CUDA.CUSPARSE.CuSparseMatrixCSR(CUDA.CuSparseMatrixCSC(
            CuArray(A_sparse.colptr), CuArray(A_sparse.rowval),
            CuArray(A_sparse.nzval), size(A_sparse)
        ))
        x_d = CuArray(x)
        # Warmup
        y_d = A_d * x_d
        CUDA.synchronize()
        vram = sizeof(x_d) * 2.0 / (1024^2)  # approximate
        best = Inf
        for _ in 1:num_iters
            CUDA.synchronize()
            t0 = time_ns()
            y_d = A_d * x_d
            CUDA.synchronize()
            elapsed = time_ns() - t0
            best = min(best, elapsed)
        end
        y = Array(y_d)
        device_str = "(Julia CUDA, $gpu_name)"
    else
        # Warmup
        y = A_sparse * x
        vram = 0.0
        best = Inf
        for _ in 1:num_iters
            t0 = time_ns()
            y = A_sparse * x
            elapsed = time_ns() - t0
            best = min(best, elapsed)
        end
        nthreads = Threads.nthreads()
        device_str = "(Julia $(VERSION), $nthreads threads)"
    end

    return Dict(
        "time_us" => best / 1_000,
        "metric" => bytes_moved / best,
        "check" => Float64(y[1]),
        "vram_mb" => vram,
        "device" => device_str,
    )
end

# ── Main ─────────────────────────────────────────────────────────────────
data_dir = ARGS[1]
num_iters = parse(Int, ARGS[2])
bench_name = ARGS[3]

result = if bench_name == "gemm"
    run_gemm(data_dir, num_iters)
elseif bench_name == "softmax"
    run_softmax(data_dir, num_iters)
elseif bench_name == "spmv"
    run_spmv(data_dir, num_iters)
else
    error("Unknown benchmark: $bench_name")
end

println("__JULIA_RESULT__")
println(JSON.json(result))
"""


class JuliaBench(BenchmarkSuite):
    name = "Julia"

    def __init__(self):
        self._tmpdir = None
        self._data_written = False
        self._julia_ready = _JULIA_BIN is not None

    def _ensure_data(self, **arrays):
        """Write numpy arrays to temp dir for Julia to read."""
        if self._tmpdir is None:
            self._tmpdir = tempfile.mkdtemp(prefix="julia_bench_")
        for name, arr in arrays.items():
            path = os.path.join(self._tmpdir, f"{name}.npy")
            if not os.path.exists(path):
                np.save(path, arr)

    def _run_julia(self, bench_name: str, num_iters: int) -> dict | None:
        """Run the Julia benchmark script and parse results."""
        if not self._julia_ready:
            return None

        script_path = os.path.join(self._tmpdir, "bench.jl")
        if not os.path.exists(script_path):
            with open(script_path, "w") as f:
                f.write(_JULIA_SCRIPT)

        try:
            result = subprocess.run(
                [_JULIA_BIN, "--threads=auto", "--project=@.", script_path,
                 self._tmpdir, str(num_iters), bench_name],
                capture_output=True,
                text=True,
                timeout=300,
            )
            stdout = result.stdout
            if "__JULIA_RESULT__" not in stdout:
                return None
            json_str = stdout.split("__JULIA_RESULT__")[1].strip()
            return json.loads(json_str)
        except (subprocess.TimeoutExpired, json.JSONDecodeError, Exception):
            return None

    # ── 1. Dense GEMM ────────────────────────────────────────────────────
    def gemm(self, A, B, M, N, K, num_iters) -> BenchmarkResult | None:
        if not self._julia_ready:
            return None
        self._ensure_data(A_gemm=A, B_gemm=B)
        r = self._run_julia("gemm", num_iters)
        if r is None:
            return None
        return BenchmarkResult(
            framework="Julia",
            device=r["device"],
            time_us=r["time_us"],
            metric=r["metric"],
            check=r["check"],
            vram_mb=r.get("vram_mb", 0.0),
        )

    # ── 2. Fused Softmax ─────────────────────────────────────────────────
    def softmax(self, X, M, N, num_iters) -> BenchmarkResult | None:
        if not self._julia_ready:
            return None
        self._ensure_data(X_sm=X)
        r = self._run_julia("softmax", num_iters)
        if r is None:
            return None
        return BenchmarkResult(
            framework="Julia",
            device=r["device"],
            time_us=r["time_us"],
            metric=r["metric"],
            check=r["check"],
            vram_mb=r.get("vram_mb", 0.0),
        )

    # ── 3. Sparse MatVec (CSR) ───────────────────────────────────────────
    def spmv(self, row_ptr, col_idx, values, x, N, nnz, num_iters) -> BenchmarkResult | None:
        if not self._julia_ready:
            return None
        self._ensure_data(sp_row_ptr=row_ptr, sp_col_idx=col_idx, sp_values=values, sp_x=x)
        r = self._run_julia("spmv", num_iters)
        if r is None:
            return None
        return BenchmarkResult(
            framework="Julia",
            device=r["device"],
            time_us=r["time_us"],
            metric=r["metric"],
            check=r["check"],
            vram_mb=r.get("vram_mb", 0.0),
        )
