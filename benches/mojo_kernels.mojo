"""
Mojo benchmark kernels — imported directly from Python via mojo.importer.

Mojo gives you systems-level control over the hardware with explicit primitives:
  - `parallelize[func](N)` — split work across OS threads
  - SIMD vectors — process 8/16 floats in a single CPU instruction
  - `UnsafePointer` — direct memory access without bounds checking

These functions do all computation internally using Mojo's native types and
return results as Python dicts through the PythonModuleBuilder interface.
"""

from std.python import PythonObject, Python
from std.python.bindings import PythonModuleBuilder
from std.algorithm import parallelize
from std.sys.info import simd_byte_width
from std.time import perf_counter_ns
from std.sys import num_physical_cores
from std.math import exp


@export
def PyInit_mojo_kernels() -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojo_kernels")
        m.def_function[bench_gemm]("bench_gemm", docstring="Dense GEMM benchmark")
        m.def_function[bench_softmax]("bench_softmax", docstring="Fused softmax benchmark")
        m.def_function[bench_spmv]("bench_spmv", docstring="Sparse MatVec benchmark")
        return m.finalize()
    except e:
        return PythonObject(None)


def _make_result(
    time_us: Int, metric: Float64, check: Float64, simd: Int, cores: Int
) raises -> PythonObject:
    var builtins = Python.import_module("builtins")
    var d = builtins.dict()
    d["time_us"] = PythonObject(time_us)
    d["metric"] = PythonObject(metric)
    d["check"] = PythonObject(check)
    d["simd_width"] = PythonObject(simd)
    d["cores"] = PythonObject(cores)
    return d


# ═══════════════════════════════════════════════════════════════════════════
#  1. Dense GEMM — parallelize rows + SIMD vectorized FMA
# ═══════════════════════════════════════════════════════════════════════════
def bench_gemm() raises -> PythonObject:
    comptime nelts = simd_byte_width() // 4  # Float32 SIMD width
    comptime M = 2048
    comptime N = 2048
    comptime K = 2048
    comptime NUM_ITERS = 50

    var a_data = List[Float32](capacity=M * K)
    a_data.resize(M * K, 0.0)
    var b_data = List[Float32](capacity=K * N)
    b_data.resize(K * N, 0.0)
    var c_data = List[Float32](capacity=M * N)
    c_data.resize(M * N, 0.0)

    var A = a_data.unsafe_ptr()
    var B = b_data.unsafe_ptr()
    var C = c_data.unsafe_ptr()

    # Deterministic init (matches all other frameworks)
    for i in range(M):
        for j in range(K):
            A[i * K + j] = Float32((i + j) % 7) * 0.1
    for i in range(K):
        for j in range(N):
            B[i * N + j] = Float32((i * 2 + j) % 5) * 0.1

    # Warmup
    @parameter
    def warmup_row(i: Int):
        for k in range(K):
            var a_ik = SIMD[DType.float32, nelts](A[i * K + k])
            for j in range(0, N, nelts):
                C.store(i * N + j, C.load[width=nelts](i * N + j) + a_ik * B.load[width=nelts](k * N + j))
    parallelize[warmup_row](M)

    # Benchmark
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        for i in range(M * N):
            C[i] = 0.0
        var t0 = perf_counter_ns()

        @parameter
        def compute_row(i: Int):
            for k in range(K):
                var a_ik = SIMD[DType.float32, nelts](A[i * K + k])
                for j in range(0, N, nelts):
                    C.store(i * N + j, C.load[width=nelts](i * N + j) + a_ik * B.load[width=nelts](k * N + j))

        parallelize[compute_row](M)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var flops = 2.0 * Float64(M) * Float64(N) * Float64(K)
    return _make_result(
        Int(best_ns) // 1000,
        flops / Float64(Int(best_ns)),
        Float64(C[0]),
        nelts,
        num_physical_cores(),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  2. Fused Softmax — parallelize over rows, fused max/exp/sum/normalize
# ═══════════════════════════════════════════════════════════════════════════
def bench_softmax() raises -> PythonObject:
    comptime nelts = simd_byte_width() // 4
    comptime M = 8192
    comptime N = 8192
    comptime NUM_ITERS = 50

    var x_data = List[Float32](capacity=M * N)
    x_data.resize(M * N, 0.0)
    var out_data = List[Float32](capacity=M * N)
    out_data.resize(M * N, 0.0)

    var X = x_data.unsafe_ptr()
    var O = out_data.unsafe_ptr()

    for i in range(M):
        for j in range(N):
            X[i * N + j] = Float32(((i * 7 + j * 3) % 100) - 50) * 0.01

    # Warmup
    @parameter
    def warmup_row(i: Int):
        var row_max = X[i * N]
        for j in range(1, N):
            if X[i * N + j] > row_max:
                row_max = X[i * N + j]
        var row_sum: Float32 = 0.0
        for j in range(N):
            var e = exp(X[i * N + j] - row_max)
            O[i * N + j] = e
            row_sum += e
        for j in range(N):
            O[i * N + j] = O[i * N + j] / row_sum
    parallelize[warmup_row](M)

    # Benchmark
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()

        @parameter
        def compute_row(i: Int):
            var row_max = X[i * N]
            for j in range(1, N):
                if X[i * N + j] > row_max:
                    row_max = X[i * N + j]
            var row_sum: Float32 = 0.0
            for j in range(N):
                var e = exp(X[i * N + j] - row_max)
                O[i * N + j] = e
                row_sum += e
            for j in range(N):
                O[i * N + j] = O[i * N + j] / row_sum

        parallelize[compute_row](M)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var bytes_moved = 2.0 * Float64(M) * Float64(N) * 4.0
    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(O[0]),
        nelts,
        num_physical_cores(),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  3. Sparse MatVec — parallelize over rows, scattered reads from x[]
# ═══════════════════════════════════════════════════════════════════════════
def bench_spmv() raises -> PythonObject:
    comptime N = 100000
    comptime NNZ_PER_ROW = 200
    comptime TOTAL_NNZ = N * NNZ_PER_ROW
    comptime NUM_ITERS = 50

    var row_ptr_data = List[Int32](capacity=N + 1)
    row_ptr_data.resize(N + 1, 0)
    var col_idx_data = List[Int32](capacity=TOTAL_NNZ)
    col_idx_data.resize(TOTAL_NNZ, 0)
    var val_data = List[Float32](capacity=TOTAL_NNZ)
    val_data.resize(TOTAL_NNZ, 0.0)
    var x_data = List[Float32](capacity=N)
    x_data.resize(N, 0.0)
    var y_data = List[Float32](capacity=N)
    y_data.resize(N, 0.0)

    var row_ptr = row_ptr_data.unsafe_ptr()
    var col_idx = col_idx_data.unsafe_ptr()
    var vals = val_data.unsafe_ptr()
    var x = x_data.unsafe_ptr()
    var y = y_data.unsafe_ptr()

    for i in range(N):
        row_ptr[i] = Int32(i * NNZ_PER_ROW)
        for j in range(NNZ_PER_ROW):
            col_idx[i * NNZ_PER_ROW + j] = Int32((i * 7 + j * (N // NNZ_PER_ROW)) % N)
            vals[i * NNZ_PER_ROW + j] = Float32((i + j) % 5 + 1) * 0.1
    row_ptr[N] = Int32(TOTAL_NNZ)

    for i in range(N):
        x[i] = Float32((i % 10) + 1) * 0.1

    # Warmup
    @parameter
    def warmup_row(i: Int):
        var start = Int(row_ptr[i])
        var end = Int(row_ptr[i + 1])
        var acc: Float32 = 0.0
        for j in range(start, end):
            acc += vals[j] * x[Int(col_idx[j])]
        y[i] = acc
    parallelize[warmup_row](N)

    # Benchmark
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()

        @parameter
        def compute_row(i: Int):
            var start = Int(row_ptr[i])
            var end = Int(row_ptr[i + 1])
            var acc: Float32 = 0.0
            for j in range(start, end):
                acc += vals[j] * x[Int(col_idx[j])]
            y[i] = acc

        parallelize[compute_row](N)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var bytes_moved = Float64(TOTAL_NNZ) * 8.0 + Float64(N) * 8.0
    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(y[0]),
        0,
        num_physical_cores(),
    )
