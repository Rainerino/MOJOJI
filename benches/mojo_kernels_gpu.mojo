"""
Mojo GPU benchmark kernels — imported directly from Python via mojo.importer.

Uses Mojo's GPU programming model with DeviceContext and LayoutTensor to run
GEMM, Softmax, and SpMV on NVIDIA/AMD/Apple GPUs.

Optimized:
  - GEMM uses shared memory tiling for coalesced global reads
  - Softmax uses one block per row with parallel reduction
  - SpMV uses UnsafePointer for direct scattered access
"""

from std.python import PythonObject, Python
from std.python.bindings import PythonModuleBuilder
from std.math import ceildiv, exp
from std.sys import has_accelerator
from std.time import perf_counter_ns
from std.gpu.host import DeviceContext
from std.gpu import block_idx_int as block_idx, block_dim_int as block_dim, thread_idx_int as thread_idx
from std.gpu.sync import barrier
from std.gpu.memory import AddressSpace
from layout import Layout, LayoutTensor


# ═══════════════════════════════════════════════════════════════════════════
#  Module init
# ═══════════════════════════════════════════════════════════════════════════
@export
def PyInit_mojo_kernels_gpu() -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojo_kernels_gpu")
        m.def_function[has_gpu]("has_gpu", docstring="Check if GPU is available")
        m.def_function[bench_gemm_gpu]("bench_gemm_gpu", docstring="Dense GEMM GPU benchmark")
        m.def_function[bench_softmax_gpu]("bench_softmax_gpu", docstring="Fused softmax GPU benchmark")
        m.def_function[bench_spmv_gpu]("bench_spmv_gpu", docstring="Sparse MatVec GPU benchmark")
        return m.finalize()
    except e:
        return PythonObject(None)


def has_gpu() raises -> PythonObject:
    return PythonObject(has_accelerator())


def _make_result(
    time_us: Int, metric: Float64, check: Float64, device_name: String
) raises -> PythonObject:
    var builtins = Python.import_module("builtins")
    var d = builtins.dict()
    d["time_us"] = PythonObject(time_us)
    d["metric"] = PythonObject(metric)
    d["check"] = PythonObject(check)
    d["device_name"] = PythonObject(device_name)
    return d


# ═══════════════════════════════════════════════════════════════════════════
#  1. Dense GEMM — shared memory tiled matmul
# ═══════════════════════════════════════════════════════════════════════════
comptime GEMM_M = 2048
comptime GEMM_N = 2048
comptime GEMM_K = 2048

# Register-tiled GEMM: each thread computes a TM x TN sub-tile of C,
# dramatically improving arithmetic intensity vs the naive 1-element-per-thread.
comptime BM = 64     # block tile rows
comptime BN = 64     # block tile cols
comptime BK = 16     # K-dimension tile
comptime TM = 4      # thread tile rows
comptime TN = 4      # thread tile cols
comptime THREADS_X = BN // TN   # 16 threads in x
comptime THREADS_Y = BM // TM   # 16 threads in y

comptime gemm_a_layout = Layout.row_major(GEMM_M, GEMM_K)
comptime gemm_b_layout = Layout.row_major(GEMM_K, GEMM_N)
comptime gemm_c_layout = Layout.row_major(GEMM_M, GEMM_N)
comptime smem_a_layout = Layout.row_major(BM, BK)
comptime smem_b_layout = Layout.row_major(BK, BN)


def gemm_kernel(
    a: LayoutTensor[DType.float32, gemm_a_layout, MutAnyOrigin],
    b: LayoutTensor[DType.float32, gemm_b_layout, MutAnyOrigin],
    c: LayoutTensor[DType.float32, gemm_c_layout, MutAnyOrigin],
):
    var tx = thread_idx.x
    var ty = thread_idx.y
    var tid = ty * THREADS_X + tx

    var row_base = block_idx.y * BM + ty * TM
    var col_base = block_idx.x * BN + tx * TN

    # Shared memory tiles
    var sa = LayoutTensor[
        DType.float32, smem_a_layout, MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()
    var sb = LayoutTensor[
        DType.float32, smem_b_layout, MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()

    # TM x TN = 4x4 = 16 register accumulators per thread
    var c00: c.element_type = 0.0
    var c01: c.element_type = 0.0
    var c02: c.element_type = 0.0
    var c03: c.element_type = 0.0
    var c10: c.element_type = 0.0
    var c11: c.element_type = 0.0
    var c12: c.element_type = 0.0
    var c13: c.element_type = 0.0
    var c20: c.element_type = 0.0
    var c21: c.element_type = 0.0
    var c22: c.element_type = 0.0
    var c23: c.element_type = 0.0
    var c30: c.element_type = 0.0
    var c31: c.element_type = 0.0
    var c32: c.element_type = 0.0
    var c33: c.element_type = 0.0

    # Precompute cooperative load positions
    # A tile [BM x BK] = [64 x 16] = 1024 elems, 256 threads → 4 per thread
    var a_row = tid // BK   # 0..15 within each wave
    var a_col = tid % BK    # 0..15
    # B tile [BK x BN] = [16 x 64] = 1024 elems, 256 threads → 4 per thread
    var b_row = tid // BN   # 0..3 within each wave
    var b_col = tid % BN    # 0..63

    for k_base in range(0, GEMM_K, BK):
        # Cooperative load A[BM x BK]: 4 waves of 16 rows each
        var a_g_col = k_base + a_col
        sa[a_row,      a_col] = a[block_idx.y * BM + a_row,      a_g_col]
        sa[a_row + 16, a_col] = a[block_idx.y * BM + a_row + 16, a_g_col]
        sa[a_row + 32, a_col] = a[block_idx.y * BM + a_row + 32, a_g_col]
        sa[a_row + 48, a_col] = a[block_idx.y * BM + a_row + 48, a_g_col]

        # Cooperative load B[BK x BN]: 4 waves of 4 rows each
        var b_g_col = block_idx.x * BN + b_col
        sb[b_row,      b_col] = b[k_base + b_row,      b_g_col]
        sb[b_row + 4,  b_col] = b[k_base + b_row + 4,  b_g_col]
        sb[b_row + 8,  b_col] = b[k_base + b_row + 8,  b_g_col]
        sb[b_row + 12, b_col] = b[k_base + b_row + 12, b_g_col]

        barrier()

        # Register-tiled multiply: read TM values from A, TN from B per k-step
        for k in range(BK):
            var a0 = sa[ty * TM + 0, k]
            var a1 = sa[ty * TM + 1, k]
            var a2 = sa[ty * TM + 2, k]
            var a3 = sa[ty * TM + 3, k]
            var b0 = sb[k, tx * TN + 0]
            var b1 = sb[k, tx * TN + 1]
            var b2 = sb[k, tx * TN + 2]
            var b3 = sb[k, tx * TN + 3]

            c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
            c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
            c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
            c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3

        barrier()

    # Write TM x TN results to global memory
    c[row_base + 0, col_base + 0] = c00
    c[row_base + 0, col_base + 1] = c01
    c[row_base + 0, col_base + 2] = c02
    c[row_base + 0, col_base + 3] = c03
    c[row_base + 1, col_base + 0] = c10
    c[row_base + 1, col_base + 1] = c11
    c[row_base + 1, col_base + 2] = c12
    c[row_base + 1, col_base + 3] = c13
    c[row_base + 2, col_base + 0] = c20
    c[row_base + 2, col_base + 1] = c21
    c[row_base + 2, col_base + 2] = c22
    c[row_base + 2, col_base + 3] = c23
    c[row_base + 3, col_base + 0] = c30
    c[row_base + 3, col_base + 1] = c31
    c[row_base + 3, col_base + 2] = c32
    c[row_base + 3, col_base + 3] = c33


def bench_gemm_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var flops = 2.0 * Float64(GEMM_M) * Float64(GEMM_N) * Float64(GEMM_K)

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    # Allocate and init host buffers
    var a_host = ctx.enqueue_create_host_buffer[DType.float32](GEMM_M * GEMM_K)
    var b_host = ctx.enqueue_create_host_buffer[DType.float32](GEMM_K * GEMM_N)
    ctx.synchronize()

    for i in range(GEMM_M):
        for j in range(GEMM_K):
            a_host[i * GEMM_K + j] = Float32((i + j) % 7) * 0.1
    for i in range(GEMM_K):
        for j in range(GEMM_N):
            b_host[i * GEMM_N + j] = Float32((i * 2 + j) % 5) * 0.1

    # Copy to device
    var a_dev = ctx.enqueue_create_buffer[DType.float32](GEMM_M * GEMM_K)
    var b_dev = ctx.enqueue_create_buffer[DType.float32](GEMM_K * GEMM_N)
    var c_dev = ctx.enqueue_create_buffer[DType.float32](GEMM_M * GEMM_N)
    ctx.enqueue_copy(a_dev, a_host)
    ctx.enqueue_copy(b_dev, b_host)
    ctx.synchronize()

    var a_tensor = LayoutTensor[DType.float32, gemm_a_layout](a_dev)
    var b_tensor = LayoutTensor[DType.float32, gemm_b_layout](b_dev)
    var c_tensor = LayoutTensor[DType.float32, gemm_c_layout](c_dev)

    var grid = (ceildiv(GEMM_N, BN), ceildiv(GEMM_M, BM))
    var block = (THREADS_X, THREADS_Y)

    # Warmup
    ctx.enqueue_function[gemm_kernel, gemm_kernel](
        a_tensor, b_tensor, c_tensor,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    # Benchmark — kernel writes all elements, no fill needed
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[gemm_kernel, gemm_kernel](
            a_tensor, b_tensor, c_tensor,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    # Read back result
    var c_host = ctx.enqueue_create_host_buffer[DType.float32](GEMM_M * GEMM_N)
    ctx.enqueue_copy(c_host, c_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        flops / Float64(Int(best_ns)),
        Float64(c_host[0]),
        device_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  2. Fused Softmax — one block per row, parallel reduction
# ═══════════════════════════════════════════════════════════════════════════
comptime SM_M = 8192
comptime SM_N = 8192
comptime SM_THREADS = 256  # threads per block (per row)

comptime sm_layout = Layout.row_major(SM_M * SM_N)
comptime sm_shared_layout = Layout.row_major(SM_THREADS)


def softmax_kernel(
    x: LayoutTensor[DType.float32, sm_layout, MutAnyOrigin],
    o: LayoutTensor[DType.float32, sm_layout, MutAnyOrigin],
):
    # One block per row, SM_THREADS threads cooperate
    var row = block_idx.x
    var tid = thread_idx.x
    if row >= SM_M:
        return

    var row_base = row * SM_N

    # Shared memory for reduction
    var shared = LayoutTensor[
        DType.float32, sm_shared_layout, MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()

    # --- Phase 1: find row max via parallel reduction ---
    var local_max = x[row_base + tid]
    for j in range(tid + SM_THREADS, SM_N, SM_THREADS):
        var val = x[row_base + j]
        if val > local_max:
            local_max = val

    shared[tid] = local_max
    barrier()

    # Tree reduction for max
    var stride = SM_THREADS // 2
    while stride > 0:
        if tid < stride:
            var other = shared[tid + stride]
            if other > shared[tid]:
                shared[tid] = other
        barrier()
        stride = stride // 2

    var row_max = shared[0]
    barrier()

    # --- Phase 2: compute exp(x - max) and sum ---
    var local_sum: x.element_type = 0.0
    for j in range(tid, SM_N, SM_THREADS):
        var e = exp(x[row_base + j] - row_max)
        o[row_base + j] = e
        local_sum += e

    shared[tid] = local_sum
    barrier()

    # Tree reduction for sum
    stride = SM_THREADS // 2
    while stride > 0:
        if tid < stride:
            shared[tid] = shared[tid] + shared[tid + stride]
        barrier()
        stride = stride // 2

    var row_sum = shared[0]
    barrier()

    # --- Phase 3: normalize ---
    for j in range(tid, SM_N, SM_THREADS):
        o[row_base + j] = o[row_base + j] / row_sum


def bench_softmax_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var bytes_moved = 2.0 * Float64(SM_M) * Float64(SM_N) * 4.0

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    # Allocate and init host buffer
    var x_host = ctx.enqueue_create_host_buffer[DType.float32](SM_M * SM_N)
    ctx.synchronize()

    for i in range(SM_M):
        for j in range(SM_N):
            x_host[i * SM_N + j] = Float32(((i * 7 + j * 3) % 100) - 50) * 0.01

    # Copy to device
    var x_dev = ctx.enqueue_create_buffer[DType.float32](SM_M * SM_N)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](SM_M * SM_N)
    ctx.enqueue_copy(x_dev, x_host)
    o_dev.enqueue_fill(0)
    ctx.synchronize()

    var x_tensor = LayoutTensor[DType.float32, sm_layout](x_dev)
    var o_tensor = LayoutTensor[DType.float32, sm_layout](o_dev)

    # One block per row, SM_THREADS threads per block
    var grid = (SM_M,)
    var block = (SM_THREADS,)

    # Warmup
    ctx.enqueue_function[softmax_kernel, softmax_kernel](
        x_tensor, o_tensor,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    # Benchmark
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[softmax_kernel, softmax_kernel](
            x_tensor, o_tensor,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    # Read back result
    var o_host = ctx.enqueue_create_host_buffer[DType.float32](SM_M * SM_N)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(o_host[0]),
        device_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  3. Sparse MatVec — one thread per row (uses UnsafePointer for int32 access)
# ═══════════════════════════════════════════════════════════════════════════
comptime SP_N = 100_000
comptime SP_NNZ_PER_ROW = 200
comptime SP_TOTAL_NNZ = SP_N * SP_NNZ_PER_ROW


def spmv_kernel(
    row_ptr: UnsafePointer[Int32, MutAnyOrigin],
    col_idx: UnsafePointer[Int32, MutAnyOrigin],
    vals: UnsafePointer[Float32, MutAnyOrigin],
    x: UnsafePointer[Float32, MutAnyOrigin],
    y: UnsafePointer[Float32, MutAnyOrigin],
):
    var row = block_idx.x * block_dim.x + thread_idx.x
    if row < SP_N:
        var start = Int(row_ptr[row])
        var end = Int(row_ptr[row + 1])
        var acc: Float32 = 0.0
        for j in range(start, end):
            acc += vals[j] * x[Int(col_idx[j])]
        y[row] = acc


def bench_spmv_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var bytes_moved = Float64(SP_TOTAL_NNZ) * 8.0 + Float64(SP_N) * 8.0

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    # Allocate and init host buffers
    var rowptr_host = ctx.enqueue_create_host_buffer[DType.int32](SP_N + 1)
    var colidx_host = ctx.enqueue_create_host_buffer[DType.int32](SP_TOTAL_NNZ)
    var vals_host = ctx.enqueue_create_host_buffer[DType.float32](SP_TOTAL_NNZ)
    var x_host = ctx.enqueue_create_host_buffer[DType.float32](SP_N)
    ctx.synchronize()

    for i in range(SP_N):
        rowptr_host[i] = Int32(i * SP_NNZ_PER_ROW)
        for j in range(SP_NNZ_PER_ROW):
            colidx_host[i * SP_NNZ_PER_ROW + j] = Int32((i * 7 + j * (SP_N // SP_NNZ_PER_ROW)) % SP_N)
            vals_host[i * SP_NNZ_PER_ROW + j] = Float32((i + j) % 5 + 1) * 0.1
    rowptr_host[SP_N] = Int32(SP_TOTAL_NNZ)

    for i in range(SP_N):
        x_host[i] = Float32((i % 10) + 1) * 0.1

    # Copy to device
    var rowptr_dev = ctx.enqueue_create_buffer[DType.int32](SP_N + 1)
    var colidx_dev = ctx.enqueue_create_buffer[DType.int32](SP_TOTAL_NNZ)
    var vals_dev = ctx.enqueue_create_buffer[DType.float32](SP_TOTAL_NNZ)
    var x_dev = ctx.enqueue_create_buffer[DType.float32](SP_N)
    var y_dev = ctx.enqueue_create_buffer[DType.float32](SP_N)
    ctx.enqueue_copy(rowptr_dev, rowptr_host)
    ctx.enqueue_copy(colidx_dev, colidx_host)
    ctx.enqueue_copy(vals_dev, vals_host)
    ctx.enqueue_copy(x_dev, x_host)
    y_dev.enqueue_fill(0)
    ctx.synchronize()

    comptime threads_per_block = 256
    var grid = (ceildiv(SP_N, threads_per_block),)
    var block = (threads_per_block,)

    # Warmup — DeviceBuffer args become UnsafePointer in kernel
    ctx.enqueue_function[spmv_kernel, spmv_kernel](
        rowptr_dev, colidx_dev, vals_dev, x_dev, y_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    # Benchmark
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[spmv_kernel, spmv_kernel](
            rowptr_dev, colidx_dev, vals_dev, x_dev, y_dev,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    # Read back result
    var y_host = ctx.enqueue_create_host_buffer[DType.float32](SP_N)
    ctx.enqueue_copy(y_host, y_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(y_host[0]),
        device_name,
    )
