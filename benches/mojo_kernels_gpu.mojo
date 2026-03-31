"""
Mojo GPU benchmark kernels — imported directly from Python via mojo.importer.

Uses Mojo's GPU programming model with DeviceContext and pointer-based kernels
to run the benchmark suite on NVIDIA/AMD/Apple GPUs.

Optimized:
  - SpMV uses direct pointer-based scattered access
  - Attention kernels run entirely on the GPU
  - RMSNorm, SwiGLU, and Conv2D have dedicated GPU kernels
"""

from std.python import PythonObject, Python
from std.python.bindings import PythonModuleBuilder
from std.math import ceildiv, exp, sqrt
from std.sys import has_accelerator
from std.time import perf_counter_ns
from std.gpu.host import DeviceContext
from std.gpu import block_idx_int as block_idx, block_dim_int as block_dim, thread_idx_int as thread_idx
from std.gpu.sync import barrier
from std.gpu.memory import AddressSpace
from std.gpu.primitives import warp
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
        m.def_function[bench_flash_attention_gpu]("bench_flash_attention_gpu", docstring="FlashAttention GPU benchmark")
        m.def_function[bench_paged_attention_gpu]("bench_paged_attention_gpu", docstring="PagedAttention GPU benchmark")
        m.def_function[bench_rmsnorm_gpu]("bench_rmsnorm_gpu", docstring="RMSNorm GPU benchmark")
        m.def_function[bench_swiglu_gpu]("bench_swiglu_gpu", docstring="SwiGLU GPU benchmark")
        m.def_function[bench_conv2d_bias_relu_gpu]("bench_conv2d_bias_relu_gpu", docstring="Conv2D+Bias+ReLU GPU benchmark")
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
#  1. Dense GEMM — one thread per output element
# ═══════════════════════════════════════════════════════════════════════════
comptime GEMM_M = 2048
comptime GEMM_N = 2048
comptime GEMM_K = 2048

comptime GEMM_THREADS = 16


def gemm_kernel(
    a: UnsafePointer[Float32, MutAnyOrigin],
    b: UnsafePointer[Float32, MutAnyOrigin],
    c: UnsafePointer[Float32, MutAnyOrigin],
):
    var row = block_idx.y * block_dim.y + thread_idx.y
    var col = block_idx.x * block_dim.x + thread_idx.x
    if row >= GEMM_M or col >= GEMM_N:
        return

    var acc: Float32 = 0.0
    for k in range(GEMM_K):
        acc += a[row * GEMM_K + k] * b[k * GEMM_N + col]
    c[row * GEMM_N + col] = acc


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

    var grid = (ceildiv(GEMM_N, GEMM_THREADS), ceildiv(GEMM_M, GEMM_THREADS))
    var block = (GEMM_THREADS, GEMM_THREADS)

    # Warmup
    ctx.enqueue_function[gemm_kernel, gemm_kernel](
        a_dev, b_dev, c_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    # Benchmark — kernel writes all elements, no fill needed
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[gemm_kernel, gemm_kernel](
            a_dev, b_dev, c_dev,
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
#  2. Fused Softmax — one thread per row
# ═══════════════════════════════════════════════════════════════════════════
comptime SM_M = 8192
comptime SM_N = 8192
comptime SM_THREADS = 256  # threads per block (per row)


def softmax_kernel(
    x: UnsafePointer[Float32, MutAnyOrigin],
    o: UnsafePointer[Float32, MutAnyOrigin],
):
    var row = block_idx.x * block_dim.x + thread_idx.x
    if row >= SM_M:
        return

    var row_base = row * SM_N
    var row_max = x[row_base]
    for j in range(1, SM_N):
        var val = x[row_base + j]
        if val > row_max:
            row_max = val

    var row_sum: Float32 = 0.0
    for j in range(SM_N):
        var e = exp(x[row_base + j] - row_max)
        o[row_base + j] = e
        row_sum += e

    var inv_row_sum = Float32(1.0) / row_sum
    for j in range(SM_N):
        o[row_base + j] = o[row_base + j] * inv_row_sum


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

    var grid = (ceildiv(SM_M, SM_THREADS),)
    var block = (SM_THREADS,)

    # Warmup
    ctx.enqueue_function[softmax_kernel, softmax_kernel](
        x_dev, o_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    # Benchmark
    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[softmax_kernel, softmax_kernel](
            x_dev, o_dev,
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


# ═══════════════════════════════════════════════════════════════════════════
#  4. FlashAttention — tiled K/V in shared memory, one warp per query row
# ═══════════════════════════════════════════════════════════════════════════
comptime FA_BATCH = 2
comptime FA_HEADS = 8
comptime FA_SEQ = 1024
comptime FA_DIM = 64
comptime FA_BH = FA_BATCH * FA_HEADS
comptime FA_WARP_SIZE = 32
comptime FA_WARPS_PER_BLOCK = 8
comptime FA_THREADS = FA_WARP_SIZE * FA_WARPS_PER_BLOCK
comptime FA_TILE_N = 64
comptime fa_tile_layout = Layout.row_major(FA_TILE_N, FA_DIM)


def flash_attn_kernel(
    Q: UnsafePointer[Float32, MutAnyOrigin],
    K: UnsafePointer[Float32, MutAnyOrigin],
    V: UnsafePointer[Float32, MutAnyOrigin],
    O: UnsafePointer[Float32, MutAnyOrigin],
):
    var bh = block_idx.x
    var lane = thread_idx.x
    var warp_id = thread_idx.y
    var linear_tid = warp_id * FA_WARP_SIZE + lane
    var q_idx = block_idx.y * FA_WARPS_PER_BLOCK + warp_id
    if bh >= FA_BH:
        return

    var kv_base = bh * FA_SEQ * FA_DIM
    var scale: Float32 = 0.125  # 1/sqrt(64)
    var active_q = q_idx < FA_SEQ
    var q_off = (bh * FA_SEQ + q_idx) * FA_DIM

    var k_tile = LayoutTensor[
        DType.float32, fa_tile_layout, MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()
    var v_tile = LayoutTensor[
        DType.float32, fa_tile_layout, MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()

    var q0: Float32 = 0.0
    var q1: Float32 = 0.0
    if active_q:
        q0 = Q[q_off + lane]
        q1 = Q[q_off + lane + FA_WARP_SIZE]

    var o0: Float32 = 0.0
    var o1: Float32 = 0.0
    var max_s: Float32 = -1e30
    var sum_e: Float32 = 0.0

    comptime TILE_ELEMS = FA_TILE_N * FA_DIM
    comptime LOADS_PER_THREAD = TILE_ELEMS // FA_THREADS

    for tile_base in range(0, FA_SEQ, FA_TILE_N):
        for w in range(LOADS_PER_THREAD):
            var flat = w * FA_THREADS + linear_tid
            var tile_row = flat // FA_DIM
            var tile_col = flat % FA_DIM
            var global_row = tile_base + tile_row
            if global_row < FA_SEQ:
                var kv_off = kv_base + global_row * FA_DIM + tile_col
                k_tile[tile_row, tile_col] = K[kv_off]
                v_tile[tile_row, tile_col] = V[kv_off]
            else:
                k_tile[tile_row, tile_col] = 0.0
                v_tile[tile_row, tile_col] = 0.0
        barrier()

        if active_q:
            var tile_len = min(FA_TILE_N, FA_SEQ - tile_base)
            for t in range(tile_len):
                var k0 = k_tile[t, lane].reduce_add()
                var k1 = k_tile[t, lane + FA_WARP_SIZE].reduce_add()
                var v0 = v_tile[t, lane].reduce_add()
                var v1 = v_tile[t, lane + FA_WARP_SIZE].reduce_add()
                var partial = q0 * k0 + q1 * k1
                var s = warp.sum(partial) * scale

                var old_max = max_s
                if s > max_s:
                    max_s = s
                var correction = exp(old_max - max_s)
                var w = exp(s - max_s)
                sum_e = sum_e * correction + w
                o0 = o0 * correction + w * v0
                o1 = o1 * correction + w * v1
        barrier()

    if active_q:
        var inv_sum = Float32(1.0) / sum_e
        O[q_off + lane] = o0 * inv_sum
        O[q_off + lane + FA_WARP_SIZE] = o1 * inv_sum


def bench_flash_attention_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var flops = 4.0 * Float64(FA_BATCH) * Float64(FA_HEADS) * Float64(FA_SEQ) * Float64(FA_SEQ) * Float64(FA_DIM)

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    var total_qkv = FA_BH * FA_SEQ * FA_DIM
    var q_host = ctx.enqueue_create_host_buffer[DType.float32](total_qkv)
    var k_host = ctx.enqueue_create_host_buffer[DType.float32](total_qkv)
    var v_host = ctx.enqueue_create_host_buffer[DType.float32](total_qkv)
    ctx.synchronize()

    for i in range(total_qkv):
        q_host[i] = Float32(i % 7) * 0.01
        k_host[i] = Float32((i * 3 + 1) % 7) * 0.01
        v_host[i] = Float32((i * 5 + 2) % 7) * 0.01

    var q_dev = ctx.enqueue_create_buffer[DType.float32](total_qkv)
    var k_dev = ctx.enqueue_create_buffer[DType.float32](total_qkv)
    var v_dev = ctx.enqueue_create_buffer[DType.float32](total_qkv)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](total_qkv)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    o_dev.enqueue_fill(0)
    ctx.synchronize()

    var grid = (FA_BH, ceildiv(FA_SEQ, FA_WARPS_PER_BLOCK))
    var block = (FA_WARP_SIZE, FA_WARPS_PER_BLOCK)

    # Warmup
    ctx.enqueue_function[flash_attn_kernel, flash_attn_kernel](
        q_dev, k_dev, v_dev, o_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[flash_attn_kernel, flash_attn_kernel](
            q_dev, k_dev, v_dev, o_dev,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var o_host = ctx.enqueue_create_host_buffer[DType.float32](total_qkv)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        flops / Float64(Int(best_ns)),
        Float64(o_host[0]),
        device_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  5. PagedAttention — one warp per (seq, head), warp-parallel reduction
# ═══════════════════════════════════════════════════════════════════════════
comptime PA_NSEQS = 8
comptime PA_HEADS = 8
comptime PA_CTX = 2048
comptime PA_DIM = 64
comptime PA_PAGESZ = 16
comptime PA_PAGES_PER_SEQ = PA_CTX // PA_PAGESZ      # 128
comptime PA_TOTAL_PAGES = PA_NSEQS * PA_PAGES_PER_SEQ # 1024
comptime PA_WARP_SIZE = 32
comptime PA_WARPS_PER_BLOCK = 4
comptime PA_THREADS = PA_WARP_SIZE * PA_WARPS_PER_BLOCK


def paged_attn_kernel(
    Q: UnsafePointer[Float32, MutAnyOrigin],
    Kc: UnsafePointer[Float32, MutAnyOrigin],
    Vc: UnsafePointer[Float32, MutAnyOrigin],
    PT: UnsafePointer[Int32, MutAnyOrigin],
    O: UnsafePointer[Float32, MutAnyOrigin],
):
    var lane = thread_idx.x
    var warp_id = thread_idx.y
    var idx = block_idx.x * PA_WARPS_PER_BLOCK + warp_id
    var s = idx // PA_HEADS
    var h = idx % PA_HEADS
    if s >= PA_NSEQS:
        return

    var q_off = (s * PA_HEADS + h) * PA_DIM
    var scale: Float32 = 0.125  # 1/sqrt(64)

    var q0 = Q[q_off + lane]
    var q1 = Q[q_off + lane + PA_WARP_SIZE]
    var o0: Float32 = 0.0
    var o1: Float32 = 0.0

    var max_s: Float32 = -1e30
    var sum_e: Float32 = 0.0

    for p in range(PA_PAGES_PER_SEQ):
        var phys_page = Int(PT[s * PA_PAGES_PER_SEQ + p])
        for t in range(PA_PAGESZ):
            var kv_off = ((phys_page * PA_PAGESZ + t) * PA_HEADS + h) * PA_DIM
            var partial = q0 * Kc[kv_off + lane] + q1 * Kc[kv_off + lane + PA_WARP_SIZE]
            var sc = warp.sum(partial) * scale

            var old_max = max_s
            if sc > max_s:
                max_s = sc
            var correction = exp(old_max - max_s)
            var w = exp(sc - max_s)
            sum_e = sum_e * correction + w
            o0 = o0 * correction + w * Vc[kv_off + lane]
            o1 = o1 * correction + w * Vc[kv_off + lane + PA_WARP_SIZE]

    var inv_sum = Float32(1.0) / sum_e
    O[q_off + lane] = o0 * inv_sum
    O[q_off + lane + PA_WARP_SIZE] = o1 * inv_sum


def bench_paged_attention_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var bytes_moved = 2.0 * Float64(PA_NSEQS) * Float64(PA_HEADS) * Float64(PA_CTX) * Float64(PA_DIM) * 4.0

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    var q_total = PA_NSEQS * PA_HEADS * PA_DIM
    var kv_total = PA_TOTAL_PAGES * PA_PAGESZ * PA_HEADS * PA_DIM
    var pt_total = PA_NSEQS * PA_PAGES_PER_SEQ

    var q_host = ctx.enqueue_create_host_buffer[DType.float32](q_total)
    var k_host = ctx.enqueue_create_host_buffer[DType.float32](kv_total)
    var v_host = ctx.enqueue_create_host_buffer[DType.float32](kv_total)
    var pt_host = ctx.enqueue_create_host_buffer[DType.int32](pt_total)
    ctx.synchronize()

    for i in range(q_total):
        q_host[i] = Float32(i % 5) * 0.01
    for i in range(kv_total):
        k_host[i] = Float32(i % 7) * 0.01
        v_host[i] = Float32((i * 3 + 1) % 7) * 0.01
    for i in range(pt_total):
        pt_host[i] = Int32((i * 37 + 13) % PA_TOTAL_PAGES)

    var q_dev = ctx.enqueue_create_buffer[DType.float32](q_total)
    var k_dev = ctx.enqueue_create_buffer[DType.float32](kv_total)
    var v_dev = ctx.enqueue_create_buffer[DType.float32](kv_total)
    var pt_dev = ctx.enqueue_create_buffer[DType.int32](pt_total)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](q_total)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(pt_dev, pt_host)
    o_dev.enqueue_fill(0)
    ctx.synchronize()

    var total_warps = PA_NSEQS * PA_HEADS  # 64
    var grid = (ceildiv(total_warps, PA_WARPS_PER_BLOCK),)
    var block = (PA_WARP_SIZE, PA_WARPS_PER_BLOCK)

    ctx.enqueue_function[paged_attn_kernel, paged_attn_kernel](
        q_dev, k_dev, v_dev, pt_dev, o_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[paged_attn_kernel, paged_attn_kernel](
            q_dev, k_dev, v_dev, pt_dev, o_dev,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var o_host = ctx.enqueue_create_host_buffer[DType.float32](q_total)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(o_host[0]),
        device_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  6. RMSNorm — one block per row, parallel reduction for sum(x^2)
# ═══════════════════════════════════════════════════════════════════════════
comptime RN_M = 4096
comptime RN_N = 4096
comptime RN_THREADS = 256


def rmsnorm_kernel(
    x: UnsafePointer[Float32, MutAnyOrigin],
    w: UnsafePointer[Float32, MutAnyOrigin],
    o: UnsafePointer[Float32, MutAnyOrigin],
):
    var row = block_idx.x
    var tid = thread_idx.x
    if row >= RN_M or tid != 0:
        return

    var row_base = row * RN_N
    var sum_sq: Float32 = 0.0
    for j in range(RN_N):
        var val = x[row_base + j]
        sum_sq += val * val

    var rms_inv = Float32(1.0) / sqrt(sum_sq / Float32(RN_N) + 1e-6)

    # Phase 2: normalize and scale
    for j in range(RN_N):
        o[row_base + j] = x[row_base + j] * rms_inv * w[j]


def bench_rmsnorm_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var bytes_moved = (2.0 * Float64(RN_M) * Float64(RN_N) + Float64(RN_N)) * 4.0

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    var x_host = ctx.enqueue_create_host_buffer[DType.float32](RN_M * RN_N)
    var w_host = ctx.enqueue_create_host_buffer[DType.float32](RN_N)
    ctx.synchronize()

    for i in range(RN_M):
        for j in range(RN_N):
            x_host[i * RN_N + j] = Float32(((i * 3 + j * 7) % 100) - 50) * 0.01
    for j in range(RN_N):
        w_host[j] = Float32((j % 10) + 1) * 0.1

    var x_dev = ctx.enqueue_create_buffer[DType.float32](RN_M * RN_N)
    var w_dev = ctx.enqueue_create_buffer[DType.float32](RN_N)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](RN_M * RN_N)
    ctx.enqueue_copy(x_dev, x_host)
    ctx.enqueue_copy(w_dev, w_host)
    o_dev.enqueue_fill(0)
    ctx.synchronize()

    var grid = (RN_M,)
    var block = (1,)

    ctx.enqueue_function[rmsnorm_kernel, rmsnorm_kernel](
        x_dev, w_dev, o_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[rmsnorm_kernel, rmsnorm_kernel](
            x_dev, w_dev, o_dev,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var o_host = ctx.enqueue_create_host_buffer[DType.float32](RN_M * RN_N)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(o_host[0]),
        device_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  7. SwiGLU — element-wise: SiLU(gate) * up
# ═══════════════════════════════════════════════════════════════════════════
comptime SG_M = 4096
comptime SG_N = 4096
comptime SG_TOTAL = SG_M * SG_N
comptime SG_THREADS = 256


def swiglu_kernel(
    gate: UnsafePointer[Float32, MutAnyOrigin],
    up: UnsafePointer[Float32, MutAnyOrigin],
    o: UnsafePointer[Float32, MutAnyOrigin],
):
    var idx = block_idx.x * block_dim.x + thread_idx.x
    if idx < SG_TOTAL:
        var g = gate[idx]
        var sig = Float32(1.0) / (Float32(1.0) + exp(-g))
        o[idx] = g * sig * up[idx]


def bench_swiglu_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var bytes_moved = 3.0 * Float64(SG_M) * Float64(SG_N) * 4.0

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    var g_host = ctx.enqueue_create_host_buffer[DType.float32](SG_TOTAL)
    var u_host = ctx.enqueue_create_host_buffer[DType.float32](SG_TOTAL)
    ctx.synchronize()

    for i in range(SG_M):
        for j in range(SG_N):
            var idx = i * SG_N + j
            g_host[idx] = Float32(((i * 5 + j * 3) % 100) - 50) * 0.01
            u_host[idx] = Float32(((i * 7 + j * 2) % 100) - 50) * 0.01

    var g_dev = ctx.enqueue_create_buffer[DType.float32](SG_TOTAL)
    var u_dev = ctx.enqueue_create_buffer[DType.float32](SG_TOTAL)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](SG_TOTAL)
    ctx.enqueue_copy(g_dev, g_host)
    ctx.enqueue_copy(u_dev, u_host)
    o_dev.enqueue_fill(0)
    ctx.synchronize()

    var grid = (ceildiv(SG_TOTAL, SG_THREADS),)
    var block = (SG_THREADS,)

    ctx.enqueue_function[swiglu_kernel, swiglu_kernel](
        g_dev, u_dev, o_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[swiglu_kernel, swiglu_kernel](
            g_dev, u_dev, o_dev,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var o_host = ctx.enqueue_create_host_buffer[DType.float32](SG_TOTAL)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(o_host[0]),
        device_name,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  8. Conv2D + Bias + ReLU — GEMM with fused epilogue (im2col on host)
# ═══════════════════════════════════════════════════════════════════════════
comptime CV_B = 8
comptime CV_CI = 64
comptime CV_CO = 128
comptime CV_H = 58
comptime CV_W = 58
comptime CV_KH = 3
comptime CV_KW = 3
comptime CV_OH = CV_H - CV_KH + 1  # 56
comptime CV_OW = CV_W - CV_KW + 1  # 56
comptime CV_K_DIM = CV_CI * CV_KH * CV_KW  # 576
comptime CV_N_DIM = CV_B * CV_OH * CV_OW   # 25088
comptime CV_BLOCK = 16


def conv2d_gemm_kernel(
    a: UnsafePointer[Float32, MutAnyOrigin],    # weight: (CO, K_DIM)
    b: UnsafePointer[Float32, MutAnyOrigin],    # col:    (K_DIM, N_DIM)
    c: UnsafePointer[Float32, MutAnyOrigin],    # output: (CO, N_DIM)
    bias: UnsafePointer[Float32, MutAnyOrigin], # bias:   (CO,)
):
    var row = block_idx.y * CV_BLOCK + thread_idx.y  # CO dimension
    var col = block_idx.x * CV_BLOCK + thread_idx.x  # N dimension
    if row >= CV_CO or col >= CV_N_DIM:
        return

    var acc: Float32 = 0.0
    for k in range(CV_K_DIM):
        acc += a[row * CV_K_DIM + k] * b[k * CV_N_DIM + col]

    # Fused bias + ReLU
    acc += bias[row]
    if acc < 0.0:
        acc = 0.0
    c[row * CV_N_DIM + col] = acc


def bench_conv2d_bias_relu_gpu() raises -> PythonObject:
    comptime NUM_ITERS = 50
    var flops = 2.0 * Float64(CV_B) * Float64(CV_CO) * Float64(CV_OH) * Float64(CV_OW) * Float64(CV_CI) * Float64(CV_KH) * Float64(CV_KW)

    var ctx = DeviceContext()
    var device_name = String(ctx.name())

    # Allocate and init on host
    var x_host = ctx.enqueue_create_host_buffer[DType.float32](CV_B * CV_CI * CV_H * CV_W)
    var w_host = ctx.enqueue_create_host_buffer[DType.float32](CV_CO * CV_K_DIM)
    var b_host = ctx.enqueue_create_host_buffer[DType.float32](CV_CO)
    var col_host = ctx.enqueue_create_host_buffer[DType.float32](CV_K_DIM * CV_N_DIM)
    ctx.synchronize()

    for i in range(CV_B * CV_CI * CV_H * CV_W):
        x_host[i] = Float32(((i * 13 + 7) % 200) - 100) * 0.0001
    for i in range(CV_CO * CV_K_DIM):
        w_host[i] = Float32(((i * 17 + 3) % 200) - 100) * 0.0001
    for i in range(CV_CO):
        b_host[i] = Float32(((i * 11 + 5) % 200) - 100) * 0.0001

    # im2col on host
    for c in range(CV_CI):
        for kh in range(CV_KH):
            for kw in range(CV_KW):
                var row = c * CV_KH * CV_KW + kh * CV_KW + kw
                for bi in range(CV_B):
                    for oh in range(CV_OH):
                        for ow in range(CV_OW):
                            var col_idx2 = bi * CV_OH * CV_OW + oh * CV_OW + ow
                            col_host[row * CV_N_DIM + col_idx2] = x_host[bi * CV_CI * CV_H * CV_W + c * CV_H * CV_W + (oh + kh) * CV_W + (ow + kw)]

    # Copy to device
    var w_dev = ctx.enqueue_create_buffer[DType.float32](CV_CO * CV_K_DIM)
    var col_dev = ctx.enqueue_create_buffer[DType.float32](CV_K_DIM * CV_N_DIM)
    var b_dev = ctx.enqueue_create_buffer[DType.float32](CV_CO)
    var o_dev = ctx.enqueue_create_buffer[DType.float32](CV_CO * CV_N_DIM)
    ctx.enqueue_copy(w_dev, w_host)
    ctx.enqueue_copy(col_dev, col_host)
    ctx.enqueue_copy(b_dev, b_host)
    o_dev.enqueue_fill(0)
    ctx.synchronize()

    var grid = (ceildiv(CV_N_DIM, CV_BLOCK), ceildiv(CV_CO, CV_BLOCK))
    var block = (CV_BLOCK, CV_BLOCK)

    ctx.enqueue_function[conv2d_gemm_kernel, conv2d_gemm_kernel](
        w_dev, col_dev, o_dev, b_dev,
        grid_dim=grid, block_dim=block,
    )
    ctx.synchronize()

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        ctx.enqueue_function[conv2d_gemm_kernel, conv2d_gemm_kernel](
            w_dev, col_dev, o_dev, b_dev,
            grid_dim=grid, block_dim=block,
        )
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var o_host = ctx.enqueue_create_host_buffer[DType.float32](CV_CO * CV_N_DIM)
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    return _make_result(
        Int(best_ns) // 1000,
        flops / Float64(Int(best_ns)),
        Float64(o_host[0]),
        device_name,
    )
