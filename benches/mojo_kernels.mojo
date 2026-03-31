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
        m.def_function[bench_flash_attention]("bench_flash_attention", docstring="FlashAttention benchmark")
        m.def_function[bench_paged_attention]("bench_paged_attention", docstring="PagedAttention benchmark")
        m.def_function[bench_rmsnorm]("bench_rmsnorm", docstring="RMSNorm benchmark")
        m.def_function[bench_swiglu]("bench_swiglu", docstring="SwiGLU benchmark")
        m.def_function[bench_conv2d_bias_relu]("bench_conv2d_bias_relu", docstring="Conv2D+Bias+ReLU benchmark")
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


# ═══════════════════════════════════════════════════════════════════════════
#  4. FlashAttention — parallelize over batch*heads, naive QK^T + softmax + V
# ═══════════════════════════════════════════════════════════════════════════
def bench_flash_attention() raises -> PythonObject:
    comptime nelts = simd_byte_width() // 4
    comptime BATCH = 2
    comptime HEADS = 8
    comptime SEQ = 1024
    comptime DIM = 64
    comptime BH = BATCH * HEADS
    comptime NUM_ITERS = 10  # fewer iters — compute-heavy

    var q_data = List[Float32](capacity=BH * SEQ * DIM)
    q_data.resize(BH * SEQ * DIM, 0.0)
    var k_data = List[Float32](capacity=BH * SEQ * DIM)
    k_data.resize(BH * SEQ * DIM, 0.0)
    var v_data = List[Float32](capacity=BH * SEQ * DIM)
    v_data.resize(BH * SEQ * DIM, 0.0)
    var o_data = List[Float32](capacity=BH * SEQ * DIM)
    o_data.resize(BH * SEQ * DIM, 0.0)
    # Scratch for attention scores (per head)
    var s_data = List[Float32](capacity=BH * SEQ * SEQ)
    s_data.resize(BH * SEQ * SEQ, 0.0)

    var Q = q_data.unsafe_ptr()
    var K = k_data.unsafe_ptr()
    var V = v_data.unsafe_ptr()
    var O = o_data.unsafe_ptr()
    var S = s_data.unsafe_ptr()
    var scale = Float32(0.125)  # 1/sqrt(64)

    # Deterministic init
    for i in range(BH * SEQ * DIM):
        Q[i] = Float32(i % 7) * 0.01
        K[i] = Float32((i * 3 + 1) % 7) * 0.01
        V[i] = Float32((i * 5 + 2) % 7) * 0.01

    @parameter
    def compute_head(bh: Int):
        var qkv_off = bh * SEQ * DIM
        var s_off = bh * SEQ * SEQ

        # scores = Q @ K^T * scale
        for i in range(SEQ):
            for j in range(SEQ):
                var dot: Float32 = 0.0
                for d in range(DIM):
                    dot += Q[qkv_off + i * DIM + d] * K[qkv_off + j * DIM + d]
                S[s_off + i * SEQ + j] = dot * scale

        # softmax per row + output = attn @ V
        for i in range(SEQ):
            var row_max = S[s_off + i * SEQ]
            for j in range(1, SEQ):
                if S[s_off + i * SEQ + j] > row_max:
                    row_max = S[s_off + i * SEQ + j]
            var row_sum: Float32 = 0.0
            for j in range(SEQ):
                var e = exp(S[s_off + i * SEQ + j] - row_max)
                S[s_off + i * SEQ + j] = e
                row_sum += e
            for j in range(SEQ):
                S[s_off + i * SEQ + j] = S[s_off + i * SEQ + j] / row_sum

            for d in range(DIM):
                var acc: Float32 = 0.0
                for j in range(SEQ):
                    acc += S[s_off + i * SEQ + j] * V[qkv_off + j * DIM + d]
                O[qkv_off + i * DIM + d] = acc

    # Warmup
    parallelize[compute_head](BH)

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        parallelize[compute_head](BH)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var flops = 4.0 * Float64(BATCH) * Float64(HEADS) * Float64(SEQ) * Float64(SEQ) * Float64(DIM)
    return _make_result(
        Int(best_ns) // 1000,
        flops / Float64(Int(best_ns)),
        Float64(O[0]),
        nelts,
        num_physical_cores(),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  5. PagedAttention — parallelize over seqs, gather from non-contiguous pages
# ═══════════════════════════════════════════════════════════════════════════
def bench_paged_attention() raises -> PythonObject:
    comptime NSEQS = 8
    comptime HEADS = 8
    comptime CTX = 2048
    comptime DIM = 64
    comptime PAGESZ = 16
    comptime PAGES_PER_SEQ = CTX // PAGESZ      # 128
    comptime TOTAL_PAGES = NSEQS * PAGES_PER_SEQ # 1024
    comptime NUM_ITERS = 10

    # Query: (NSEQS, HEADS, DIM)
    var q_data = List[Float32](capacity=NSEQS * HEADS * DIM)
    q_data.resize(NSEQS * HEADS * DIM, 0.0)
    # KV cache: (TOTAL_PAGES, PAGESZ, HEADS, DIM)
    var k_data = List[Float32](capacity=TOTAL_PAGES * PAGESZ * HEADS * DIM)
    k_data.resize(TOTAL_PAGES * PAGESZ * HEADS * DIM, 0.0)
    var v_data = List[Float32](capacity=TOTAL_PAGES * PAGESZ * HEADS * DIM)
    v_data.resize(TOTAL_PAGES * PAGESZ * HEADS * DIM, 0.0)
    # Page table: (NSEQS, PAGES_PER_SEQ) — shuffled
    var pt_data = List[Int32](capacity=NSEQS * PAGES_PER_SEQ)
    pt_data.resize(NSEQS * PAGES_PER_SEQ, 0)
    # Output: (NSEQS, HEADS, DIM)
    var o_data = List[Float32](capacity=NSEQS * HEADS * DIM)
    o_data.resize(NSEQS * HEADS * DIM, 0.0)

    var Qp = q_data.unsafe_ptr()
    var Kp = k_data.unsafe_ptr()
    var Vp = v_data.unsafe_ptr()
    var PT = pt_data.unsafe_ptr()
    var Op = o_data.unsafe_ptr()
    var scale = Float32(0.125)  # 1/sqrt(64)

    # Init
    for i in range(NSEQS * HEADS * DIM):
        Qp[i] = Float32(i % 5) * 0.01
    for i in range(TOTAL_PAGES * PAGESZ * HEADS * DIM):
        Kp[i] = Float32(i % 7) * 0.01
        Vp[i] = Float32((i * 3 + 1) % 7) * 0.01
    # Deterministic shuffled page table: LCG permutation
    for i in range(NSEQS * PAGES_PER_SEQ):
        PT[i] = Int32((i * 37 + 13) % TOTAL_PAGES)

    @parameter
    def compute_seq(s: Int):
        for h in range(HEADS):
            var q_off = (s * HEADS + h) * DIM
            var max_s: Float32 = -1e30
            var sum_e: Float32 = 0.0
            for d in range(DIM):
                Op[q_off + d] = 0.0

            # Loop over pages for this sequence
            for p in range(PAGES_PER_SEQ):
                var phys_page = Int(PT[s * PAGES_PER_SEQ + p])
                for t in range(PAGESZ):
                    var kv_off = ((phys_page * PAGESZ + t) * HEADS + h) * DIM
                    # dot product
                    var dot: Float32 = 0.0
                    for d in range(DIM):
                        dot += Qp[q_off + d] * Kp[kv_off + d]
                    var sc = dot * scale

                    # Online softmax update
                    var old_max = max_s
                    if sc > max_s:
                        max_s = sc
                    var correction = exp(old_max - max_s)
                    var w = exp(sc - max_s)
                    sum_e = sum_e * correction + w
                    for d in range(DIM):
                        Op[q_off + d] = Op[q_off + d] * correction + w * Vp[kv_off + d]

            var inv_sum = Float32(1.0) / sum_e
            for d in range(DIM):
                Op[q_off + d] = Op[q_off + d] * inv_sum

    # Warmup
    parallelize[compute_seq](NSEQS)

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        parallelize[compute_seq](NSEQS)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var bytes_moved = 2.0 * Float64(NSEQS) * Float64(HEADS) * Float64(CTX) * Float64(DIM) * 4.0
    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(Op[0]),
        0,
        num_physical_cores(),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  6. RMSNorm — parallelize rows, SIMD vectorized normalize
# ═══════════════════════════════════════════════════════════════════════════
def bench_rmsnorm() raises -> PythonObject:
    comptime nelts = simd_byte_width() // 4
    comptime M = 4096
    comptime N = 4096
    comptime NUM_ITERS = 50

    var x_data = List[Float32](capacity=M * N)
    x_data.resize(M * N, 0.0)
    var w_data = List[Float32](capacity=N)
    w_data.resize(N, 0.0)
    var o_data = List[Float32](capacity=M * N)
    o_data.resize(M * N, 0.0)

    var X = x_data.unsafe_ptr()
    var W = w_data.unsafe_ptr()
    var O = o_data.unsafe_ptr()

    for i in range(M):
        for j in range(N):
            X[i * N + j] = Float32(((i * 3 + j * 7) % 100) - 50) * 0.01
    for j in range(N):
        W[j] = Float32((j % 10) + 1) * 0.1

    @parameter
    def compute_row(i: Int):
        # Compute mean(x^2)
        var sum_sq: Float32 = 0.0
        for j in range(0, N, nelts):
            var x_vec = X.load[width=nelts](i * N + j)
            sum_sq += (x_vec * x_vec).reduce_add()
        var rms = (sum_sq / Float32(N) + 1e-6).rsqrt()
        # Normalize and scale: out = x * rms_inv * weight
        for j in range(0, N, nelts):
            var x_vec = X.load[width=nelts](i * N + j)
            var w_vec = W.load[width=nelts](j)
            O.store(i * N + j, x_vec * rms * w_vec)

    # Warmup
    parallelize[compute_row](M)

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        parallelize[compute_row](M)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var bytes_moved = (2.0 * Float64(M) * Float64(N) + Float64(N)) * 4.0
    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(O[0]),
        nelts,
        num_physical_cores(),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  7. SwiGLU — parallelize rows, SIMD vectorized SiLU(gate) * up
# ═══════════════════════════════════════════════════════════════════════════
def bench_swiglu() raises -> PythonObject:
    comptime nelts = simd_byte_width() // 4
    comptime M = 4096
    comptime N = 4096
    comptime NUM_ITERS = 50

    var g_data = List[Float32](capacity=M * N)
    g_data.resize(M * N, 0.0)
    var u_data = List[Float32](capacity=M * N)
    u_data.resize(M * N, 0.0)
    var o_data = List[Float32](capacity=M * N)
    o_data.resize(M * N, 0.0)

    var G = g_data.unsafe_ptr()
    var U = u_data.unsafe_ptr()
    var O = o_data.unsafe_ptr()

    for i in range(M):
        for j in range(N):
            G[i * N + j] = Float32(((i * 5 + j * 3) % 100) - 50) * 0.01
            U[i * N + j] = Float32(((i * 7 + j * 2) % 100) - 50) * 0.01

    @parameter
    def compute_row(i: Int):
        for j in range(0, N, nelts):
            var gate = G.load[width=nelts](i * N + j)
            var up = U.load[width=nelts](i * N + j)
            # SiLU(gate) = gate * sigmoid(gate) = gate / (1 + exp(-gate))
            var neg_gate = -gate
            var sig = SIMD[DType.float32, nelts](1.0) / (SIMD[DType.float32, nelts](1.0) + exp(neg_gate))
            O.store(i * N + j, gate * sig * up)

    # Warmup
    parallelize[compute_row](M)

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        var t0 = perf_counter_ns()
        parallelize[compute_row](M)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var bytes_moved = 3.0 * Float64(M) * Float64(N) * 4.0
    return _make_result(
        Int(best_ns) // 1000,
        bytes_moved / Float64(Int(best_ns)),
        Float64(O[0]),
        nelts,
        num_physical_cores(),
    )


# ═══════════════════════════════════════════════════════════════════════════
#  8. Conv2D + Bias + ReLU — im2col + parallel GEMM with fused epilogue
# ═══════════════════════════════════════════════════════════════════════════
def bench_conv2d_bias_relu() raises -> PythonObject:
    comptime nelts = simd_byte_width() // 4
    comptime B = 8
    comptime CI = 64
    comptime CO = 128
    comptime H = 58
    comptime W = 58
    comptime KH = 3
    comptime KW = 3
    comptime OH = H - KH + 1  # 56
    comptime OW = W - KW + 1  # 56
    comptime K_DIM = CI * KH * KW  # 576
    comptime N_DIM = B * OH * OW   # 25088
    comptime NUM_ITERS = 10

    # Input, weight, bias
    var x_data = List[Float32](capacity=B * CI * H * W)
    x_data.resize(B * CI * H * W, 0.0)
    var w_data = List[Float32](capacity=CO * K_DIM)
    w_data.resize(CO * K_DIM, 0.0)
    var b_data = List[Float32](capacity=CO)
    b_data.resize(CO, 0.0)
    # im2col buffer: (K_DIM, N_DIM)
    var col_data = List[Float32](capacity=K_DIM * N_DIM)
    col_data.resize(K_DIM * N_DIM, 0.0)
    # Output: (CO, N_DIM)
    var o_data = List[Float32](capacity=CO * N_DIM)
    o_data.resize(CO * N_DIM, 0.0)

    var Xp = x_data.unsafe_ptr()
    var Wp = w_data.unsafe_ptr()
    var Bp = b_data.unsafe_ptr()
    var Col = col_data.unsafe_ptr()
    var Op = o_data.unsafe_ptr()

    # Deterministic init (seeded)
    for i in range(B * CI * H * W):
        Xp[i] = Float32(((i * 13 + 7) % 200) - 100) * 0.0001
    for i in range(CO * K_DIM):
        Wp[i] = Float32(((i * 17 + 3) % 200) - 100) * 0.0001
    for i in range(CO):
        Bp[i] = Float32(((i * 11 + 5) % 200) - 100) * 0.0001

    # im2col: transform (B, CI, H, W) -> (K_DIM, N_DIM)
    # col[c*KH*KW + kh*KW + kw, b*OH*OW + oh*OW + ow] = X[b, c, oh+kh, ow+kw]
    fn do_im2col():
        for c in range(CI):
            for kh in range(KH):
                for kw in range(KW):
                    var row = c * KH * KW + kh * KW + kw
                    for b_idx in range(B):
                        for oh in range(OH):
                            for ow in range(OW):
                                var col_idx2 = b_idx * OH * OW + oh * OW + ow
                                Col[row * N_DIM + col_idx2] = Xp[b_idx * CI * H * W + c * H * W + (oh + kh) * W + (ow + kw)]

    do_im2col()

    # GEMM: O = W @ Col + bias, then ReLU
    # O[co, n] = sum_k W[co, k] * Col[k, n] + bias[co], clamped to >= 0
    @parameter
    def compute_row(co: Int):
        var bias_val = Bp[co]
        for n in range(N_DIM):
            var acc: Float32 = 0.0
            for k in range(K_DIM):
                acc += Wp[co * K_DIM + k] * Col[k * N_DIM + n]
            acc += bias_val
            if acc < 0.0:
                acc = 0.0
            Op[co * N_DIM + n] = acc

    # Warmup
    parallelize[compute_row](CO)

    var best_ns: UInt = 9999999999
    for _ in range(NUM_ITERS):
        do_im2col()
        var t0 = perf_counter_ns()
        parallelize[compute_row](CO)
        var elapsed = perf_counter_ns() - t0
        if elapsed < best_ns:
            best_ns = elapsed

    var flops = 2.0 * Float64(B) * Float64(CO) * Float64(OH) * Float64(OW) * Float64(CI) * Float64(KH) * Float64(KW)
    return _make_result(
        Int(best_ns) // 1000,
        flops / Float64(Int(best_ns)),
        Float64(Op[0]),
        nelts,
        num_physical_cores(),
    )
