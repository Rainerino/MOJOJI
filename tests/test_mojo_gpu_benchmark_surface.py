import ast
import importlib
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
root_path = str(ROOT)
if root_path not in sys.path:
    sys.path.insert(0, root_path)

MOJO_GPU_METHODS = [
    "gemm",
    "softmax",
    "spmv",
    "flash_attention",
    "paged_attention",
    "rmsnorm",
    "swiglu",
    "conv2d_bias_relu",
]

MOJO_GPU_EXPORTS = [
    "bench_gemm_gpu",
    "bench_softmax_gpu",
    "bench_spmv_gpu",
    "bench_flash_attention_gpu",
    "bench_paged_attention_gpu",
    "bench_rmsnorm_gpu",
    "bench_swiglu_gpu",
    "bench_conv2d_bias_relu_gpu",
]


class MojoGpuBenchmarkSurfaceTest(unittest.TestCase):
    def test_mojo_gpu_python_wrapper_exposes_all_benchmarks(self):
        tree = ast.parse((ROOT / "benches" / "mojo_bench.py").read_text())
        mojo_gpu_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "MojoGPUBench"
        )
        method_names = {
            node.name for node in mojo_gpu_class.body if isinstance(node, ast.FunctionDef)
        }
        for name in MOJO_GPU_METHODS:
            self.assertIn(name, method_names)

    def test_mojo_gpu_module_exports_all_benchmark_entrypoints(self):
        try:
            import mojo.importer  # noqa: F401
        except ModuleNotFoundError as exc:
            self.skipTest(f"mojo.importer unavailable: {exc}")

        benches_dir = ROOT / "benches"
        benches_path = str(benches_dir)
        if benches_path not in sys.path:
            sys.path.insert(0, benches_path)

        module = importlib.import_module("mojo_kernels_gpu")
        for name in MOJO_GPU_EXPORTS:
            self.assertTrue(hasattr(module, name), name)


if __name__ == "__main__":
    unittest.main()
