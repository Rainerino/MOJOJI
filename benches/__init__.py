from .base import BenchmarkResult, BenchmarkSuite
from .numpy_bench import NumPyBench
from .mojo_bench import MojoCPUBench, MojoGPUBench
from .pytorch_bench import PyTorchBench

# Optional frameworks — import only if their dependencies are available
try:
    from .taichi_bench import TaichiBench
except ImportError:
    TaichiBench = None

try:
    from .triton_bench import TritonBench
except ImportError:
    TritonBench = None

try:
    from .jax_bench import JAXBench
except ImportError:
    JAXBench = None

try:
    from .numba_bench import NumbaBench
except ImportError:
    NumbaBench = None

try:
    from .warp_bench import WarpBench
except ImportError:
    WarpBench = None

try:
    from .sycl_bench import SYCLBench
except ImportError:
    SYCLBench = None

try:
    from .julia_bench import JuliaBench
except ImportError:
    JuliaBench = None

__all__ = [
    "BenchmarkResult",
    "BenchmarkSuite",
    "NumPyBench",
    "TaichiBench",
    "TritonBench",
    "MojoCPUBench",
    "MojoGPUBench",
    "JAXBench",
    "NumbaBench",
    "WarpBench",
    "SYCLBench",
    "JuliaBench",
    "PyTorchBench",
]
