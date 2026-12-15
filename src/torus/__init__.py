"""TORUS (.tor): Native Compiled Programming Language for Arithmetic Tensor Geometry."""

from torus.ast_nodes import TorusError, TypeSpec
from torus.compiler import CompileResult, compile_file, compile_source, load_compiled_lib
from torus.gpu import GpuBuffer, TorusGpuBackend, get_gpu, gpu_available
from torus.parser import parse_source
from torus.typecheck import CheckReport, check_program, theorem_2_1_min_rank

__all__ = [
    "TorusError",
    "TypeSpec",
    "CheckReport",
    "CompileResult",
    "GpuBuffer",
    "TorusGpuBackend",
    "get_gpu",
    "gpu_available",
    "parse_source",
    "check_program",
    "theorem_2_1_min_rank",
    "compile_source",
    "compile_file",
    "load_compiled_lib",
]
