"""End-to-End TORUS Compiler Driver (`torusc`).

Compiles `.tor` source files through:
  1. Lexer & Parser (`torus.parser`)
  2. Static Type Checker & Compile-Time Theorem 2.1 Verifier (`torus.typecheck`)
  3. ATG IR Optimization & `@verify` Shadow Synthesis (`torus.optimizer`)
  4. Native C11/AVX-512 Codegen (`torus.codegen_c`)
  5. Native Backend (`clang -O3 -march=native -funroll-loops -fno-math-errno`)
     producing either a standalone native executable OR a loadable `.so` shared library!
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from torus._paths import get_cache_dir, get_runtime_dir
from torus.ast_nodes import TorusError
from torus.codegen_c import emit_c_source
from torus.optimizer import OptStats, optimize_program
from torus.parser import parse_source
from torus.typecheck import CheckReport, check_program


RUNTIME_DIR = get_runtime_dir()


@dataclass
class CompileResult:
    """Result of compiling a TORUS (.tor) module."""

    output_path: Path
    c_source: str
    check_report: CheckReport
    opt_stats: OptStats
    compiler_cmd: list[str]


@functools.lru_cache(maxsize=1)
def _pick_c_compiler() -> tuple[str, bool]:
    """Select native C compiler, preferring GCC/Clang with OpenMP support."""
    # Prefer gcc when available since libgomp ships with GCC on Linux!
    for cc in ("gcc", "clang", "cc"):
        path = shutil.which(cc)
        if not path:
            continue
        # Quick probe whether -fopenmp works with this compiler
        probe = subprocess.run(
            [path, "-fopenmp", "-x", "c", "-", "-fsyntax-only"],
            input="#include <omp.h>\nint x;\n",
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            return path, True
    for cc in ("clang", "gcc", "cc"):
        path = shutil.which(cc)
        if path:
            return path, False
    raise TorusError("No C compiler (gcc/clang/cc) found on PATH")


def compile_source(
    source: str,
    output_path: str | Path | None = None,
    shared: bool = True,
    opt_level: str = "-O3",
    keep_c: bool = False,
) -> CompileResult:
    """Compile TORUS source string to a native `.so` shared library or ELF executable."""
    program = parse_source(source)
    check_rep = check_program(program)
    opt_stats = optimize_program(program)
    c_code = emit_c_source(program, include_header="torus_rt.h")

    cc, has_omp = _pick_c_compiler()
    rt_dir = get_runtime_dir()
    if output_path is None:
        rt_bytes = (rt_dir / "torus_rt.h").read_bytes()
        tag = f"{cc}:omp={int(has_omp)}:{opt_level}:shared={int(shared)}".encode("utf-8")
        h = hashlib.sha256(c_code.encode("utf-8") + rt_bytes + tag).hexdigest()[:16]
        cache_dir = get_cache_dir()
        suffix = ".so" if shared else ""
        out_p = cache_dir / f"torus_{h}{suffix}"
        if out_p.exists() and not keep_c:
            return CompileResult(
                output_path=out_p,
                c_source=c_code,
                check_report=check_rep,
                opt_stats=opt_stats,
                compiler_cmd=[],
            )
    else:
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

    pid = os.getpid()
    c_path = out_p.with_suffix(".c") if keep_c else out_p.with_name(f".{out_p.stem}.{pid}.c")
    tmp_out = out_p.with_name(f".{out_p.name}.{pid}.tmp")
    c_path.write_text(c_code, encoding="utf-8")

    # Strict IEEE-754 + Zen-5/AVX-512 + OpenMP multi-core native compilation!
    cmd = [
        cc,
        opt_level,
        "-march=native",
        "-funroll-loops",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-std=c11",
        f"-I{rt_dir}",
    ]
    if has_omp:
        cmd.append("-fopenmp")
    if shared:
        cmd.extend(["-shared", "-fPIC"])
    cmd.extend([str(c_path), "-o", str(tmp_out), "-lm"])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if not keep_c and c_path.exists():
        c_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise TorusError(
            f"Native backend compilation failed ({cc}):\n{proc.stderr}\n--- Generated C ---\n{c_code[:2000]}"
        )
    os.replace(tmp_out, out_p)

    return CompileResult(
        output_path=out_p,
        c_source=c_code,
        check_report=check_rep,
        opt_stats=opt_stats,
        compiler_cmd=cmd,
    )


def compile_file(
    tor_path: str | Path,
    output_path: str | Path | None = None,
    shared: bool = True,
    opt_level: str = "-O3",
    keep_c: bool = False,
) -> CompileResult:
    """Compile a `.tor` file from disk."""
    src = Path(tor_path).read_text(encoding="utf-8")
    return compile_source(
        src,
        output_path=output_path,
        shared=shared,
        opt_level=opt_level,
        keep_c=keep_c,
    )


def load_compiled_lib(tor_path_or_source: str | Path, is_file: bool = True) -> tuple[ctypes.CDLL, CompileResult]:
    """Compile a `.tor` file (or source string) to a native `.so` and load it via ctypes."""
    res = compile_file(tor_path_or_source, shared=True) if is_file else compile_source(str(tor_path_or_source), shared=True)
    lib = ctypes.CDLL(str(res.output_path))
    return lib, res
