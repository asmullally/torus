"""CLI entry point for the TORUS compiler (`torusc`)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from torus.ast_nodes import TorusError
from torus.codegen_c import emit_c_source
from torus.compiler import compile_file
from torus.optimizer import optimize_program
from torus.parser import parse_source
from torus.typecheck import check_program


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="torusc",
        description="TORUS (.tor) Native Compiler for Arithmetic Tensor Geometry",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="Type-check & run static Theorem 2.1 checks")
    p_check.add_argument("source", type=Path)

    p_emit = sub.add_parser("emit-c", help="Emit lowered native C11/AVX-512 code")
    p_emit.add_argument("source", type=Path)

    p_build = sub.add_parser("build", help="Compile .tor to native executable or .so")
    p_build.add_argument("source", type=Path)
    p_build.add_argument("-o", "--output", type=Path, required=True)
    p_build.add_argument("--shared", action="store_true", help="Emit .so shared library")
    p_build.add_argument("--keep-c", action="store_true")

    p_run = sub.add_parser("run", help="Compile and execute a standalone .tor program")
    p_run.add_argument("source", type=Path)

    sub.add_parser("gpu-info", help="Probe native NVIDIA/Blackwell NVPTX GPU backend")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            src = args.source.read_text(encoding="utf-8")
            prog = parse_source(src)
            rep = check_program(prog)
            opt = optimize_program(prog)
            print(f"OK: {args.source}")
            for line in rep.theorem21_checks:
                print(f"  [Theorem 2.1] {line}")
            for line in rep.warnings:
                print(f"  [Warning]     {line}")
            for line in rep.verified_functions:
                print(f"  [Verify]      {line}")
            print(
                f"  [Opt] folded={opt.constants_folded}, dyadic_shifts={opt.dyadic_shifts_reduced}, "
                f"crt_injected={opt.crt_shadows_injected}, simd_loops={opt.simd_loops_marked}"
            )
            return 0

        if args.cmd == "emit-c":
            src = args.source.read_text(encoding="utf-8")
            prog = parse_source(src)
            check_program(prog)
            optimize_program(prog)
            print(emit_c_source(prog))
            return 0

        if args.cmd == "build":
            res = compile_file(args.source, output_path=args.output, shared=args.shared, keep_c=args.keep_c)
            print(f"Built {res.output_path}")
            return 0

        if args.cmd == "run":
            res = compile_file(args.source, shared=False)
            proc = subprocess.run([str(res.output_path)])
            return proc.returncode

        if args.cmd == "gpu-info":
            from torus.gpu import get_gpu

            g = get_gpu()
            if g is None:
                print("TORUS GPU backend: unavailable (CPU Zen5 AVX-512 fallback active)")
                return 0
            print(f"TORUS GPU backend: {g.device_name} | arch={g.arch} | SMs={g.sm_count} | kernels={len(g.fns)}")
            return 0

    except (TorusError, OSError) as exc:
        print(f"torusc error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
