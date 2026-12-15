"""Unit tests for the TORUS (.tor) compiler frontend, Theorem 2.1 verifier, optimizer, and native backend."""

from __future__ import annotations

import ctypes
import subprocess
import unittest
from pathlib import Path

import numpy as np

from torus import TorusError, check_program, compile_file, compile_source, load_compiled_lib, parse_source
from torus.optimizer import optimize_program


PROGRAMS_DIR = Path(__file__).resolve().parents[1] / "programs"


class TestTorusCompiler(unittest.TestCase):
    def test_theorem_2_1_compile_time_rejection_and_acceptance(self) -> None:
        """@theorem21 enforces the rank floor strictly when shared_index=true is attested,
        while @rank_budget emits an advisory warning for arbitrary matrices (e.g. diag(1,2))."""
        # 1. Missing shared_index=true precondition must be rejected with clear diagnostic.
        missing_precond = """
        @theorem21(source_rank=32, eps=0.05)
        export fn unguarded(op: two_error<24, 2, 4>, x: f64[], y: f64[]) -> void {
            two_error_matvec(op, x, y);
        }
        """
        with self.assertRaises(TorusError) as ctx_pre:
            check_program(parse_source(missing_precond))
        self.assertIn("shared_index=true", str(ctx_pre.exception))

        # 2. Under shared_index=true, rank 4 < floor (~20.89) MUST fail!
        bad_src = """
        @theorem21(source_rank=32, eps=0.05, shared_index=true)
        export fn bad_kernel(op: two_error<4, 2, 4>, x: f64[], y: f64[]) -> void {
            two_error_matvec(op, x, y);
        }
        """
        with self.assertRaises(TorusError) as ctx:
            check_program(parse_source(bad_src))
        self.assertIn("Theorem 2.1 Rank-Conservation Violation", str(ctx.exception))

        # 3. Under shared_index=true, rank 24 >= floor (~20.89) must pass!
        good_src = """
        @theorem21(source_rank=32, eps=0.05, shared_index=true)
        export fn good_kernel(op: two_error<24, 2, 4>, x: f64[], y: f64[]) -> void {
            two_error_matvec(op, x, y);
        }
        """
        rep = check_program(parse_source(good_src))
        self.assertEqual(len(rep.theorem21_checks), 1)
        self.assertIn("OK", rep.theorem21_checks[0])

        # 4. Arbitrary-matrix counterexample: Y = diag(1, 2) = diag(1, 0) + 2*diag(0, 1)
        #    has r=2, b=0, q=1, eps=0, yet rank(Z)=1 < 2 and exact zero error.
        #    @rank_budget MUST accept it with an advisory warning.
        y = np.diag([1.0, 2.0])
        z = np.diag([1.0, 0.0])
        k = np.diag([0.0, 1.0])
        self.assertEqual(int(np.linalg.matrix_rank(y)), 2)
        self.assertEqual(int(np.linalg.matrix_rank(z)), 1)
        self.assertEqual(float(np.linalg.norm(y - (z + 2.0 * k))), 0.0)

        ce_src = """
        @rank_budget(source_rank=2, eps=0.0)
        export fn diag_counterexample(op: two_error<1, 0, 1>, x: f64[], out: f64[]) -> void {
            two_error_matvec(op, x, out);
        }
        """
        rep_ce = check_program(parse_source(ce_src))
        self.assertEqual(len(rep_ce.warnings), 1)
        self.assertIn("advisory @rank_budget", rep_ce.warnings[0])

    def test_dyadic_bit_width_static_safety(self) -> None:
        """dyadic<B, Q> with B + Q > 52 must fail compile-time safety check."""
        bad = """
        export fn overflow_bits(x: dyadic<30, 30>) -> f64 {
            return x as f64;
        }
        """
        with self.assertRaises(TorusError):
            check_program(parse_source(bad))

    def test_dyadic_snapping_and_power_of_two_strength_reduction(self) -> None:
        """dyadic<2, 4> variables automatically snap to 2^-2 grid and / 8.0 reduces to * 0.125."""
        src = """
        export fn snap_and_shift(v: f64) -> f64 {
            let mut d: dyadic<2, 4> = v;
            d += 0.10;
            return (d as f64) / 8.0;
        }
        """
        prog = parse_source(src)
        check_program(prog)
        stats = optimize_program(prog)
        self.assertEqual(stats.dyadic_shifts_reduced, 1)

        lib, _ = load_compiled_lib(src, is_file=False)
        lib.snap_and_shift.argtypes = [ctypes.c_double]
        lib.snap_and_shift.restype = ctypes.c_double
        # 3.14 -> snaps to 3.25; 3.25 + 0.10 = 3.35 -> snaps to 3.25; 3.25 / 8.0 = 0.40625
        self.assertAlmostEqual(lib.snap_and_shift(3.14), 0.40625, places=12)

    def test_standalone_elf_compilation_and_execution(self) -> None:
        """torusc must compile a standalone .tor program to a native ELF binary that executes cleanly."""
        res = compile_file(PROGRAMS_DIR / "demo_standalone.tor", shared=False)
        proc = subprocess.run([str(res.output_path)], capture_output=True, text=True, check=True)
        lines = [line.strip() for line in proc.stdout.strip().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertAlmostEqual(float(lines[0]), 3.25, places=5)
        self.assertAlmostEqual(float(lines[1]), 0.40625, places=5)

    def test_compiler_injected_verify_crt_decorator(self) -> None:
        """@verify(crt, probes=6) automatically synthesizes exact dual odd-prime CRT check."""
        src = """
        @verify(crt, probes=6)
        export fn check_prod(a: i64[], b: i64[], c: i64[], m: i64, d: i64, n: i64) -> i32 {
            return crt_check_status;
        }
        """
        lib, res = load_compiled_lib(src, is_file=False)
        self.assertEqual(res.opt_stats.crt_shadows_injected, 1)
        lib.check_prod.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ]
        lib.check_prod.restype = ctypes.c_int32

        rng = np.random.default_rng(7)
        a = np.ascontiguousarray(rng.integers(-400, 401, size=(64, 48), dtype=np.int64))
        b = np.ascontiguousarray(rng.integers(-400, 401, size=(48, 64), dtype=np.int64))
        c = np.ascontiguousarray(a @ b)
        self.assertEqual(lib.check_prod(a.ctypes.data, b.ctypes.data, c.ctypes.data, 64, 48, 64), 1)

        # Exact 2^32 wraparound overflow -> MUST return 0!
        c_ov = c.copy()
        c_ov[10, 20] += (1 << 32)
        self.assertEqual(lib.check_prod(a.ctypes.data, b.ctypes.data, c_ov.ctypes.data, 64, 48, 64), 0)

        # Targeted PRIME_1 (1000003) attack -> caught by PRIME_2 (1000033)!
        c_p1 = c.copy()
        c_p1[3, 9] += 1000003
        self.assertEqual(lib.check_prod(a.ctypes.data, b.ctypes.data, c_p1.ctypes.data, 64, 48, 64), 0)

    def test_parallel_simd_decorator_and_reduction_inference(self) -> None:
        """@parallel(simd) automatically infers OpenMP reduction(+:...) and matches exact dot product."""
        src = """
        export fn par_dot(a: f64[], b: f64[], n: i64) -> f64 {
            let mut acc: f64 = 0.0;
            @parallel(simd)
            for i in 0..n {
                acc += a[i] * b[i];
            }
            return acc;
        }
        """
        lib, res = load_compiled_lib(src, is_file=False)
        self.assertEqual(res.opt_stats.parallel_loops_marked, 1)
        self.assertIn("reduction(+:acc)", res.c_source)
        lib.par_dot.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        lib.par_dot.restype = ctypes.c_double
        rng = np.random.default_rng(13)
        a = np.ascontiguousarray(rng.standard_normal(50000), dtype=np.float64)
        b = np.ascontiguousarray(rng.standard_normal(50000), dtype=np.float64)
        self.assertAlmostEqual(lib.par_dot(a.ctypes.data, b.ctypes.data, 50000), float(np.dot(a, b)), places=8)


if __name__ == "__main__":
    unittest.main()
