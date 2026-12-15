"""Static Type Checker & Compile-Time ATG Theorem 2.1 Verifier for TORUS (.tor).

Performs:
1. Full static type checking of scalars, typed slices, structs, and all 6 ATG types:
     dyadic<B, Q>, two_error<R, B, Q>, flat<D>[M], flow_tensor<B, W>,
     phase_circuit<C, D, E, F, Aux>, exterior_basis<R>.
2. Compile-Time Theorem 2.1 Verification & Advisory Rank Budgets:
   - Enforces dyadic bit-width invariants (B >= 0, Q >= 1, B + Q <= 52).
   - Evaluates `@theorem21(source_rank=r, eps=e, shared_index=true)` statically at
     compile time. Per Theorem 2.1 of *Arithmetic Tensor Geometry* (p. 6), the
     rank lower bound
       R_min = (1 - eps^2) * r * (Q - log2(1 + eps / sqrt(1 - eps^2))) / (Q + B)
     holds STRICTLY when the target tensor Y is a product of shared indices
     (Y = ⊗ D_{I_v}(d_v)) whose flattening has cut rank r, with Z in 2^-B Z
     entrywise, G in 2^Q Z entrywise, and ||E||_F <= eps * ||Y||_F. Because this
     bound does NOT hold for arbitrary matrices (e.g. Y = diag(1, 2) =
     diag(1, 0) + 2 * diag(0, 1) has r=2, B=0, Q=1, eps=0 yet rank(Z)=1), the
     caller must explicitly attest `shared_index=true` for a hard compile error.
   - For general/arbitrary matrices, use `@rank_budget(source_rank=r, eps=e)`,
     which evaluates the same formula purely as an advisory heuristic warning
     without rejecting compilation.
3. Compile-Time `@verify(crt, probes=K)` and `@verify(rademacher, probes=K)` contract
   validation on matrix-contraction kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from torus.ast_nodes import (
    ATG_TYPES,
    NUMERIC_TYPES,
    SCALAR_TYPES,
    AssignStmt,
    BinaryExpr,
    BoolLit,
    BreakStmt,
    CallExpr,
    CastExpr,
    ContinueStmt,
    Decorator,
    Expr,
    ExprStmt,
    FieldExpr,
    FloatLit,
    FnDecl,
    ForStmt,
    IfStmt,
    IndexExpr,
    IntLit,
    LetStmt,
    Program,
    ReturnStmt,
    Span,
    Stmt,
    StringLit,
    StructDecl,
    StructLitExpr,
    TorusError,
    TypeSpec,
    UnaryExpr,
    VarExpr,
    WhileStmt,
)


def theorem_2_1_min_rank(source_rank: float, q: int, b: int, eps: float) -> float:
    """Theorem 2.1 single-cut rank lower bound (*Arithmetic Tensor Geometry*, p. 6).

    Applies strictly when Y is a *product of shared indices* (Y = ⊗ D_{I_v}(d_v))
    with flattening cut rank ``source_rank = r``, decomposed as Y = Z + G + E with
    Z in 2^-b Z entrywise, G in 2^q Z entrywise, and ||E||_F <= eps ||Y||_F
    (integers b >= 0, q >= 1, and 0 <= eps < 1).

    Does NOT apply to arbitrary matrices. Counterexample:
        Y = diag(1, 2) = diag(1, 0) + 2 * diag(0, 1)
    satisfies r = 2, b = 0, q = 1, eps = 0, yet rank(Z) = 1 < 2.
    """
    if not (0.0 <= eps < 1.0) or q < 1 or b < 0:
        return 0.0
    num = float(q) - math.log2(1.0 + eps / math.sqrt(1.0 - eps * eps))
    return max(0.0, (1.0 - eps * eps) * float(source_rank) * (num / float(q + b)))


# Return types for built-in math, memory, and ATG runtime intrinsics
BUILTIN_RET_TYPES: dict[str, TypeSpec] = {
    # Math intrinsics
    "sqrt": TypeSpec("f64"),
    "fabs": TypeSpec("f64"),
    "abs": TypeSpec("f64"),
    "iabs": TypeSpec("i64"),
    "log": TypeSpec("f64"),
    "log2": TypeSpec("f64"),
    "exp": TypeSpec("f64"),
    "sin": TypeSpec("f64"),
    "cos": TypeSpec("f64"),
    "atan2": TypeSpec("f64"),
    "floor": TypeSpec("f64"),
    "ceil": TypeSpec("f64"),
    "rint": TypeSpec("f64"),
    "ldexp": TypeSpec("f64"),
    "min_f64": TypeSpec("f64"),
    "max_f64": TypeSpec("f64"),
    "clamp_f64": TypeSpec("f64"),
    "min_i64": TypeSpec("i64"),
    "max_i64": TypeSpec("i64"),
    "print_f64": TypeSpec("void"),
    "print_i64": TypeSpec("void"),
    # Heap/arena typed buffer helpers
    "alloc_f32": TypeSpec("f32", is_slice=True),
    "alloc_f64": TypeSpec("f64", is_slice=True),
    "alloc_i64": TypeSpec("i64", is_slice=True),
    "alloc_i32": TypeSpec("i32", is_slice=True),
    "free_buf": TypeSpec("void"),
    # Dyadic scalar ops
    "dyadic_snap": TypeSpec("f64"),
    "dyadic_wrap": TypeSpec("f64"),
    "dyadic_wrap_int": TypeSpec("i64"),
    # Track 1 / HDR Two-Error tensor intrinsics
    "new_two_error": TypeSpec("two_error"),
    "delete_two_error": TypeSpec("void"),
    "two_error_bind_views": TypeSpec("void"),
    "two_error_k_nnz": TypeSpec("i64"),
    "two_error_modulus": TypeSpec("f64"),
    "two_error_fit": TypeSpec("i32"),
    "two_error_matvec": TypeSpec("void"),
    "two_error_matmul": TypeSpec("void"),
    "two_error_reconstruct": TypeSpec("void"),
    "two_error_reconstruct_z": TypeSpec("void"),
    "two_error_hdr_relight": TypeSpec("void"),
    "signed_perm_apply_2d": TypeSpec("void"),
    "aces_tonemap_rgb": TypeSpec("void"),
    # Track 2 / Latency-Geometry flat & Appendix A intrinsics
    "delta_2d": TypeSpec("f64"),
    "gaussian_cut_2d_exact": TypeSpec("f64"),
    "thm83_gamma_max": TypeSpec("f64"),
    "thm83_req_wire": TypeSpec("f64"),
    "relay_optimize_2d": TypeSpec("f64"),
    # HFT Paradigm 1: Page 3 + Appendix A O(1) rolling flow_tensor
    "new_flow_tensor": TypeSpec("flow_tensor"),
    "flow_init": TypeSpec("void"),
    "flow_step": TypeSpec("i32"),
    "flow_exact_h_atg": TypeSpec("f64"),
    "flow_exact_coinfo": TypeSpec("f64"),
    # Section 17 Chord-and-Detour phase_circuit
    "new_phase_circuit": TypeSpec("phase_circuit"),
    "free_phase_circuit": TypeSpec("void"),
    "circuit_propagate": TypeSpec("void"),
    # Appendix B Scored Exterior-Power Matroid (VPL & HFT Hedging!)
    "sample_logistic_vec": TypeSpec("void"),
    "exterior_greedy_select": TypeSpec("i64"),
    "vpl_matroid_select": TypeSpec("f64"),
    "hedge_matroid_select": TypeSpec("f64"),
    "solve_nnls_gram": TypeSpec("void"),
    "solve_spd_system": TypeSpec("void"),
    # Dual Odd-Prime CRT & Section 8.2 Signed-Probe Shadow Verifier
    "crt_verify_matmul": TypeSpec("i32"),
    "rademacher_verify_matmul": TypeSpec("i32"),
    # Fast vector/matrix BLAS helpers
    "vec_dot": TypeSpec("f64"),
    "vec_norm": TypeSpec("f64"),
    "matvec_f64": TypeSpec("void"),
    "matmul_f64": TypeSpec("void"),
    "matmul_i64": TypeSpec("void"),
    # Section 9: Phase Unwrapping & Modulo-ADC Sensing (Thm 2.1, 8.1)
    "itoh_unwrap_2d": TypeSpec("void"),
    "poisson_unwrap_2d": TypeSpec("void"),
    "unwrap_modulo_2d": TypeSpec("f64"),
    "modulo_adc_recover": TypeSpec("f64"),
    # Section 10: Quantized LLM Inference, QuaRot FWHT & Lemma 16.2 Laurent Truncation
    "fwht_2d": TypeSpec("void"),
    "fwht_both_2d": TypeSpec("void"),
    "quant_rtn_2d": TypeSpec("void"),
    "quant_quarot_int_2d": TypeSpec("void"),
    "llm_split_lattice_encode": TypeSpec("i64"),
    "llm_split_lattice_reconstruct": TypeSpec("void"),
    "llm_split_lattice_matmul": TypeSpec("void"),
    "laurent_radix_truncate": TypeSpec("f64"),
    # Section 11: Geo-Distributed Erasure Coding & LEO Satellite Mesh Storage (Appendix A)
    "abelian_cut_entropies_fp": TypeSpec("void"),
    "gaussian_cut_3d_qmc": TypeSpec("f64"),
    "encode_fp": TypeSpec("void"),
    "successive_digit_repair_fp": TypeSpec("i32"),
    # Section 12: Fast Geometric Basis Selection (Appendix B Thm B.1 + Native MMR)
    "basis_logdet": TypeSpec("f64"),
    "logistic_basis_select": TypeSpec("f64"),
    "mmr_select": TypeSpec("f64"),
    # Section 13: Verifiable Quantized Compute / Silent Data Corruption (SDC)
    "quantize_int_gemm": TypeSpec("void"),
    "inject_sdc_fault_i64": TypeSpec("i64"),
    "inject_sdc_fault_f64": TypeSpec("i64"),
    # Section 14: TORUS v3 AI-Native FP32 CPU Transformer & Optimizer Kernels
    "gemm_f32": TypeSpec("void"),
    "rmsnorm_fwd_f32": TypeSpec("void"),
    "rmsnorm_bwd_f32": TypeSpec("void"),
    "rope_apply_f32": TypeSpec("void"),
    "swiglu_fwd_f32": TypeSpec("void"),
    "swiglu_bwd_f32": TypeSpec("void"),
    "causal_attn_fwd_f32": TypeSpec("void"),
    "causal_attn_bwd_f32": TypeSpec("void"),
    "transpose_bthd_to_bhtd_f32": TypeSpec("void"),
    "embedding_fwd_f32": TypeSpec("void"),
    "embedding_bwd_f32": TypeSpec("void"),
    "cross_entropy_fwd_bwd_f32": TypeSpec("f32"),
    "adamw_step_f32": TypeSpec("void"),
    "split_lattice_ste_quant_f32": TypeSpec("i32"),
    "sparse_coo_linear_add_f32": TypeSpec("void"),
}


@dataclass
class CheckReport:
    """Summary emitted by the TORUS type & ATG theorem checker."""

    theorem21_checks: list[str] = field(default_factory=list)
    verified_functions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class TypeChecker:
    def __init__(self, program: Program) -> None:
        self.program = program
        self.structs: dict[str, StructDecl] = {}
        self.consts: dict[str, TypeSpec] = {}
        self.functions: dict[str, FnDecl] = {}
        self.report = CheckReport()

    def check(self) -> CheckReport:
        # 1. Register structs, consts, and function signatures
        for st in self.program.structs:
            if st.name in self.structs:
                raise TorusError(f"Duplicate struct '{st.name}'", st.span)
            self.structs[st.name] = st
            for fld in st.fields:
                self._validate_type(fld.type_spec, fld.span)

        for cd in self.program.consts:
            if cd.name in self.consts:
                raise TorusError(f"Duplicate const '{cd.name}'", cd.span)
            self._validate_type(cd.type_spec, cd.span)
            val_t = self._check_expr(cd.value, {})
            if not self._type_compatible(cd.type_spec, val_t):
                raise TorusError(f"Const '{cd.name}' declared {cd.type_spec}, got {val_t}", cd.span)
            self.consts[cd.name] = cd.type_spec

        for fn in self.program.functions:
            if fn.name in self.functions:
                raise TorusError(f"Duplicate function '{fn.name}'", fn.span)
            for p in fn.params:
                self._validate_type(p.type_spec, p.span)
            self._validate_type(fn.return_type, fn.span)
            self.functions[fn.name] = fn

        # 2. Check function decorators (Theorem 2.1 static checks & @verify contracts!) and bodies
        for fn in self.program.functions:
            self._check_fn_decorators(fn)
            env: dict[str, TypeSpec] = dict(self.consts)
            mut_vars: set[str] = set()
            for p in fn.params:
                env[p.name] = p.type_spec
                mut_vars.add(p.name)
            # Inject compiler-synthesized verification variable if @verify is attached
            for dec in fn.decorators:
                if dec.name == "verify":
                    env["crt_check_status"] = TypeSpec("i32")
                    env["shadow_check_status"] = TypeSpec("i32")
            self._check_block(fn.body, env, fn.return_type, in_loop=False, mut_vars=mut_vars)

        return self.report

    def _validate_type(self, ts: TypeSpec, span: Span) -> None:
        base = ts.name
        if base in SCALAR_TYPES or base in self.structs:
            if ts.params:
                raise TorusError(f"Type '{base}' does not accept type parameters", span)
            return

        if base == "dyadic":
            if len(ts.params) != 2:
                raise TorusError("dyadic<B, Q> requires exactly 2 integer parameters (B, Q)", span)
            b, q = ts.params
            if b < 0 or q < 1 or (b + q) > 52:
                raise TorusError(
                    f"Invalid dyadic<{b}, {q}>: require B >= 0, Q >= 1, B + Q <= 52 (IEEE/int64 exactness)",
                    span,
                )
            return

        if base == "two_error":
            if len(ts.params) != 3:
                raise TorusError("two_error<R, B, Q> requires 3 integer parameters (R, B, Q)", span)
            r, b, q = ts.params
            if r < 1 or b < 0 or q < 1 or (b + q) > 52:
                raise TorusError(
                    f"Invalid two_error<{r}, {b}, {q}>: require R >= 1, B >= 0, Q >= 1, B + Q <= 52",
                    span,
                )
            return

        if base == "flat":
            if len(ts.params) not in (1, 2):
                raise TorusError("flat<D> or flat<D>[M] requires dimension D (and optional count M)", span)
            dim = ts.params[0]
            if dim < 1 or dim > 3:
                raise TorusError(f"flat<{dim}> dimension must be in 1..3", span)
            return

        if base == "flow_tensor":
            if len(ts.params) != 2:
                raise TorusError("flow_tensor<B, W> requires 2 parameters (odd bins B >= 3, window W >= 8)", span)
            bins, win = ts.params
            if bins < 3 or bins % 2 == 0 or bins > 11 or win < 8:
                raise TorusError(f"Invalid flow_tensor<{bins}, {win}>: require odd 3<=B<=11, W>=8", span)
            return

        if base == "phase_circuit":
            if len(ts.params) != 5:
                raise TorusError("phase_circuit<C, D, E, F, Aux> requires 5 positive integer dimensions", span)
            if any(x < 1 for x in ts.params):
                raise TorusError(f"All dimensions of phase_circuit{ts.params} must be >= 1", span)
            return

        if base == "exterior_basis":
            if len(ts.params) != 1 or ts.params[0] < 1:
                raise TorusError("exterior_basis<R> requires 1 positive integer rank R >= 1", span)
            return

        raise TorusError(f"Unknown type '{ts}'", span)

    def _check_fn_decorators(self, fn: FnDecl) -> None:
        for dec in fn.decorators:
            if dec.name == "theorem21":
                shared_raw = dec.kwargs.get("shared_index", "false")
                is_shared = str(shared_raw).strip().strip('"').strip("'").lower() in ("true", "1")
                if not is_shared:
                    raise TorusError(
                        "@theorem21 applies strictly to products of shared indices "
                        "(Y = ⊗ D_I(d), ATG p. 6), not arbitrary matrices "
                        "(e.g. diag(1,2) = diag(1,0) + 2*diag(0,1) has r=2, b=0, q=1, eps=0 yet rank(Z)=1). "
                        "Pass shared_index=true to explicitly assert that precondition, "
                        "or use advisory @rank_budget(source_rank=..., eps=...) for arbitrary matrices.",
                        dec.span,
                    )
                src_r = float(dec.kwargs.get("source_rank", dec.kwargs.get("r", 0)))
                eps = float(dec.kwargs.get("eps", 0.05))
                if src_r <= 0.0 or not (0.0 <= eps < 1.0):
                    raise TorusError(
                        "@theorem21 requires source_rank > 0 and 0 <= eps < 1",
                        dec.span,
                    )
                found_te = False
                checks: list[tuple[str, TypeSpec]] = [(p.name, p.type_spec) for p in fn.params]
                if fn.return_type.name == "two_error":
                    checks.append(("return", fn.return_type))
                for label, ts in checks:
                    if ts.name == "two_error":
                        found_te = True
                        r_target, b, q = ts.params
                        r_min = theorem_2_1_min_rank(src_r, q=q, b=b, eps=eps)
                        if float(r_target) + 1e-9 < r_min:
                            raise TorusError(
                                f"Theorem 2.1 Rank-Conservation Violation on '{label}: {ts}' "
                                f"in '{fn.name}' (assuming shared_index=true): declared rank R={r_target} "
                                f"< lower bound {r_min:.2f} "
                                f"(for source_rank={src_r:g}, b={b}, q={q}, eps={eps})!",
                                dec.span,
                            )
                        self.report.theorem21_checks.append(
                            f"{fn.name}.{label}: R={r_target} >= Thm2.1 floor {r_min:.2f} "
                            f"(OK, assuming shared_index=true)"
                        )
                if not found_te:
                    raise TorusError(
                        f"@theorem21 on '{fn.name}' requires at least one two_error<R,B,Q> parameter or return type",
                        dec.span,
                    )

            elif dec.name == "rank_budget":
                src_r = float(dec.kwargs.get("source_rank", dec.kwargs.get("r", 0)))
                eps = float(dec.kwargs.get("eps", 0.05))
                if src_r <= 0.0 or not (0.0 <= eps < 1.0):
                    raise TorusError(
                        "@rank_budget requires source_rank > 0 and 0 <= eps < 1",
                        dec.span,
                    )
                found_te = False
                checks = [(p.name, p.type_spec) for p in fn.params]
                if fn.return_type.name == "two_error":
                    checks.append(("return", fn.return_type))
                for label, ts in checks:
                    if ts.name == "two_error":
                        found_te = True
                        r_target, b, q = ts.params
                        r_ref = theorem_2_1_min_rank(src_r, q=q, b=b, eps=eps)
                        if float(r_target) + 1e-9 < r_ref:
                            self.report.warnings.append(
                                f"{fn.name}.{label}: advisory @rank_budget note — R={r_target} is below "
                                f"the shared-index reference {r_ref:.2f} (source_rank={src_r:g}, b={b}, q={q}, eps={eps}); "
                                f"allowed because Theorem 2.1 does not bound arbitrary matrices."
                            )
                        else:
                            self.report.theorem21_checks.append(
                                f"{fn.name}.{label}: R={r_target} >= advisory ref {r_ref:.2f} (OK, heuristic)"
                            )
                if not found_te:
                    raise TorusError(
                        f"@rank_budget on '{fn.name}' requires at least one two_error<R,B,Q> parameter or return type",
                        dec.span,
                    )

            elif dec.name == "verify":
                if len(fn.params) < 6:
                    raise TorusError(
                        f"@verify on '{fn.name}' requires >= 6 contraction params (a, b, c, m, d, n, ...), got {len(fn.params)}",
                        dec.span,
                    )
                mode = str(dec.args[0]) if dec.args else str(dec.kwargs.get("mode", "crt"))
                if mode not in ("crt", "rademacher"):
                    raise TorusError(
                        f"@verify mode must be 'crt' or 'rademacher', got '{mode}'",
                        dec.span,
                    )
                probes = int(dec.kwargs.get("probes", 6))
                if probes < 1 or probes > 64:
                    raise TorusError(f"@verify probes must be in 1..64, got {probes}", dec.span)
                self.report.verified_functions.append(f"{fn.name} (@verify({mode}, probes={probes}))")

            elif dec.name in ("simd", "signed_perm"):
                pass
            else:
                raise TorusError(f"Unknown decorator '@{dec.name}'", dec.span)

    def _type_compatible(self, expected: TypeSpec, actual: TypeSpec) -> bool:
        if expected == actual:
            return True
        if expected.is_slice and actual.is_slice and expected.name == actual.name:
            return True
        # Allow polymorphic ATG constructors (e.g. new_two_error() -> two_error<R, B, Q>)
        if expected.name == actual.name and expected.name in ATG_TYPES and not actual.params:
            return True
        # Allow flat<D>[M] to be passed where f64[] is expected and vice versa
        if (expected.name == "flat" and actual.name == "f64" and actual.is_slice) or (
            actual.name == "flat" and expected.name == "f64" and expected.is_slice
        ):
            return True
        # Implicit numeric promotions: i32 <-> i64, dyadic<B,Q> <-> f64
        if not expected.is_slice and not actual.is_slice:
            if expected.name in ("i32", "i64") and actual.name in ("i32", "i64"):
                return True
            if expected.name == "dyadic" and actual.name in ("f64", "dyadic"):
                return True
            if expected.name == "f64" and actual.name == "dyadic":
                return True
        return False

    def _check_block(
        self,
        stmts: list[Stmt],
        env: dict[str, TypeSpec],
        ret_type: TypeSpec,
        in_loop: bool,
        mut_vars: set[str] | None = None,
    ) -> None:
        local = dict(env)
        local_mut = set(mut_vars) if mut_vars is not None else set()
        for st in stmts:
            if isinstance(st, LetStmt):
                init_t = self._check_expr(st.init, local)
                if st.type_spec is not None:
                    self._validate_type(st.type_spec, st.span)
                    if not self._type_compatible(st.type_spec, init_t):
                        raise TorusError(
                            f"Cannot initialize '{st.name}: {st.type_spec}' with {init_t}",
                            st.span,
                        )
                    local[st.name] = st.type_spec
                else:
                    local[st.name] = init_t
                if st.is_mut:
                    local_mut.add(st.name)
                else:
                    local_mut.discard(st.name)
            elif isinstance(st, AssignStmt):
                if not isinstance(st.target, (VarExpr, IndexExpr, FieldExpr)):
                    raise TorusError("Assignment target must be a variable, index, or field", st.span)
                if isinstance(st.target, VarExpr) and st.target.name in local and st.target.name not in local_mut:
                    raise TorusError(f"Cannot assign to immutable variable '{st.target.name}' (declare with 'let mut')", st.span)
                lhs_t = self._check_expr(st.target, local)
                rhs_t = self._check_expr(st.value, local)
                if not self._type_compatible(lhs_t, rhs_t):
                    raise TorusError(f"Cannot assign {rhs_t} to {lhs_t}", st.span)
            elif isinstance(st, ExprStmt):
                self._check_expr(st.expr, local)
            elif isinstance(st, ReturnStmt):
                if st.value is None:
                    if ret_type.name != "void":
                        raise TorusError(f"Missing return value for function returning {ret_type}", st.span)
                else:
                    vt = self._check_expr(st.value, local)
                    if not self._type_compatible(ret_type, vt):
                        raise TorusError(f"Return type mismatch: expected {ret_type}, got {vt}", st.span)
            elif isinstance(st, IfStmt):
                ct = self._check_expr(st.cond, local)
                if ct.name not in ("bool", "i32", "i64"):
                    raise TorusError(f"If condition must be bool/int, got {ct}", st.span)
                self._check_block(st.then_body, local, ret_type, in_loop, local_mut)
                if st.else_body:
                    self._check_block(st.else_body, local, ret_type, in_loop, local_mut)
            elif isinstance(st, ForStmt):
                s_t = self._check_expr(st.start, local)
                e_t = self._check_expr(st.end, local)
                if s_t.name not in ("i32", "i64") or e_t.name not in ("i32", "i64"):
                    raise TorusError(f"For loop bounds must be integer, got {s_t}..{e_t}", st.span)
                loop_env = dict(local)
                loop_env[st.var_name] = TypeSpec("i64")
                loop_mut = set(local_mut)
                loop_mut.discard(st.var_name)
                self._check_block(st.body, loop_env, ret_type, in_loop=True, mut_vars=loop_mut)
            elif isinstance(st, WhileStmt):
                ct = self._check_expr(st.cond, local)
                if ct.name not in ("bool", "i32", "i64"):
                    raise TorusError(f"While condition must be bool/int, got {ct}", st.span)
                self._check_block(st.body, local, ret_type, in_loop=True, mut_vars=local_mut)
            elif isinstance(st, (BreakStmt, ContinueStmt)):
                if not in_loop:
                    raise TorusError("break/continue used outside of loop", st.span)

    def _check_expr(self, expr: Expr, env: dict[str, TypeSpec]) -> TypeSpec:
        if isinstance(expr, IntLit):
            t = TypeSpec("i64")
        elif isinstance(expr, FloatLit):
            t = TypeSpec("f64")
        elif isinstance(expr, BoolLit):
            t = TypeSpec("bool")
        elif isinstance(expr, StringLit):
            t = TypeSpec("str")
        elif isinstance(expr, VarExpr):
            if expr.name not in env:
                raise TorusError(f"Undefined variable '{expr.name}'", expr.span)
            t = env[expr.name]
        elif isinstance(expr, UnaryExpr):
            ot = self._check_expr(expr.operand, env)
            if expr.op == "!":
                t = TypeSpec("bool")
            else:
                t = ot
        elif isinstance(expr, BinaryExpr):
            lt = self._check_expr(expr.left, env)
            rt = self._check_expr(expr.right, env)
            if expr.op in ("==", "!=", "<", ">", "<=", ">=", "&&", "||"):
                t = TypeSpec("bool")
            elif lt.name == "f64" or rt.name == "f64" or lt.name == "dyadic" or rt.name == "dyadic":
                t = TypeSpec("f64")
            elif lt.name == "f32" or rt.name == "f32":
                t = TypeSpec("f32")
            elif lt.name == "i64" or rt.name == "i64":
                t = TypeSpec("i64")
            else:
                t = TypeSpec("i32")
        elif isinstance(expr, CastExpr):
            self._check_expr(expr.expr, env)
            self._validate_type(expr.target_type, expr.span)
            t = expr.target_type
        elif isinstance(expr, IndexExpr):
            tt = self._check_expr(expr.target, env)
            it = self._check_expr(expr.index, env)
            if it.name not in ("i32", "i64"):
                raise TorusError(f"Array index must be integer, got {it}", expr.span)
            if tt.is_slice:
                t = TypeSpec(tt.name, tt.params, is_slice=False)
            elif tt.name == "flat":
                t = TypeSpec("f64")
            else:
                raise TorusError(f"Cannot index non-slice type {tt}", expr.span)
        elif isinstance(expr, FieldExpr):
            tt = self._check_expr(expr.target, env)
            if tt.name in self.structs:
                st = self.structs[tt.name]
                matches = [f.type_spec for f in st.fields if f.name == expr.field_name]
                if not matches:
                    raise TorusError(f"Struct '{tt.name}' has no field '{expr.field_name}'", expr.span)
                t = matches[0]
            else:
                # Built-in ATG handle field access (e.g. te.rank, te.q_exp, flow.delta_s)
                t = TypeSpec("f64") if expr.field_name in ("delta_s", "modulus", "scale") else TypeSpec("i64")
        elif isinstance(expr, StructLitExpr):
            if expr.struct_name not in self.structs:
                raise TorusError(f"Unknown struct '{expr.struct_name}'", expr.span)
            for _, fv in expr.fields:
                self._check_expr(fv, env)
            t = TypeSpec(expr.struct_name)
        elif isinstance(expr, CallExpr):
            arg_types = [self._check_expr(a, env) for a in expr.args]
            if expr.callee in self.functions:
                fn = self.functions[expr.callee]
                if len(arg_types) != len(fn.params):
                    raise TorusError(
                        f"Function '{expr.callee}' expects {len(fn.params)} args, got {len(arg_types)}",
                        expr.span,
                    )
                for p, at in zip(fn.params, arg_types):
                    if not self._type_compatible(p.type_spec, at):
                        raise TorusError(
                            f"Arg '{p.name}' of '{expr.callee}' expects {p.type_spec}, got {at}",
                            expr.span,
                        )
                t = fn.return_type
            elif expr.callee in BUILTIN_RET_TYPES:
                if expr.callee in ("alloc_f32", "alloc_f64", "alloc_i64", "alloc_i32", "free_buf", "print_f64", "print_i64") and len(arg_types) != 1:
                    raise TorusError(f"Builtin '{expr.callee}' expects 1 arg, got {len(arg_types)}", expr.span)
                if expr.callee in ("dyadic_snap", "dyadic_wrap") and expr.type_args and len(arg_types) != 1:
                    raise TorusError(f"Builtin '{expr.callee}<...>' expects 1 arg, got {len(arg_types)}", expr.span)
                t = BUILTIN_RET_TYPES[expr.callee]
            else:
                raise TorusError(f"Unknown function or intrinsic '{expr.callee}'", expr.span)
        else:
            raise TorusError(f"Unsupported expression node {type(expr).__name__}", expr.span)

        expr.inferred_type = t
        return t


def check_program(program: Program) -> CheckReport:
    return TypeChecker(program).check()
