"""Native C11/AVX-512 Code Generator for TORUS (.tor)."""

from __future__ import annotations

from torus.ast_nodes import (
    AssignStmt,
    BinaryExpr,
    BoolLit,
    BreakStmt,
    CallExpr,
    CastExpr,
    ConstDecl,
    ContinueStmt,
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
    Stmt,
    StringLit,
    StructDecl,
    StructLitExpr,
    TypeSpec,
    UnaryExpr,
    VarExpr,
    WhileStmt,
)


# Map TORUS intrinsic names to native C/torus_rt.h calls
INTRINSIC_MAP: dict[str, str] = {
    "sqrt": "sqrt",
    "fabs": "fabs",
    "abs": "fabs",
    "iabs": "torus_iabs",
    "log": "log",
    "log2": "log2",
    "exp": "exp",
    "sin": "sin",
    "cos": "cos",
    "atan2": "atan2",
    "floor": "floor",
    "ceil": "ceil",
    "rint": "rint",
    "ldexp": "ldexp",
    "min_f64": "torus_min_f64",
    "max_f64": "torus_max_f64",
    "clamp_f64": "torus_clamp_f64",
    "min_i64": "torus_min_i64",
    "max_i64": "torus_max_i64",
    "dyadic_snap": "torus_dyadic_snap",
    "dyadic_wrap": "torus_dyadic_wrap",
    "dyadic_wrap_int": "torus_dyadic_wrap_int",
    "new_two_error": "torus_new_two_error",
    "delete_two_error": "torus_delete_two_error",
    "two_error_bind_views": "torus_two_error_bind_views",
    "two_error_k_nnz": "torus_two_error_k_nnz",
    "two_error_modulus": "torus_two_error_modulus",
    "two_error_fit": "torus_two_error_fit",
    "two_error_matvec": "torus_two_error_matvec",
    "two_error_matmul": "torus_two_error_matmul",
    "two_error_reconstruct": "torus_two_error_reconstruct",
    "two_error_reconstruct_z": "torus_two_error_reconstruct_z",
    "two_error_hdr_relight": "torus_hdr_relight_rgb_fused",
    "signed_perm_apply_2d": "torus_signed_perm_apply_2d",
    "aces_tonemap_rgb": "torus_aces_tonemap_rgb",
    "delta_2d": "torus_delta_2d",
    "gaussian_cut_2d_exact": "torus_gaussian_cut_2d_exact",
    "thm83_gamma_max": "torus_thm83_gamma_max",
    "thm83_req_wire": "torus_thm83_req_wire",
    "relay_optimize_2d": "torus_relay_optimize_2d",
    "new_flow_tensor": "torus_new_flow_tensor",
    "flow_init": "torus_flow_init",
    "flow_step": "torus_flow_step",
    "flow_exact_h_atg": "torus_flow_exact_h_atg_only",
    "flow_exact_coinfo": "torus_flow_exact_coinfo",
    "new_phase_circuit": "torus_new_phase_circuit",
    "free_phase_circuit": "torus_free_phase_circuit",
    "circuit_propagate": "torus_circuit_propagate",
    "exterior_greedy_select": "torus_exterior_greedy_select",
    "sample_logistic_vec": "torus_sample_logistic_vec",
    "vpl_matroid_select": "torus_vpl_matroid_select",
    "hedge_matroid_select": "torus_hedge_matroid_select",
    "solve_nnls_gram": "torus_solve_nnls_gram",
    "solve_spd_system": "torus_solve_spd_system",
    "crt_verify_matmul": "torus_crt_verify_matmul",
    "rademacher_verify_matmul": "torus_rademacher_verify_matmul",
    "vec_dot": "torus_vec_dot",
    "vec_norm": "torus_vec_norm",
    "matvec_f64": "torus_matvec_f64",
    "matmul_f64": "torus_matmul_f64",
    "matmul_i64": "torus_matmul_i64",
    "itoh_unwrap_2d": "torus_itoh_unwrap_2d",
    "poisson_unwrap_2d": "torus_poisson_unwrap_2d",
    "unwrap_modulo_2d": "torus_unwrap_modulo_2d",
    "modulo_adc_recover": "torus_modulo_adc_recover",
    "fwht_2d": "torus_fwht_2d",
    "fwht_both_2d": "torus_fwht_both_2d",
    "quant_rtn_2d": "torus_quant_rtn_2d",
    "quant_quarot_int_2d": "torus_quant_quarot_int_2d",
    "llm_split_lattice_encode": "torus_llm_split_lattice_encode",
    "llm_split_lattice_reconstruct": "torus_llm_split_lattice_reconstruct",
    "llm_split_lattice_matmul": "torus_llm_split_lattice_matmul",
    "laurent_radix_truncate": "torus_laurent_radix_truncate",
    "abelian_cut_entropies_fp": "torus_abelian_cut_entropies_fp",
    "gaussian_cut_3d_qmc": "torus_gaussian_cut_3d_qmc",
    "encode_fp": "torus_encode_fp",
    "successive_digit_repair_fp": "torus_successive_digit_repair_fp",
    "basis_logdet": "torus_basis_logdet",
    "logistic_basis_select": "torus_logistic_basis_select",
    "mmr_select": "torus_mmr_select",
    "quantize_int_gemm": "torus_quantize_int_gemm",
    "inject_sdc_fault_i64": "torus_inject_sdc_fault_i64",
    "inject_sdc_fault_f64": "torus_inject_sdc_fault_f64",
    "gemm_f32": "torus_gemm_f32",
    "rmsnorm_fwd_f32": "torus_rmsnorm_fwd_f32",
    "rmsnorm_bwd_f32": "torus_rmsnorm_bwd_f32",
    "rope_apply_f32": "torus_rope_apply_f32",
    "swiglu_fwd_f32": "torus_swiglu_fwd_f32",
    "swiglu_bwd_f32": "torus_swiglu_bwd_f32",
    "causal_attn_fwd_f32": "torus_causal_attn_fwd_f32",
    "causal_attn_bwd_f32": "torus_causal_attn_bwd_f32",
    "transpose_bthd_to_bhtd_f32": "torus_transpose_bthd_to_bhtd_f32",
    "embedding_fwd_f32": "torus_embedding_fwd_f32",
    "embedding_bwd_f32": "torus_embedding_bwd_f32",
    "cross_entropy_fwd_bwd_f32": "torus_cross_entropy_fwd_bwd_f32",
    "adamw_step_f32": "torus_adamw_step_f32",
    "split_lattice_ste_quant_f32": "torus_split_lattice_ste_quant_f32",
    "sparse_coo_linear_add_f32": "torus_sparse_coo_linear_add_f32",
}

HANDLE_TYPES = frozenset({"two_error", "flow_tensor", "phase_circuit"})


def c_type(ts: TypeSpec, for_param: bool = False) -> str:
    """Lower a TORUS TypeSpec to its native C11 representation."""
    base = ts.name
    if base == "i32":
        raw = "int32_t"
    elif base == "i64":
        raw = "int64_t"
    elif base == "f32":
        raw = "float"
    elif base == "f64" or base == "dyadic":
        raw = "double"
    elif base == "bool":
        raw = "int32_t"
    elif base == "void":
        return "void"
    elif base == "flat":
        return "double *"
    elif base == "two_error":
        return "TorusTwoError *"
    elif base == "flow_tensor":
        return "TorusFlowTensor *"
    elif base == "phase_circuit":
        return "TorusPhaseCircuit *"
    elif base == "exterior_basis":
        return "int64_t *"
    else:
        raw = base

    if ts.is_slice:
        return f"{raw} *"
    return raw


class CCodeGenerator:
    def __init__(self, program: Program, include_header: str = "torus_rt.h") -> None:
        self.program = program
        self.include_header = include_header
        self.lines: list[str] = []
        self._indent = 0
        self._var_types: dict[str, TypeSpec] = {}

    def _emit(self, line: str = "") -> None:
        if line:
            self.lines.append("    " * self._indent + line)
        else:
            self.lines.append("")

    def generate(self) -> str:
        self._emit("/* Generated by TORUS Compiler (torusc) — Arithmetic Tensor Geometry Native C11/AVX-512 */")
        self._emit(f'#include "{self.include_header}"')
        self._emit("")

        # 1. Constants
        for cd in self.program.consts:
            ct = c_type(cd.type_spec)
            self._emit(f"static const {ct} {cd.name} = {self._emit_expr(cd.value)};")
        if self.program.consts:
            self._emit("")

        # 2. Structs
        for st in self.program.structs:
            self._emit(f"typedef struct {{")
            self._indent += 1
            for fld in st.fields:
                self._emit(f"{c_type(fld.type_spec)} {fld.name};")
            self._indent -= 1
            self._emit(f"}} {st.name};")
            self._emit("")

        # 3. Forward declarations
        for fn in self.program.functions:
            self._emit(f"{self._fn_signature(fn)};")
        self._emit("")

        # 4. Function definitions
        for fn in self.program.functions:
            self._emit_fn(fn)
            self._emit("")

        return "\n".join(self.lines) + "\n"

    def _fn_signature(self, fn: FnDecl) -> str:
        vis = "" if fn.is_export or fn.name == "main" else "static "
        ret = "int" if fn.name == "main" else c_type(fn.return_type)
        params_str = ", ".join(f"{c_type(p.type_spec, for_param=True)} {p.name}" for p in fn.params)
        if not params_str:
            params_str = "void"
        return f"{vis}{ret} {fn.name}({params_str})"

    def _emit_fn(self, fn: FnDecl) -> None:
        self._var_types = {p.name: p.type_spec for p in fn.params}
        self._emit(f"{self._fn_signature(fn)} {{")
        self._indent += 1
        for st in fn.body:
            self._emit_stmt(st)
        self._indent -= 1
        self._emit("}")

    def _emit_stmt(self, st: Stmt) -> None:
        if isinstance(st, LetStmt):
            ts = st.type_spec if st.type_spec is not None else (st.init.inferred_type or TypeSpec("f64"))
            self._var_types[st.name] = ts
            # Special ergonomic stack-allocation for local ATG handles if initialized by literal/zero
            ct = c_type(ts)
            init_code = self._emit_expr(st.init)
            # If declared as dyadic<B, Q>, automatically snap initialization onto 2^-B grid!
            if ts.name == "dyadic" and len(ts.params) == 2 and not ts.is_slice:
                b, _ = ts.params
                self._emit(f"{ct} {st.name} = torus_dyadic_snap({init_code}, {b});")
            else:
                self._emit(f"{ct} {st.name} = {init_code};")
        elif isinstance(st, AssignStmt):
            lhs = self._emit_expr(st.target)
            rhs = self._emit_expr(st.value)
            # If assigning to a dyadic<B, Q> variable, snap back to exact 2^-B lattice!
            if isinstance(st.target, VarExpr):
                vt = self._var_types.get(st.target.name)
                if vt is not None and vt.name == "dyadic" and len(vt.params) == 2 and not vt.is_slice:
                    b, _ = vt.params
                    if st.op == "=":
                        self._emit(f"{lhs} = torus_dyadic_snap({rhs}, {b});")
                        return
                    op_bin = st.op[0]
                    self._emit(f"{lhs} = torus_dyadic_snap(({lhs}) {op_bin} ({rhs}), {b});")
                    return
            self._emit(f"{lhs} {st.op} {rhs};")
        elif isinstance(st, ExprStmt):
            self._emit(f"{self._emit_expr(st.expr)};")
        elif isinstance(st, ReturnStmt):
            if st.value is None:
                self._emit("return;")
            else:
                self._emit(f"return {self._emit_expr(st.value)};")
        elif isinstance(st, IfStmt):
            self._emit(f"if ({self._emit_expr(st.cond)}) {{")
            self._indent += 1
            saved_then = dict(self._var_types)
            for s in st.then_body:
                self._emit_stmt(s)
            self._var_types = saved_then
            self._indent -= 1
            if st.else_body:
                self._emit("} else {")
                self._indent += 1
                saved_else = dict(self._var_types)
                for s in st.else_body:
                    self._emit_stmt(s)
                self._var_types = saved_else
                self._indent -= 1
            self._emit("}")
        elif isinstance(st, ForStmt):
            if st.is_parallel:
                red_clause = (
                    f" reduction(+:{', '.join(st.parallel_reductions)})"
                    if st.parallel_reductions
                    else ""
                )
                simd_kw = " simd" if st.is_simd else ""
                self._emit("#ifdef _OPENMP")
                self._emit(f"#pragma omp parallel for{simd_kw} schedule(static){red_clause}")
                self._emit("#endif")
            elif st.is_simd:
                self._emit("#if defined(__clang__)")
                self._emit("#pragma clang loop vectorize(enable) interleave(enable)")
                self._emit("#elif defined(__GNUC__)")
                self._emit("#pragma GCC ivdep")
                self._emit("#endif")
            v = st.var_name
            saved_for = dict(self._var_types)
            self._var_types[v] = TypeSpec("i64")
            s_code = self._emit_expr(st.start)
            e_code = self._emit_expr(st.end)
            self._emit(f"for (int64_t {v} = {s_code}; {v} < {e_code}; {v}++) {{")
            self._indent += 1
            for s in st.body:
                self._emit_stmt(s)
            self._indent -= 1
            self._emit("}")
            self._var_types = saved_for
        elif isinstance(st, WhileStmt):
            self._emit(f"while ({self._emit_expr(st.cond)}) {{")
            self._indent += 1
            saved_while = dict(self._var_types)
            for s in st.body:
                self._emit_stmt(s)
            self._var_types = saved_while
            self._indent -= 1
            self._emit("}")
        elif isinstance(st, BreakStmt):
            self._emit("break;")
        elif isinstance(st, ContinueStmt):
            self._emit("continue;")

    def _emit_expr(self, expr: Expr) -> str:
        if isinstance(expr, IntLit):
            return f"((int64_t){expr.value}LL)"
        if isinstance(expr, FloatLit):
            return repr(float(expr.value))
        if isinstance(expr, BoolLit):
            return "1" if expr.value else "0"
        if isinstance(expr, StringLit):
            esc = (
                expr.value.replace("\\", "\\\\")
                .replace('"', '\\"')
                .replace("\n", "\\n")
                .replace("\t", "\\t")
                .replace("\r", "\\r")
                .replace("\0", "\\0")
            )
            return f'"{esc}"'
        if isinstance(expr, VarExpr):
            return expr.name
        if isinstance(expr, UnaryExpr):
            return f"({expr.op}({self._emit_expr(expr.operand)}))"
        if isinstance(expr, BinaryExpr):
            return f"(({self._emit_expr(expr.left)}) {expr.op} ({self._emit_expr(expr.right)}))"
        if isinstance(expr, CastExpr):
            return f"(({c_type(expr.target_type)})({self._emit_expr(expr.expr)}))"
        if isinstance(expr, IndexExpr):
            return f"({self._emit_expr(expr.target)}[{self._emit_expr(expr.index)}])"
        if isinstance(expr, FieldExpr):
            # Pointer handle vs value struct access
            t_code = self._emit_expr(expr.target)
            tt = expr.target.inferred_type
            op = "->" if (tt is not None and (tt.name in HANDLE_TYPES or tt.is_slice)) else "."
            return f"({t_code}{op}{expr.field_name})"
        if isinstance(expr, StructLitExpr):
            inits = ", ".join(f".{k} = {self._emit_expr(v)}" for k, v in expr.fields)
            return f"(({expr.struct_name}){{ {inits} }})"
        if isinstance(expr, CallExpr):
            return self._emit_call(expr)
        raise ValueError(f"Unhandled expr node {type(expr).__name__}")

    def _emit_call(self, call: CallExpr) -> str:
        name = call.callee
        args = [self._emit_expr(a) for a in call.args]

        # Built-in allocation & print helpers
        if name == "alloc_f32":
            return f"((float *)calloc((size_t)({args[0]}), sizeof(float)))"
        if name == "alloc_f64":
            return f"((double *)calloc((size_t)({args[0]}), sizeof(double)))"
        if name == "alloc_i64":
            return f"((int64_t *)calloc((size_t)({args[0]}), sizeof(int64_t)))"
        if name == "alloc_i32":
            return f"((int32_t *)calloc((size_t)({args[0]}), sizeof(int32_t)))"
        if name == "free_buf":
            return f"free({args[0]})"
        if name == "print_f64":
            return f'printf("%.6f\\n", (double)({args[0]}))'
        if name == "print_i64":
            return f'printf("%lld\\n", (long long)({args[0]}))'

        # Generic dyadic intrinsics: dyadic_snap<B>(x), dyadic_wrap<Q>(x)
        if name == "dyadic_snap" and call.type_args:
            return f"torus_dyadic_snap({args[0]}, {call.type_args[0]})"
        if name == "dyadic_wrap" and call.type_args:
            return f"torus_dyadic_wrap({args[0]}, {call.type_args[0]})"

        c_fn = INTRINSIC_MAP.get(name, name)
        return f"{c_fn}({', '.join(args)})"


def emit_c_source(program: Program, include_header: str = "torus_rt.h") -> str:
    return CCodeGenerator(program, include_header=include_header).generate()
