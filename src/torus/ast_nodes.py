"""AST node definitions and first-class ATG type system for TORUS (.tor)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Span:
    line: int
    col: int


class TorusError(Exception):
    """Compiler error with source line/column span."""

    def __init__(self, message: str, span: Span | None = None) -> None:
        self.span = span
        loc = f"[line {span.line}, col {span.col}] " if span is not None else ""
        super().__init__(f"{loc}{message}")


# ==============================================================================
# Type Representations (Scalars, Slices, Structs, and 6 First-Class ATG Types!)
# ==============================================================================

@dataclass(frozen=True)
class TypeSpec:
    """Strongly-typed TORUS type descriptor.

    Primitive scalars: 'i32', 'i64', 'f64', 'bool', 'void'
    Slices (typed buffers): base='slice', elem=TypeSpec(...)
    First-class ATG types:
      - dyadic<B, Q>                     params=(B, Q)
      - two_error<R, B, Q>               params=(R, B, Q)
      - flat<D>[M]                       params=(D, M)   (M=0 means dynamic count)
      - flow_tensor<B, W>                params=(B, W)
      - phase_circuit<C, D, E, F, Aux>   params=(C, D, E, F, Aux)
      - exterior_basis<R>                params=(R,)
    User structs: name=<StructName>
    """

    name: str
    params: tuple[int, ...] = ()
    is_slice: bool = False
    is_mut: bool = False

    def base_name(self) -> str:
        return self.name

    def __str__(self) -> str:
        p = f"<{', '.join(str(x) for x in self.params)}>" if self.params else ""
        sl = "[]" if self.is_slice else ""
        return f"{self.name}{p}{sl}"


SCALAR_TYPES = frozenset({"i32", "i64", "f32", "f64", "bool", "void"})
NUMERIC_TYPES = frozenset({"i32", "i64", "f32", "f64"})
ATG_TYPES = frozenset({
    "dyadic",
    "two_error",
    "flat",
    "flow_tensor",
    "phase_circuit",
    "exterior_basis",
})


# ==============================================================================
# Decorators (Compiler-Injected ATG Verification & SIMD Contracts)
# ==============================================================================

@dataclass
class Decorator:
    """Function decorator such as @verify(crt, probes=6), @theorem21(r=12, eps=0.05), @simd."""

    name: str
    args: list[str | int | float] = field(default_factory=list)
    kwargs: dict[str, str | int | float] = field(default_factory=dict)
    span: Span = field(default_factory=lambda: Span(0, 0))


# ==============================================================================
# Expressions
# ==============================================================================

@dataclass
class Expr:
    span: Span
    inferred_type: TypeSpec | None = field(default=None, init=False, repr=False)


@dataclass
class IntLit(Expr):
    value: int


@dataclass
class FloatLit(Expr):
    value: float


@dataclass
class BoolLit(Expr):
    value: bool


@dataclass
class StringLit(Expr):
    value: str


@dataclass
class VarExpr(Expr):
    name: str


@dataclass
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class CastExpr(Expr):
    expr: Expr
    target_type: TypeSpec


@dataclass
class CallExpr(Expr):
    callee: str
    args: list[Expr]
    type_args: tuple[int, ...] = ()


@dataclass
class IndexExpr(Expr):
    target: Expr
    index: Expr


@dataclass
class FieldExpr(Expr):
    target: Expr
    field_name: str


@dataclass
class StructLitExpr(Expr):
    struct_name: str
    fields: list[tuple[str, Expr]]


# ==============================================================================
# Statements
# ==============================================================================

@dataclass
class Stmt:
    span: Span


@dataclass
class LetStmt(Stmt):
    name: str
    is_mut: bool
    type_spec: TypeSpec | None
    init: Expr


@dataclass
class AssignStmt(Stmt):
    target: Expr          # VarExpr, IndexExpr, or FieldExpr
    op: str               # "=", "+=", "-=", "*=", "/="
    value: Expr


@dataclass
class ExprStmt(Stmt):
    expr: Expr


@dataclass
class ReturnStmt(Stmt):
    value: Expr | None


@dataclass
class IfStmt(Stmt):
    cond: Expr
    then_body: list[Stmt]
    else_body: list[Stmt]


@dataclass
class ForStmt(Stmt):
    var_name: str
    start: Expr
    end: Expr
    body: list[Stmt]
    is_simd: bool = False
    is_parallel: bool = False
    parallel_reductions: tuple[str, ...] = ()


@dataclass
class WhileStmt(Stmt):
    cond: Expr
    body: list[Stmt]


@dataclass
class BreakStmt(Stmt):
    pass


@dataclass
class ContinueStmt(Stmt):
    pass


# ==============================================================================
# Top-Level Declarations
# ==============================================================================

@dataclass
class ConstDecl:
    name: str
    type_spec: TypeSpec
    value: Expr
    span: Span


@dataclass
class StructField:
    name: str
    type_spec: TypeSpec
    span: Span


@dataclass
class StructDecl:
    name: str
    fields: list[StructField]
    span: Span


@dataclass
class Param:
    name: str
    type_spec: TypeSpec
    span: Span


@dataclass
class FnDecl:
    name: str
    params: list[Param]
    return_type: TypeSpec
    body: list[Stmt]
    is_export: bool = False
    decorators: list[Decorator] = field(default_factory=list)
    span: Span = field(default_factory=lambda: Span(0, 0))


@dataclass
class Program:
    consts: list[ConstDecl]
    structs: list[StructDecl]
    functions: list[FnDecl]
