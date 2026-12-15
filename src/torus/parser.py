"""Recursive-descent + precedence-climbing parser for TORUS (.tor)."""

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
    Param,
    Program,
    ReturnStmt,
    Span,
    Stmt,
    StringLit,
    StructDecl,
    StructField,
    StructLitExpr,
    TorusError,
    TypeSpec,
    UnaryExpr,
    VarExpr,
    WhileStmt,
)
from torus.lexer import Token, tokenize


TYPE_KEYWORDS = frozenset({
    "KW_I32", "KW_I64", "KW_F32", "KW_F64", "KW_BOOL", "KW_VOID",
    "KW_DYADIC", "KW_TWO_ERROR", "KW_FLAT", "KW_FLOW_TENSOR",
    "KW_PHASE_CIRCUIT", "KW_EXTERIOR_BASIS",
})

ASSIGN_OPS = {
    "EQ": "=",
    "PLUSEQ": "+=",
    "MINUSEQ": "-=",
    "STAREQ": "*=",
    "SLASHEQ": "/=",
}


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def cur(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def eat(self, kind: str) -> Token:
        tok = self.cur()
        if tok.kind != kind:
            raise TorusError(f"Expected {kind}, got {tok.kind} ('{tok.text}')", tok.span)
        self.pos += 1
        return tok

    def match(self, kind: str) -> Token | None:
        if self.cur().kind == kind:
            tok = self.cur()
            self.pos += 1
            return tok
        return None

    def parse_program(self) -> Program:
        consts: list[ConstDecl] = []
        structs: list[StructDecl] = []
        functions: list[FnDecl] = []

        while self.cur().kind != "EOF":
            decorators: list[Decorator] = []
            while self.cur().kind == "AT":
                decorators.append(self.parse_decorator())

            tok = self.cur()
            if tok.kind == "KW_CONST":
                if decorators:
                    raise TorusError("Decorators are not allowed on const declarations", tok.span)
                consts.append(self.parse_const())
            elif tok.kind == "KW_STRUCT":
                if decorators:
                    raise TorusError("Decorators are not allowed on struct declarations", tok.span)
                structs.append(self.parse_struct())
            elif tok.kind in ("KW_FN", "KW_EXPORT"):
                functions.append(self.parse_fn(decorators))
            else:
                raise TorusError(f"Unexpected top-level token '{tok.text}'", tok.span)

        return Program(consts=consts, structs=structs, functions=functions)

    def parse_decorator(self) -> Decorator:
        at = self.eat("AT")
        name_tok = self.cur()
        if name_tok.kind != "IDENT" and not name_tok.kind.startswith("KW_"):
            raise TorusError("Expected decorator name after '@'", name_tok.span)
        self.pos += 1
        args: list[str | int | float] = []
        kwargs: dict[str, str | int | float] = {}
        if self.match("LPAREN"):
            while self.cur().kind != "RPAREN":
                if self.peek().kind == "EQ":
                    k_tok = self.cur()
                    self.pos += 1
                    self.eat("EQ")
                    kwargs[k_tok.text] = self._parse_dec_atom()
                else:
                    args.append(self._parse_dec_atom())
                if not self.match("COMMA"):
                    break
            self.eat("RPAREN")
        return Decorator(name=name_tok.text, args=args, kwargs=kwargs, span=at.span)

    def _parse_dec_atom(self) -> str | int | float:
        tok = self.cur()
        if tok.kind == "MINUS":
            self.pos += 1
            nxt = self.cur()
            self.pos += 1
            if nxt.kind == "INT":
                return -int(nxt.text, 0)
            if nxt.kind == "FLOAT":
                return -float(nxt.text)
            raise TorusError("Expected numeric literal after '-'", nxt.span)
        self.pos += 1
        if tok.kind == "INT":
            return int(tok.text, 0)
        if tok.kind == "FLOAT":
            return float(tok.text)
        if tok.kind in ("IDENT", "STRING") or tok.kind.startswith("KW_"):
            return tok.text
        raise TorusError(f"Invalid decorator argument '{tok.text}'", tok.span)

    def parse_type(self) -> TypeSpec:
        tok = self.cur()
        if tok.kind in TYPE_KEYWORDS or tok.kind == "IDENT":
            self.pos += 1
            name = tok.text
        else:
            raise TorusError(f"Expected type name, got '{tok.text}'", tok.span)

        params: list[int] = []
        if self.match("LT"):
            while self.cur().kind != "GT":
                num_tok = self.eat("INT")
                params.append(int(num_tok.text, 0))
                if not self.match("COMMA"):
                    break
            self.eat("GT")

        is_slice = False
        if self.match("LBRACKET"):
            if self.cur().kind == "INT":
                # Fixed size syntax e.g. flat<2>[3]
                sz_tok = self.eat("INT")
                params.append(int(sz_tok.text, 0))
                self.eat("RBRACKET")
            else:
                self.eat("RBRACKET")
                is_slice = True

        return TypeSpec(name=name, params=tuple(params), is_slice=is_slice)

    def parse_const(self) -> ConstDecl:
        kw = self.eat("KW_CONST")
        name = self.eat("IDENT").text
        self.eat("COLON")
        ts = self.parse_type()
        self.eat("EQ")
        val = self.parse_expr()
        self.eat("SEMI")
        return ConstDecl(name=name, type_spec=ts, value=val, span=kw.span)

    def parse_struct(self) -> StructDecl:
        kw = self.eat("KW_STRUCT")
        name = self.eat("IDENT").text
        self.eat("LBRACE")
        fields: list[StructField] = []
        while self.cur().kind != "RBRACE":
            f_tok = self.eat("IDENT")
            self.eat("COLON")
            ts = self.parse_type()
            fields.append(StructField(name=f_tok.text, type_spec=ts, span=f_tok.span))
            if not self.match("COMMA") and not self.match("SEMI"):
                break
        self.eat("RBRACE")
        return StructDecl(name=name, fields=fields, span=kw.span)

    def parse_fn(self, decorators: list[Decorator]) -> FnDecl:
        span = self.cur().span
        is_export = bool(self.match("KW_EXPORT"))
        self.eat("KW_FN")
        name = self.eat("IDENT").text
        self.eat("LPAREN")
        params: list[Param] = []
        while self.cur().kind != "RPAREN":
            is_mut = bool(self.match("KW_MUT"))
            p_tok = self.eat("IDENT")
            self.eat("COLON")
            ts = self.parse_type()
            if is_mut:
                ts = TypeSpec(ts.name, ts.params, ts.is_slice, is_mut=True)
            params.append(Param(name=p_tok.text, type_spec=ts, span=p_tok.span))
            if not self.match("COMMA"):
                break
        self.eat("RPAREN")
        if self.match("ARROW"):
            ret_type = self.parse_type()
        else:
            ret_type = TypeSpec("void")
        body = self.parse_block()
        return FnDecl(
            name=name,
            params=params,
            return_type=ret_type,
            body=body,
            is_export=is_export,
            decorators=decorators,
            span=span,
        )

    def parse_block(self) -> list[Stmt]:
        self.eat("LBRACE")
        stmts: list[Stmt] = []
        while self.cur().kind != "RBRACE":
            stmts.append(self.parse_stmt())
        self.eat("RBRACE")
        return stmts

    def parse_stmt(self) -> Stmt:
        # Optional @simd and/or @parallel decorators before a for loop
        is_simd = False
        is_parallel = False
        while self.cur().kind == "AT":
            dec = self.parse_decorator()
            if dec.name == "simd":
                is_simd = True
            elif dec.name == "parallel":
                is_parallel = True
                if "simd" in dec.args:
                    is_simd = True
            else:
                raise TorusError(f"Unsupported statement decorator '@{dec.name}'", dec.span)

        tok = self.cur()
        if (is_simd or is_parallel) and tok.kind != "KW_FOR":
            raise TorusError("@simd/@parallel decorator may only precede a 'for' loop", tok.span)
        if tok.kind == "KW_LET":
            return self.parse_let()
        if tok.kind == "KW_RETURN":
            self.pos += 1
            if self.cur().kind == "SEMI":
                self.eat("SEMI")
                return ReturnStmt(span=tok.span, value=None)
            val = self.parse_expr()
            self.eat("SEMI")
            return ReturnStmt(span=tok.span, value=val)
        if tok.kind == "KW_IF":
            return self.parse_if()
        if tok.kind == "KW_FOR":
            return self.parse_for(is_simd=is_simd, is_parallel=is_parallel)
        if tok.kind == "KW_WHILE":
            return self.parse_while()
        if tok.kind == "KW_BREAK":
            self.pos += 1
            self.eat("SEMI")
            return BreakStmt(span=tok.span)
        if tok.kind == "KW_CONTINUE":
            self.pos += 1
            self.eat("SEMI")
            return ContinueStmt(span=tok.span)

        # Expression or assignment statement
        lhs = self.parse_expr()
        if self.cur().kind in ASSIGN_OPS:
            op_tok = self.cur()
            self.pos += 1
            rhs = self.parse_expr()
            self.eat("SEMI")
            return AssignStmt(span=op_tok.span, target=lhs, op=ASSIGN_OPS[op_tok.kind], value=rhs)
        self.eat("SEMI")
        return ExprStmt(span=lhs.span, expr=lhs)

    def parse_let(self) -> LetStmt:
        kw = self.eat("KW_LET")
        is_mut = bool(self.match("KW_MUT"))
        name = self.eat("IDENT").text
        ts: TypeSpec | None = None
        if self.match("COLON"):
            ts = self.parse_type()
        self.eat("EQ")
        init = self.parse_expr()
        self.eat("SEMI")
        return LetStmt(span=kw.span, name=name, is_mut=is_mut, type_spec=ts, init=init)

    def parse_if(self) -> IfStmt:
        kw = self.eat("KW_IF")
        cond = self.parse_expr()
        then_body = self.parse_block()
        else_body: list[Stmt] = []
        if self.match("KW_ELSE"):
            if self.cur().kind == "KW_IF":
                else_body = [self.parse_if()]
            else:
                else_body = self.parse_block()
        return IfStmt(span=kw.span, cond=cond, then_body=then_body, else_body=else_body)

    def parse_for(self, is_simd: bool = False, is_parallel: bool = False) -> ForStmt:
        kw = self.eat("KW_FOR")
        var = self.eat("IDENT").text
        self.eat("KW_IN")
        start = self.parse_expr()
        self.eat("DOTDOT")
        end = self.parse_expr()
        body = self.parse_block()
        return ForStmt(
            span=kw.span,
            var_name=var,
            start=start,
            end=end,
            body=body,
            is_simd=is_simd,
            is_parallel=is_parallel,
        )

    def parse_while(self) -> WhileStmt:
        kw = self.eat("KW_WHILE")
        cond = self.parse_expr()
        body = self.parse_block()
        return WhileStmt(span=kw.span, cond=cond, body=body)

    # ------------------------------------------------------------------
    # Precedence-Climbing Expression Parser
    # ------------------------------------------------------------------

    def parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self.match("OR"):
            op_span = self.tokens[self.pos - 1].span
            left = BinaryExpr(span=op_span, op="||", left=left, right=self._parse_and())
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_bitor()
        while self.match("AND"):
            op_span = self.tokens[self.pos - 1].span
            left = BinaryExpr(span=op_span, op="&&", left=left, right=self._parse_bitor())
        return left

    def _parse_bitor(self) -> Expr:
        left = self._parse_bitxor()
        while self.match("PIPE"):
            op_span = self.tokens[self.pos - 1].span
            left = BinaryExpr(span=op_span, op="|", left=left, right=self._parse_bitxor())
        return left

    def _parse_bitxor(self) -> Expr:
        left = self._parse_bitand()
        while self.match("CARET"):
            op_span = self.tokens[self.pos - 1].span
            left = BinaryExpr(span=op_span, op="^", left=left, right=self._parse_bitand())
        return left

    def _parse_bitand(self) -> Expr:
        left = self._parse_eq()
        while self.match("AMP"):
            op_span = self.tokens[self.pos - 1].span
            left = BinaryExpr(span=op_span, op="&", left=left, right=self._parse_eq())
        return left

    def _parse_eq(self) -> Expr:
        left = self._parse_rel()
        while self.cur().kind in ("EQEQ", "NEQ"):
            tok = self.cur()
            self.pos += 1
            left = BinaryExpr(span=tok.span, op=tok.text, left=left, right=self._parse_rel())
        return left

    def _parse_rel(self) -> Expr:
        left = self._parse_shift()
        while self.cur().kind in ("LT", "GT", "LE", "GE"):
            tok = self.cur()
            self.pos += 1
            left = BinaryExpr(span=tok.span, op=tok.text, left=left, right=self._parse_shift())
        return left

    def _parse_shift(self) -> Expr:
        left = self._parse_add()
        while self.cur().kind in ("SHL", "SHR"):
            tok = self.cur()
            self.pos += 1
            left = BinaryExpr(span=tok.span, op=tok.text, left=left, right=self._parse_add())
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self.cur().kind in ("PLUS", "MINUS"):
            tok = self.cur()
            self.pos += 1
            left = BinaryExpr(span=tok.span, op=tok.text, left=left, right=self._parse_mul())
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_cast()
        while self.cur().kind in ("STAR", "SLASH", "PERCENT"):
            tok = self.cur()
            self.pos += 1
            left = BinaryExpr(span=tok.span, op=tok.text, left=left, right=self._parse_cast())
        return left

    def _parse_cast(self) -> Expr:
        expr = self._parse_unary()
        while self.match("KW_AS"):
            span = self.tokens[self.pos - 1].span
            ts = self.parse_type()
            expr = CastExpr(span=span, expr=expr, target_type=ts)
        return expr

    def _parse_unary(self) -> Expr:
        tok = self.cur()
        if tok.kind in ("MINUS", "BANG"):
            self.pos += 1
            return UnaryExpr(span=tok.span, op=tok.text, operand=self._parse_unary())
        return self._parse_postfix()

    def _parse_postfix(self) -> Expr:
        expr = self._parse_primary()
        while True:
            if self.match("LBRACKET"):
                span = self.tokens[self.pos - 1].span
                idx = self.parse_expr()
                self.eat("RBRACKET")
                expr = IndexExpr(span=span, target=expr, index=idx)
            elif self.match("DOT"):
                span = self.tokens[self.pos - 1].span
                f_tok = self.eat("IDENT")
                expr = FieldExpr(span=span, target=expr, field_name=f_tok.text)
            else:
                break
        return expr

    def _try_parse_call_type_args(self) -> tuple[int, ...] | None:
        """Lookahead for generic integer type args in calls like `dyadic_wrap<2, 4>(x)`."""
        if self.cur().kind != "LT":
            return None
        save = self.pos
        self.pos += 1
        vals: list[int] = []
        while self.cur().kind == "INT":
            vals.append(int(self.cur().text, 0))
            self.pos += 1
            if self.cur().kind == "COMMA":
                self.pos += 1
            else:
                break
        if vals and self.cur().kind == "GT" and self.peek().kind == "LPAREN":
            self.pos += 1
            return tuple(vals)
        self.pos = save
        return None

    def _parse_primary(self) -> Expr:
        tok = self.cur()
        if tok.kind == "INT":
            self.pos += 1
            base = 16 if tok.text.startswith(("0x", "0X")) else 10
            try:
                return IntLit(span=tok.span, value=int(tok.text, base))
            except ValueError as exc:
                raise TorusError(f"Invalid integer literal '{tok.text}'", tok.span) from exc
        if tok.kind == "FLOAT":
            self.pos += 1
            return FloatLit(span=tok.span, value=float(tok.text))
        if tok.kind == "KW_TRUE":
            self.pos += 1
            return BoolLit(span=tok.span, value=True)
        if tok.kind == "KW_FALSE":
            self.pos += 1
            return BoolLit(span=tok.span, value=False)
        if tok.kind == "STRING":
            self.pos += 1
            return StringLit(span=tok.span, value=tok.text)
        if tok.kind == "LPAREN":
            self.pos += 1
            inner = self.parse_expr()
            self.eat("RPAREN")
            return inner
        if tok.kind == "IDENT":
            self.pos += 1
            type_args = self._try_parse_call_type_args() or ()
            if self.match("LPAREN"):
                args: list[Expr] = []
                while self.cur().kind != "RPAREN":
                    args.append(self.parse_expr())
                    if not self.match("COMMA"):
                        break
                self.eat("RPAREN")
                return CallExpr(span=tok.span, callee=tok.text, args=args, type_args=type_args)
            if not type_args and self.cur().kind == "LBRACE" and tok.text[0].isupper():
                # Struct literal: Point { x: 1.0, y: 2.0 }
                self.eat("LBRACE")
                fields: list[tuple[str, Expr]] = []
                while self.cur().kind != "RBRACE":
                    f_name = self.eat("IDENT").text
                    self.eat("COLON")
                    f_val = self.parse_expr()
                    fields.append((f_name, f_val))
                    if not self.match("COMMA"):
                        break
                self.eat("RBRACE")
                return StructLitExpr(span=tok.span, struct_name=tok.text, fields=fields)
            return VarExpr(span=tok.span, name=tok.text)
        raise TorusError(f"Unexpected token '{tok.text}' in expression", tok.span)


def parse_source(source: str) -> Program:
    """Lex and parse TORUS source text into an AST Program."""
    return Parser(tokenize(source)).parse_program()
