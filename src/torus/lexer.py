"""Lexer for the TORUS (.tor) ATG programming language."""

from __future__ import annotations

from dataclasses import dataclass

from torus.ast_nodes import Span, TorusError


KEYWORDS = frozenset({
    "fn", "export", "struct", "const", "let", "mut",
    "if", "else", "for", "in", "while", "break", "continue", "return",
    "true", "false", "as",
    "i32", "i64", "f32", "f64", "bool", "void",
    "dyadic", "two_error", "flat", "flow_tensor", "phase_circuit", "exterior_basis",
})

TWO_CHAR_OPS = {
    "->": "ARROW",
    "..": "DOTDOT",
    "==": "EQEQ",
    "!=": "NEQ",
    "<=": "LE",
    ">=": "GE",
    "&&": "AND",
    "||": "OR",
    "<<": "SHL",
    ">>": "SHR",
    "+=": "PLUSEQ",
    "-=": "MINUSEQ",
    "*=": "STAREQ",
    "/=": "SLASHEQ",
}

ONE_CHAR_TOKENS = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACKET",
    "]": "RBRACKET",
    "<": "LT",
    ">": "GT",
    ",": "COMMA",
    ":": "COLON",
    ";": "SEMI",
    ".": "DOT",
    "@": "AT",
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "=": "EQ",
    "!": "BANG",
    "&": "AMP",
    "|": "PIPE",
    "^": "CARET",
}


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    span: Span


def tokenize(source: str) -> list[Token]:
    """Tokenize TORUS source code into a flat token stream ending with EOF."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in " \t\r":
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_span = Span(line, col)
            i += 2
            col += 2
            closed = False
            while i + 1 < n:
                if source[i] == "*" and source[i + 1] == "/":
                    i += 2
                    col += 2
                    closed = True
                    break
                if source[i] == "\n":
                    line += 1
                    col = 1
                else:
                    col += 1
                i += 1
            if not closed:
                raise TorusError("Unterminated block comment", start_span)
            continue

        span = Span(line, col)

        # String literal
        if ch == '"':
            i += 1
            col += 1
            chars: list[str] = []
            while i < n and source[i] != '"':
                if source[i] == "\\" and i + 1 < n:
                    nxt = source[i + 1]
                    if nxt == "\n":
                        raise TorusError("Unterminated string literal", span)
                    esc = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt)
                    chars.append(esc)
                    i += 2
                    col += 2
                else:
                    if source[i] == "\n":
                        raise TorusError("Unterminated string literal", span)
                    chars.append(source[i])
                    i += 1
                    col += 1
            if i >= n:
                raise TorusError("Unterminated string literal", span)
            i += 1
            col += 1
            tokens.append(Token("STRING", "".join(chars), span))
            continue

        # Number literal (int or float, including scientific notation 1e-6 and hex 0xff)
        if ch.isdigit():
            start = i
            is_float = False
            if ch == "0" and i + 1 < n and source[i + 1] in "xX":
                i += 2
                col += 2
                hex_start = i
                while i < n and (source[i].isdigit() or source[i] in "abcdefABCDEF_"):
                    i += 1
                    col += 1
                digits = source[hex_start:i].replace("_", "")
                if not digits:
                    raise TorusError("Malformed hexadecimal literal (missing hex digits)", span)
                tokens.append(Token("INT", source[start:i].replace("_", ""), span))
                continue
            while i < n and (source[i].isdigit() or source[i] == "_"):
                i += 1
                col += 1
            if i < n and source[i] == "." and (i + 1 >= n or source[i + 1] != "."):
                is_float = True
                i += 1
                col += 1
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    i += 1
                    col += 1
            if i < n and source[i] in "eE":
                is_float = True
                i += 1
                col += 1
                if i < n and source[i] in "+-":
                    i += 1
                    col += 1
                if i >= n or not source[i].isdigit():
                    raise TorusError("Malformed exponent in float literal", span)
                while i < n and (source[i].isdigit() or source[i] == "_"):
                    i += 1
                    col += 1
            raw = source[start:i].replace("_", "")
            tokens.append(Token("FLOAT" if is_float else "INT", raw, span))
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            word = source[start:i]
            kind = f"KW_{word.upper()}" if word in KEYWORDS else "IDENT"
            tokens.append(Token(kind, word, span))
            continue

        # Two-character operators
        if i + 1 < n:
            pair = source[i : i + 2]
            if pair in TWO_CHAR_OPS:
                tokens.append(Token(TWO_CHAR_OPS[pair], pair, span))
                i += 2
                col += 2
                continue

        # Single-character tokens
        if ch in ONE_CHAR_TOKENS:
            tokens.append(Token(ONE_CHAR_TOKENS[ch], ch, span))
            i += 1
            col += 1
            continue

        raise TorusError(f"Unexpected character '{ch}'", span)

    tokens.append(Token("EOF", "", Span(line, col)))
    return tokens
