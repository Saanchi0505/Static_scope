"""
StaticScope – Python Source Code Metric Extractor
===================================================
Paste your Python code when prompted.
Output: only the 21-value feature vector for the JM1 dataset.
"""

import ast
import math
import re
import tokenize
import io
from typing import Dict, Any, List


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenize_code(source: str):
    tokens = []
    try:
        gen = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in gen:
            if tok.type not in (tokenize.ENCODING, tokenize.ENDMARKER):
                tokens.append(tok)
    except tokenize.TokenError:
        pass
    return tokens


def _classify_lines(source: str):
    code_lines = 0
    comment_lines = 0
    blank_lines = 0
    code_and_comment = 0

    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            blank_lines += 1
        elif line.startswith('#'):
            comment_lines += 1
        elif '#' in line:
            try:
                toks = list(tokenize.generate_tokens(io.StringIO(raw).readline))
                has_comment = any(t.type == tokenize.COMMENT for t in toks)
                has_code = any(
                    t.type not in (tokenize.COMMENT, tokenize.NL,
                                   tokenize.NEWLINE, tokenize.ENCODING,
                                   tokenize.ENDMARKER, tokenize.INDENT,
                                   tokenize.DEDENT)
                    for t in toks
                )
            except tokenize.TokenError:
                has_comment = True
                has_code = True

            if has_comment and has_code:
                code_and_comment += 1
                code_lines += 1
            elif has_code:
                code_lines += 1
            else:
                comment_lines += 1
        else:
            code_lines += 1

    return {
        'code_lines': code_lines,
        'comment_lines': comment_lines,
        'blank_lines': blank_lines,
        'code_and_comment': code_and_comment,
    }


# ---------------------------------------------------------------------------
# Cyclomatic Complexity
# ---------------------------------------------------------------------------

class _CyclomaticVisitor(ast.NodeVisitor):
    def __init__(self):
        self.complexity = 1

    def visit_If(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_For(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_While(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_With(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_Assert(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_comprehension(self, node):
        self.complexity += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        self.complexity += len(node.values) - 1
        self.generic_visit(node)

    def visit_IfExp(self, node):
        self.complexity += 1
        self.generic_visit(node)


def _cyclomatic_complexity(tree):
    v = _CyclomaticVisitor()
    v.visit(tree)
    return v.complexity


# ---------------------------------------------------------------------------
# Essential & Design Complexity
# ---------------------------------------------------------------------------

class _EssentialComplexityVisitor(ast.NodeVisitor):
    def __init__(self):
        self._in_loop = 0
        self.unstructured = 0

    def visit_For(self, node):
        self._in_loop += 1
        self.generic_visit(node)
        self._in_loop -= 1

    def visit_While(self, node):
        self._in_loop += 1
        self.generic_visit(node)
        self._in_loop -= 1

    def visit_Break(self, node):
        self.unstructured += 1

    def visit_Continue(self, node):
        self.unstructured += 1

    def visit_Raise(self, node):
        self.unstructured += 1

    def visit_Return(self, node):
        if self._in_loop > 0:
            self.unstructured += 1


def _essential_complexity(tree):
    v = _EssentialComplexityVisitor()
    v.visit(tree)
    return max(1, 1 + v.unstructured)


def _design_complexity(vg, evg):
    return max(1, vg - evg + 1)


# ---------------------------------------------------------------------------
# Halstead Metrics
# ---------------------------------------------------------------------------

_KEYWORD_OPERATORS = {
    'and', 'or', 'not', 'in', 'is', 'not in', 'is not',
    'lambda', 'if', 'else', 'for', 'while', 'return',
    'yield', 'del', 'pass', 'break', 'continue', 'raise',
    'import', 'from', 'as', 'with', 'assert', 'global', 'nonlocal',
    'def', 'class', 'try', 'except', 'finally', 'elif',
}

_PURE_OPS = {
    '+', '-', '*', '/', '//', '%', '**', '@',
    '=', '+=', '-=', '*=', '/=', '//=', '%=', '**=', '@=',
    '&=', '|=', '^=', '>>=', '<<=',
    '==', '!=', '<', '>', '<=', '>=',
    '&', '|', '^', '~', '<<', '>>',
    '(', ')', '[', ']', '{', '}',
    ',', '.', ':', ';', '->', '...',
    ':=',
}


def _halstead_metrics(tokens):
    operators = []
    operands = []

    for tok in tokens:
        toktype, tokstr = tok.type, tok.string
        if toktype == tokenize.OP and tokstr in _PURE_OPS:
            operators.append(tokstr)
        elif toktype == tokenize.NAME and tokstr in _KEYWORD_OPERATORS:
            operators.append(tokstr)
        elif toktype in (tokenize.NUMBER, tokenize.STRING):
            operands.append(tokstr)
        elif toktype == tokenize.NAME and tokstr not in _KEYWORD_OPERATORS:
            operands.append(tokstr)

    n1 = len(set(operators))
    n2 = len(set(operands))
    N1 = len(operators)
    N2 = len(operands)

    n = n1 + n2
    N = N1 + N2

    V = N * math.log2(n) if n > 1 else 0.0
    D = (n1 / 2) * (N2 / n2) if n2 > 0 else 0.0
    I = V / D if D > 0 else 0.0
    E = D * V
    B = round(V / 3000, 4)
    T = round(E / 18, 4)

    return {
        'uniq_Op': n1,
        'uniq_Opnd': n2,
        'total_Op': N1,
        'total_Opnd': N2,
        'n': n,
        'v': round(V, 2),
        'l': round(1 / D, 4) if D > 0 else 0.0,
        'd': round(D, 2),
        'i': round(I, 2),
        'e': round(E, 2),
        'b': B,
        't': T,
    }


# ---------------------------------------------------------------------------
# Branch Count
# ---------------------------------------------------------------------------

class _BranchVisitor(ast.NodeVisitor):
    def __init__(self):
        self.branches = 0

    def visit_If(self, node):
        self.branches += 2
        self.generic_visit(node)

    def visit_For(self, node):
        self.branches += 2
        self.generic_visit(node)

    def visit_While(self, node):
        self.branches += 2
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        self.branches += 2
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        self.branches += len(node.values)
        self.generic_visit(node)

    def visit_IfExp(self, node):
        self.branches += 2
        self.generic_visit(node)

    def visit_comprehension(self, node):
        self.branches += 2 * (1 + len(node.ifs))
        self.generic_visit(node)


def _branch_count(tree):
    v = _BranchVisitor()
    v.visit(tree)
    return v.branches


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------

COLUMN_ORDER = [
    'loc', 'v(g)', 'ev(g)', 'iv(g)',
    'n', 'v', 'l', 'd', 'i', 'e', 'b', 't',
    'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment',
    'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd',
    'branchCount',
]


def extract_metrics(source: str) -> Dict[str, Any]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in provided code: {exc}") from exc

    tokens = _tokenize_code(source)
    non_ws_tokens = [
        t for t in tokens
        if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                          tokenize.DEDENT, tokenize.COMMENT)
    ]

    line_info = _classify_lines(source)
    loc = len(source.splitlines())

    vg  = _cyclomatic_complexity(tree)
    evg = _essential_complexity(tree)
    ivg = _design_complexity(vg, evg)
    halstead = _halstead_metrics(non_ws_tokens)
    bc = _branch_count(tree)

    return {
        'loc':               loc,
        'v(g)':              vg,
        'ev(g)':             evg,
        'iv(g)':             ivg,
        'n':                 halstead['n'],
        'v':                 halstead['v'],
        'l':                 halstead['l'],
        'd':                 halstead['d'],
        'i':                 halstead['i'],
        'e':                 halstead['e'],
        'b':                 halstead['b'],
        't':                 halstead['t'],
        'lOCode':            line_info['code_lines'],
        'lOComment':         line_info['comment_lines'],
        'lOBlank':           line_info['blank_lines'],
        'locCodeAndComment': line_info['code_and_comment'],
        'uniq_Op':           halstead['uniq_Op'],
        'uniq_Opnd':         halstead['uniq_Opnd'],
        'total_Op':          halstead['total_Op'],
        'total_Opnd':        halstead['total_Opnd'],
        'branchCount':       bc,
    }


def get_feature_vector(source: str) -> List[float]:
    m = extract_metrics(source)
    return [float(m[col]) for col in COLUMN_ORDER]


# ---------------------------------------------------------------------------
# Entry point – take user input, print only the vector
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import sys

    print("Paste your Python code below.")
    print("When done, press Ctrl+D (Linux/Mac) or Ctrl+Z then Enter (Windows):\n")

    source = sys.stdin.read()

    if not source.strip():
        print("No code provided. Exiting.")
        sys.exit(1)

    try:
        vector = get_feature_vector(source)
        print(vector)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)