"""
java_metrics_parser.py
======================
StaticScope – Java Source Code Metrics Extractor
-------------------------------------------------
Accepts Java source code as a string and returns a feature vector
containing all 21 columns present in the NASA PROMISE datasets
(CM1, JM1, KC1, PC1):

  loc, v(g), ev(g), iv(g), n, v, l, d, i, e, b, t,
  lOCode, lOComment, lOBlank, locCodeAndComment,
  uniq_Op, uniq_Opnd, total_Op, total_Opnd, branchCount

Usage (standalone):
    python java_metrics_parser.py

Usage (as a module / Flask endpoint):
    from java_metrics_parser import extract_metrics
    vector = extract_metrics(java_source_code_string)

The function returns a dict and also prints a ready-to-use NumPy /
pandas-compatible list in the correct column order.
"""

import re
import math
from collections import Counter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_string_literals(code: str) -> str:
    """Replace string/char literals with placeholders so their contents
    don't pollute operator/operand counts."""
    code = re.sub(r'"(?:[^"\\]|\\.)*"', '"STR"', code)
    code = re.sub(r"'(?:[^'\\]|\\.)'", "'C'", code)
    return code


def _split_lines(code: str):
    return code.splitlines()


# ---------------------------------------------------------------------------
# Line-count metrics
# ---------------------------------------------------------------------------

def _line_counts(lines):
    """
    Returns:
        loc                 – total physical lines of code (all lines)
        lOCode              – lines that contain actual code (non-blank, non-comment-only)
        lOComment           – lines that are *pure* comment lines
        lOBlank             – blank lines
        locCodeAndComment   – lines that have both code AND a comment on same line
    """
    loc = len(lines)
    lOCode = 0
    lOComment = 0
    lOBlank = 0
    locCodeAndComment = 0

    in_block_comment = False

    for raw in lines:
        line = raw.strip()

        if not line:
            lOBlank += 1
            continue

        # Track block comments
        if in_block_comment:
            if '*/' in line:
                in_block_comment = False
                # rest after */ might have code
                after = line[line.index('*/') + 2:].strip()
                if after and not after.startswith('//'):
                    lOCode += 1
                else:
                    lOComment += 1
            else:
                lOComment += 1
            continue

        if line.startswith('/*') or line.startswith('/**'):
            in_block_comment = '*/' not in line
            lOComment += 1
            continue

        if line.startswith('//'):
            lOComment += 1
            continue

        # Check for inline comment
        # Naive: look for // not inside a string
        stripped = _strip_string_literals(line)
        has_inline_comment = '//' in stripped or '/*' in stripped
        if has_inline_comment:
            locCodeAndComment += 1
            lOCode += 1
        else:
            lOCode += 1

    return loc, lOCode, lOComment, lOBlank, locCodeAndComment


# ---------------------------------------------------------------------------
# Halstead metrics
# ---------------------------------------------------------------------------

# Java operators (ordered longest-first to avoid partial matches)
JAVA_OPERATORS = [
    # 3-char
    '>>>',
    # 2-char
    '==', '!=', '<=', '>=', '&&', '||', '++', '--',
    '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=',
    '<<', '>>', '>>>', '->', '::',
    # 1-char
    '+', '-', '*', '/', '%', '=', '<', '>',
    '&', '|', '^', '~', '!', '?', ':',
    '(', ')', '{', '}', '[', ']', ';', ',', '.',
]

# Java keywords treated as operators (control-flow / declaration keywords)
KEYWORD_OPERATORS = {
    'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'default',
    'break', 'continue', 'return', 'throw', 'throws', 'try', 'catch',
    'finally', 'new', 'instanceof', 'class', 'interface', 'enum',
    'extends', 'implements', 'import', 'package', 'public', 'private',
    'protected', 'static', 'final', 'abstract', 'synchronized',
    'volatile', 'transient', 'native', 'strictfp', 'void',
    'boolean', 'byte', 'char', 'short', 'int', 'long', 'float', 'double',
}

_OP_PATTERN = re.compile(
    r'(\d+\.\d+[fFdDlL]?'                      # float literals
    r'|\d+[lLfFdD]?'                            # int literals
    r'|"(?:[^"\\]|\\.)*"'                       # string literals
    r"|'(?:[^'\\]|\\.)*'"                       # char literals
    r'|[A-Za-z_]\w*'                            # identifiers / keywords
    r'|>>>|>>=|<<=|&&|\|\||[=!<>]=|[-+]{2}'    # multi-char ops
    r'|[-+*/%%=<>&|^~!?:;,.()\[\]{}]'          # single-char ops
    r')',
    re.DOTALL
)


def _halstead(code: str):
    """
    Tokenise Java source and compute Halstead vocabulary metrics.

    Returns:
        uniq_Op    – number of unique operators  (η1)
        uniq_Opnd  – number of unique operands   (η2)
        total_Op   – total operator occurrences  (N1)
        total_Opnd – total operand occurrences   (N2)
        n          – program length  N = N1 + N2
        v          – volume         V = N * log2(η1 + η2)
        l          – level          L = (2/η1) * (η2/N2)  [clamped to [0,1]]
        d          – difficulty     D = 1/L
        i          – intelligence   I = L * V
        e          – effort         E = D * V
        b          – bugs estimate  B = V / 3000
        t          – time           T = E / 18  (seconds)
    """
    # Remove comments before tokenising
    clean = re.sub(r'//[^\n]*', '', code)
    clean = re.sub(r'/\*.*?\*/', '', clean, flags=re.DOTALL)

    operators = []
    operands = []

    tokens = _OP_PATTERN.findall(clean)

    for tok in tokens:
        if not tok.strip():
            continue

        # Numeric literal → operand
        if re.match(r'^\d', tok):
            operands.append(tok)
            continue

        # String / char literal → operand
        if tok.startswith('"') or tok.startswith("'"):
            operands.append(tok)
            continue

        # Identifier or keyword
        if re.match(r'^[A-Za-z_]\w*$', tok):
            if tok in KEYWORD_OPERATORS:
                operators.append(tok)
            else:
                operands.append(tok)
            continue

        # Everything else is an operator symbol
        if tok.strip() in ('', ' ', '\t', '\n'):
            continue
        operators.append(tok)

    op_counter = Counter(operators)
    opnd_counter = Counter(operands)

    eta1 = len(op_counter)       # unique operators
    eta2 = len(opnd_counter)     # unique operands
    N1 = sum(op_counter.values())  # total operators
    N2 = sum(opnd_counter.values())  # total operands

    N = N1 + N2
    eta = eta1 + eta2

    V = N * math.log2(eta) if eta > 1 else 0.0
    L = (2 / eta1) * (eta2 / N2) if eta1 > 0 and N2 > 0 else 0.0
    L = min(L, 1.0)
    D = 1 / L if L > 0 else 0.0
    I = L * V
    E = D * V
    B = V / 3000.0
    T = E / 18.0

    return {
        'uniq_Op': float(eta1),
        'uniq_Opnd': float(eta2),
        'total_Op': float(N1),
        'total_Opnd': float(N2),
        'n': float(N),
        'v': round(V, 4),
        'l': round(L, 6),
        'd': round(D, 4),
        'i': round(I, 4),
        'e': round(E, 4),
        'b': round(B, 6),
        't': round(T, 4),
    }


# ---------------------------------------------------------------------------
# Cyclomatic complexity  v(g), ev(g), iv(g)
# ---------------------------------------------------------------------------

# Predicates that add a branch (McCabe)
_BRANCH_KEYWORDS = re.compile(
    r'\b(if|else\s+if|for|while|do|case|catch|&&|\|\||\?)\b'
)

# For ev(g): structured exits — these reduce essential complexity
_STRUCTURED_EXITS = re.compile(r'\b(break|continue|return|throw)\b')

# For iv(g): design complexity — calls inside conditions
_CALL_IN_CONDITION = re.compile(
    r'\b(if|while|for)\s*\(([^)]*)\)',
    re.DOTALL
)


def _cyclomatic(code: str):
    """
    Compute:
        v(g)  – McCabe cyclomatic complexity
        ev(g) – essential complexity  (structured / unstructured exits)
        iv(g) – design (module) complexity
        branchCount – raw count of decision branches
    """
    # Strip comments and strings for accurate matching
    clean = re.sub(r'//[^\n]*', '', code)
    clean = re.sub(r'/\*.*?\*/', '', clean, flags=re.DOTALL)
    clean = _strip_string_literals(clean)

    # Count decision points
    branch_points = len(_BRANCH_KEYWORDS.findall(clean))

    # branchCount in the dataset = 2 * (branch_points + 1) roughly,
    # but empirically the NASA datasets store it as (branch_points * 2)
    branchCount = branch_points * 2

    vg = branch_points + 1          # McCabe: edges - nodes + 2 = decisions + 1

    # essential complexity: subtract well-structured single-exit constructs
    # Simple proxy: ev(g) = vg minus clearly structured if/for/while blocks
    structured = len(re.findall(r'\b(for|while|do)\b', clean))
    evg = max(1, vg - structured)

    # design complexity: count unique called methods (operand calls)
    method_calls = len(re.findall(r'\b\w+\s*\(', clean))
    ivg = max(1, min(vg, method_calls))  # bounded by vg

    return {
        'v(g)': float(vg),
        'ev(g)': float(evg),
        'iv(g)': float(ivg),
        'branchCount': float(branchCount),
    }


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

# Column order matching the NASA PROMISE datasets
FEATURE_COLUMNS = [
    'loc', 'v(g)', 'ev(g)', 'iv(g)',
    'n', 'v', 'l', 'd', 'i', 'e', 'b', 't',
    'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment',
    'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd',
    'branchCount',
]


def extract_metrics(java_code: str) -> dict:
    """
    Parse Java source code and extract all 21 static metrics.

    Parameters
    ----------
    java_code : str
        Full text of a Java source file or method.

    Returns
    -------
    dict
        Keys are the 21 feature column names (same as the NASA PROMISE
        datasets: CM1, JM1, KC1, PC1).  No 'defects' key is included
        because that is the prediction target.

    Example
    -------
    >>> metrics = extract_metrics(java_source)
    >>> vector  = [metrics[col] for col in FEATURE_COLUMNS]
    """
    lines = _split_lines(java_code)

    # Line counts
    loc, lOCode, lOComment, lOBlank, locCodeAndComment = _line_counts(lines)

    # Halstead
    halstead = _halstead(java_code)

    # Cyclomatic
    cyclo = _cyclomatic(java_code)

    metrics = {
        'loc': float(loc),
        'lOCode': lOCode,
        'lOComment': lOComment,
        'lOBlank': lOBlank,
        'locCodeAndComment': locCodeAndComment,
        **halstead,
        **cyclo,
    }

    return metrics


def metrics_to_vector(metrics: dict) -> list:
    """
    Convert a metrics dict to a flat list in the exact column order
    used by the NASA PROMISE datasets.

    Parameters
    ----------
    metrics : dict
        Output of extract_metrics().

    Returns
    -------
    list of float
        21-element feature vector ready for model.predict([vector]).
    """
    return [metrics[col] for col in FEATURE_COLUMNS]


# ---------------------------------------------------------------------------
# Flask-ready helper
# ---------------------------------------------------------------------------

def parse_and_vectorize(java_code: str) -> dict:
    """
    Convenience wrapper for Flask endpoints.

    Returns
    -------
    dict with keys:
        'metrics'  – the full metrics dict
        'vector'   – 21-element list (model-ready)
        'columns'  – ordered column names
    """
    metrics = extract_metrics(java_code)
    vector = metrics_to_vector(metrics)
    return {
        'metrics': metrics,
        'vector': vector,
        'columns': FEATURE_COLUMNS,
    }


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

SAMPLE_JAVA = '''
package com.example;

/**
 * Sample Java class for testing StaticScope parser.
 */
public class Calculator {

    // Performs addition
    public int add(int a, int b) {
        return a + b;
    }

    public double divide(double numerator, double denominator) {
        if (denominator == 0) {
            throw new IllegalArgumentException("Division by zero");
        }
        return numerator / denominator;
    }

    public String classify(int value) {
        if (value > 100) {
            return "HIGH";
        } else if (value > 50) {
            return "MEDIUM";
        } else {
            return "LOW";
        }
    }

    public int factorial(int n) {
        if (n < 0) throw new IllegalArgumentException("Negative input");
        int result = 1;
        for (int i = 2; i <= n; i++) {
            result *= i;
        }
        return result;
    }

    public boolean isPrime(int n) {
        if (n < 2) return false;
        for (int i = 2; i * i <= n; i++) {
            if (n % i == 0) return false;
        }
        return true;
    }
}
'''


if __name__ == '__main__':
    print("=" * 60)
    print("StaticScope – Java Metrics Parser Demo")
    print("=" * 60)

    result = parse_and_vectorize(SAMPLE_JAVA)

    print("\n📊  Extracted Metrics:")
    print("-" * 40)
    for col in FEATURE_COLUMNS:
        print(f"  {col:<22} = {result['metrics'][col]}")

    print("\n🔢  Feature Vector (model input):")
    print("-" * 40)
    print(result['vector'])

    print("\n📋  Column Order:")
    print("-" * 40)
    print(result['columns'])

    print("\n✅  Vector length:", len(result['vector']))

    # Show how to use with a trained model
    print("\n💡  Usage with trained model:")
    print("-" * 40)
    print("  import numpy as np")
    print("  from java_metrics_parser import parse_and_vectorize")
    print()
    print("  result = parse_and_vectorize(java_source_code)")
    print("  vector = np.array(result['vector']).reshape(1, -1)")
    print("  prediction = model.predict(vector)          # 0 or 1")
    print("  probability = model.predict_proba(vector)   # [no_defect, defect]")
