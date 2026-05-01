"""
StaticScope - C/C++ Code Parser for Defect Risk Prediction
Extracts software metrics from C/C++ code and creates feature vectors
matching the JM1 dataset structure.

Dataset Columns:
loc, v(g), ev(g), iv(g), n, v, l, d, i, e, b, t, lOCode, lOComment, lOBlank, 
locCodeAndComment, uniq_Op, uniq_Opnd, total_Op, total_Opnd, branchCount
"""

import re
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np


class CppCodeParser:
    """
    Parser for C/C++ code that extracts software metrics.
    Computes Halstead and complexity metrics from source code.
    """

    # Halstead operators in C/C++
    HALSTEAD_OPERATORS = {
        # Arithmetic
        '+', '-', '*', '/', '%', '++', '--',
        # Logical
        '&&', '||', '!', '<', '>', '<=', '>=', '==', '!=',
        # Bitwise
        '&', '|', '^', '~', '<<', '>>',
        # Assignment
        '=', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>=',
        # Special operators
        '?', ':', '.', '->', '::',
        # Keywords acting as operators
        'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'default',
        'return', 'break', 'continue', 'goto', 'sizeof', 'typeof',
        'new', 'delete', 'throw', 'try', 'catch', 'class', 'struct', 'union'
    }

    # Halstead operands (identifiers, literals, etc.)
    # We'll extract these dynamically from the code

    def __init__(self):
        """Initialize the parser"""
        self.metrics = {
            'loc': 0,           # Lines of Code
            'v_g': 0,           # Cyclomatic Complexity (McCabe)
            'ev_g': 0,          # Essential Complexity
            'iv_g': 0,          # Design Complexity
            'n': 0,             # Total operators
            'v': 0,             # Volume (Halstead)
            'l': 0,             # Program length
            'd': 0,             # Difficulty (Halstead)
            'i': 0,             # Intelligence content
            'e': 0,             # Effort (Halstead)
            'b': 0,             # Bugs (Halstead)
            't': 0,             # Time (Halstead)
            'lOCode': 0,        # Lines of Code (executable)
            'lOComment': 0,     # Lines of Comments
            'lOBlank': 0,       # Lines of Blank
            'locCodeAndComment': 0,  # Lines with code and comment
            'uniq_Op': 0,       # Unique operators
            'uniq_Opnd': 0,     # Unique operands
            'total_Op': 0,      # Total operators
            'total_Opnd': 0,    # Total operands
            'branchCount': 0    # Branch count
        }
        
    def parse(self, code: str) -> Dict[str, float]:
        """
        Parse C/C++ code and extract all metrics.
        
        Args:
            code (str): C/C++ source code as text
            
        Returns:
            Dict[str, float]: Dictionary containing all computed metrics
        """
        self.code = code
        self.metrics = {k: 0 for k in self.metrics}  # Reset metrics
        
        # Remove comments first (but count them)
        self._count_comments()
        code_without_comments = self._remove_comments(code)
        
        # Basic line-based metrics
        self._count_lines(code_without_comments)
        
        # Token-based metrics
        self._extract_halstead_metrics(code_without_comments)
        
        # Complexity metrics
        self._calculate_cyclomatic_complexity(code_without_comments)
        
        # Branch counting
        self._count_branches(code_without_comments)
        
        return self.metrics.copy()

    def _count_comments(self):
        """Count comment lines and lines with code and comments"""
        lines = self.code.split('\n')
        comment_lines = 0
        code_and_comment_lines = 0
        
        for line in lines:
            stripped = line.strip()
            
            # Single-line comment
            if '//' in line:
                # Check if there's code before the comment
                code_part = line.split('//')[0].strip()
                if code_part:
                    code_and_comment_lines += 1
                else:
                    comment_lines += 1
            
            # Multi-line comment lines are handled separately
            elif '/*' in line or '*' in line:
                if stripped.startswith('*') or stripped.startswith('/*'):
                    comment_lines += 1
        
        self.metrics['lOComment'] = comment_lines
        self.metrics['locCodeAndComment'] = code_and_comment_lines

    def _remove_comments(self, code: str) -> str:
        """
        Remove single-line and multi-line comments from code.
        
        Args:
            code (str): Source code with comments
            
        Returns:
            str: Source code without comments
        """
        # Remove multi-line comments /* ... */
        code = re.sub(r'/\*[\s\S]*?\*/', '', code)
        
        # Remove single-line comments //
        code = re.sub(r'//.*$', '', code, flags=re.MULTILINE)
        
        return code

    def _count_lines(self, code_without_comments: str):
        """
        Count lines of code, blank lines.
        
        Args:
            code_without_comments (str): Code without comments
        """
        lines = code_without_comments.split('\n')
        loc = 0
        blank_lines = 0
        
        for line in lines:
            stripped = line.strip()
            
            if not stripped:
                blank_lines += 1
            else:
                loc += 1
        
        self.metrics['loc'] = loc
        self.metrics['lOBlank'] = blank_lines
        self.metrics['lOCode'] = loc

    def _extract_halstead_metrics(self, code: str):
        """
        Extract Halstead metrics from the code.
        These metrics measure program complexity and size.
        
        Args:
            code (str): Code without comments
        """
        # Tokenize code
        tokens = self._tokenize(code)
        
        operators = []
        operands = []
        unique_operators = set()
        unique_operands = set()
        
        for token in tokens:
            if token in self.HALSTEAD_OPERATORS:
                operators.append(token)
                unique_operators.add(token)
            else:
                # Check if it's a valid operand (identifier, number, string)
                if self._is_valid_operand(token):
                    operands.append(token)
                    unique_operands.add(token)
        
        # Store counts
        self.metrics['total_Op'] = len(operators)
        self.metrics['total_Opnd'] = len(operands)
        self.metrics['uniq_Op'] = len(unique_operators)
        self.metrics['uniq_Opnd'] = len(unique_operands)
        
        # Calculate Halstead metrics
        n1 = len(unique_operators)  # Unique operators
        n2 = len(unique_operands)   # Unique operands
        N1 = len(operators)          # Total operators
        N2 = len(operands)           # Total operands
        
        # Program length (N)
        if N1 > 0 and N2 > 0:
            N = N1 + N2
            self.metrics['n'] = N
            
            # Vocabulary (n)
            n = n1 + n2
            
            # Volume (V = N * log2(n))
            if n > 0:
                self.metrics['v'] = N * np.log2(n)
                
                # Difficulty (D = (n1/2) * (N2/n2))
                if n2 > 0:
                    self.metrics['d'] = (n1 / 2) * (N2 / n2)
                
                # Effort (E = V * D)
                self.metrics['e'] = self.metrics['v'] * self.metrics['d']
                
                # Time to implement (T = E / 18 seconds)
                self.metrics['t'] = self.metrics['e'] / 18
                
                # Bugs (B = E^(2/3) / 3000)
                self.metrics['b'] = (self.metrics['e'] ** (2/3)) / 3000
                
                # Program length estimation (L = N / (log2(n))^2)
                if n > 0:
                    self.metrics['l'] = N / (np.log2(n) ** 2)

    def _tokenize(self, code: str) -> List[str]:
        """
        Tokenize C/C++ code.
        
        Args:
            code (str): Source code
            
        Returns:
            List[str]: List of tokens
        """
        # Pattern for tokenization
        # Matches operators, identifiers, numbers, strings, etc.
        token_pattern = r'''
            (\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=|  # Compound assignments
             &&|\|\||\s*<=|\s*>=|==|!=|<<|>>|->|::|[+\-*/%&|^~!<>=?:.])|  # Operators
            ("[^"]*"|'[^']*')|  # Strings and chars
            (\b\d+\b)|  # Numbers
            ([a-zA-Z_]\w*)  # Identifiers
        '''
        
        # Simpler tokenization
        tokens = []
        
        # Remove string literals and character literals (count them as single operand)
        temp_code = re.sub(r'"[^"]*"', '"STRING"', code)
        temp_code = re.sub(r"'[^']*'", "'CHAR'", temp_code)
        
        # Split by whitespace and punctuation
        token_list = re.findall(
            r'(\+\+|--|->|::|<<|>>|<=|>=|==|!=|&&|\|\||[+\-*/%&|^~!<>=?:.,;()[\]{}]|[a-zA-Z_]\w*|\d+)',
            temp_code
        )
        
        return token_list

    def _is_valid_operand(self, token: str) -> bool:
        """
        Check if token is a valid operand.
        
        Args:
            token (str): Token to check
            
        Returns:
            bool: True if valid operand
        """
        # Identifier
        if re.match(r'^[a-zA-Z_]\w*$', token):
            return True
        
        # Number
        if re.match(r'^\d+(\.\d+)?$', token):
            return True
        
        # String or char literal marker
        if token in ['"STRING"', "'CHAR'"]:
            return True
        
        return False

    def _calculate_cyclomatic_complexity(self, code: str):
        """
        Calculate cyclomatic complexity (v(g)) and related metrics.
        
        Args:
            code (str): Code without comments
        """
        # Count decision points
        decision_keywords = [
            r'\bif\b', r'\belse\b', r'\bfor\b', r'\bwhile\b',
            r'\bdo\b', r'\bswitch\b', r'\bcase\b',
            r'\bcatch\b', r'\bdefault\b'
        ]
        
        # Count occurrences of decision keywords
        complexity = 1  # Base complexity
        
        for keyword in decision_keywords:
            matches = len(re.findall(keyword, code))
            complexity += matches
        
        # Count logical operators (&&, ||)
        logical_and = len(re.findall(r'&&', code))
        logical_or = len(re.findall(r'\|\|', code))
        ternary = len(re.findall(r'\?', code))
        
        complexity += logical_and + logical_or + ternary
        
        self.metrics['v_g'] = max(1, complexity)
        
        # Essential complexity (minimal when using structured programming)
        self.metrics['ev_g'] = max(1, complexity - 1)
        
        # Design complexity (simplified)
        self.metrics['iv_g'] = max(1, complexity // 2)

    def _count_branches(self, code: str):
        """
        Count branch points in the code.
        
        Args:
            code (str): Code without comments
        """
        branch_patterns = [
            r'\bif\b',
            r'\belse\s+if\b',
            r'\bfor\b',
            r'\bwhile\b',
            r'\bdo\b',
            r'\bswitch\b',
            r'\bcase\b',
            r'\bcatch\b',
            r'&&',  # Logical AND
            r'\|\|',  # Logical OR
            r'\?.*:',  # Ternary operator
        ]
        
        branch_count = 0
        for pattern in branch_patterns:
            branch_count += len(re.findall(pattern, code))
        
        self.metrics['branchCount'] = branch_count

    def get_feature_vector(self) -> np.ndarray:
        """
        Get the parsed metrics as a feature vector in the order of the dataset.
        
        Returns:
            np.ndarray: Feature vector with values in dataset column order
        """
        # Order must match the dataset: 
        # loc, v(g), ev(g), iv(g), n, v, l, d, i, e, b, t, lOCode, lOComment, lOBlank,
        # locCodeAndComment, uniq_Op, uniq_Opnd, total_Op, total_Opnd, branchCount
        
        feature_order = [
            'loc',
            'v_g',
            'ev_g',
            'iv_g',
            'n',
            'v',
            'l',
            'd',
            'i',
            'e',
            'b',
            't',
            'lOCode',
            'lOComment',
            'lOBlank',
            'locCodeAndComment',
            'uniq_Op',
            'uniq_Opnd',
            'total_Op',
            'total_Opnd',
            'branchCount'
        ]
        
        vector = []
        for feature in feature_order:
            value = self.metrics.get(feature, 0)
            # Handle NaN and infinite values
            if isinstance(value, float):
                if np.isnan(value) or np.isinf(value):
                    value = 0
            vector.append(float(value))
        
        return np.array(vector)

    def get_metrics_dict(self) -> Dict[str, float]:
        """
        Get all metrics as a dictionary.
        
        Returns:
            Dict[str, float]: All computed metrics
        """
        return self.metrics.copy()


def parse_code_input(code_text: str) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Main function to parse C/C++ code and return metrics and feature vector.
    
    Args:
        code_text (str): C/C++ source code as string
        
    Returns:
        Tuple containing:
            - Dictionary of all metrics
            - Feature vector as numpy array
    """
    parser = CppCodeParser()
    metrics = parser.parse(code_text)
    feature_vector = parser.get_feature_vector()
    
    return metrics, feature_vector


def format_output(metrics: Dict[str, float], feature_vector: np.ndarray) -> str:
    """
    Format the parser output for display.
    Only outputs the feature vector line for ML model use.
    
    Args:
        metrics (Dict[str, float]): Computed metrics
        feature_vector (np.ndarray): Feature vector
        
    Returns:
        str: Formatted output
    """
    output = "FEATURE VECTOR (for ML model):\n"
    output += "  " + ", ".join([f"{v:.2f}" for v in feature_vector]) + "\n"
    
    return output


# Example usage and test
if __name__ == "__main__":
    import sys

    print("StaticScope - C/C++ Code Parser")
    print("Paste your complete C/C++ code below.")
    print("When done, press Enter twice to get the result:")
    print("-" * 60)

    lines = []
    consecutive_blanks = 0

    while True:
        try:
            line = input()
            if line == "":
                consecutive_blanks += 1
                if consecutive_blanks >= 2:
                    break
                lines.append(line)
            else:
                consecutive_blanks = 0
                lines.append(line)
        except EOFError:
            break

    user_code = "\n".join(lines).strip()

    if not user_code:
        print("No code provided. Exiting.")
    else:
        metrics, vector = parse_code_input(user_code)
        print(format_output(metrics, vector))
