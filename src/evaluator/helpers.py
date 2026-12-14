import re
from typing import List

# "$ -1046 ( 1046 )": the number followed by its magnitude in parentheses.
_ANNOTATED = re.compile(r"^\s*\$?\s*([-+]?)\s*\$?\s*(\d[\d,]*\.?\d*|\.\d+)\s*%?\s*\(\s*[\d,]*\.?\d+\s*%?\s*\)\s*%?\s*$")
# "(79)" or "$ (1,234)": accounting notation for a negative number.
_PAREN_NEGATIVE = re.compile(r"^\s*\$?\s*\(\s*\$?\s*(\d[\d,]*\.?\d*|\.\d+)\s*%?\s*\)\s*%?\s*$")


def extract_numbers(text: str) -> List[float]:
    """Extract all numbers from a table cell string."""
    text = text.replace(',', '')
    matches = re.findall(r'[-+]?\d*\.?\d+', text)
    return [float(m) for m in matches]


def cell_numbers(text: str) -> List[float]:
    """
    Numbers in a table cell, following the FinQA conventions:

    - "$ -1046 ( 1046 )" -> [-1046.0]   (the parenthesised magnitude is an annotation)
    - "(79)"             -> [-79.0]     (accounting negative)
    - "20.5%"            -> [0.205]     (percent cells are ratios)
    - anything else      -> every number in the cell, as extract_numbers does
    """
    text = str(text)
    scale = 0.01 if "%" in text else 1.0
    m = _ANNOTATED.match(text)
    if m:
        value = float(m.group(2).replace(",", ""))
        return [(-value if m.group(1) == "-" else value) * scale]
    m = _PAREN_NEGATIVE.match(text)
    if m:
        return [-float(m.group(1).replace(",", "")) * scale]
    return [n * scale for n in extract_numbers(text)]


_QUOTES = "\"'`\u201c\u201d\u2018\u2019"


def strip_label_quotes(label: str) -> str:
    """'"quyết toán"' -> 'quyết toán' (models often quote row labels; the table never does)."""
    label = label.strip()
    while len(label) >= 2 and label[0] in _QUOTES and label[-1] in _QUOTES:
        label = label[1:-1].strip()
    return label


def parse_literal(arg: str) -> float:
    """Program literal: '1,234' -> 1234.0, '20%' -> 0.2 (FinQA convention). Raises ValueError."""
    text = arg.strip().replace(",", "")
    if text.endswith("%"):
        return float(text[:-1].strip()) / 100.0
    return float(text)
