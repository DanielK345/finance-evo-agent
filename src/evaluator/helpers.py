import re
from typing import List

def extract_numbers(text: str) -> List[float]:
    """Extract all numbers from a table cell string."""
    text = text.replace(',', '')
    matches = re.findall(r'[-+]?\d*\.?\d+', text)
    return [float(m) for m in matches]