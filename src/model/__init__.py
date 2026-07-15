"""
Compatibility exports for the refactored model package.
"""

from .helpers import extract_answer
from .main import QwenInference

__all__ = ["QwenInference", "extract_answer"]
