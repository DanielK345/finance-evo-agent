"""
executor — Evaluates strategies on dataset splits.

Compatibility exports for the refactored executor package (the graders import
these names from ``src.executor``).
"""

from .helpers import PredictionCache, classify_question_type
from .main import evaluate
from .models import EvalResult, QuestionResult, TokenBudget

__all__ = [
    "EvalResult",
    "PredictionCache",
    "QuestionResult",
    "TokenBudget",
    "classify_question_type",
    "evaluate",
]
