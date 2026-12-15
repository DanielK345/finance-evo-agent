"""
self_proposer.py — Compatibility module for the pre-refactor import path.

The implementation lives in ``src/proposer/``. The Stage 3 grader and the
README still refer to ``src.self_proposer``. The refactor renamed
``_is_valid_dsl_program`` to ``is_valid_dsl_program``; both names are exported.
"""

from src.proposer.helpers import (
    _build_propose_message,
    generate_few_shot_reasoning,
    is_valid_dsl_program,
)
from src.proposer.main import propose_self
from src.proposer.models import FewShotExampleSchema, ProposerSchema
from src.proposer.prompts import SYSTEM_PROPOSE

_is_valid_dsl_program = is_valid_dsl_program

__all__ = [
    "FewShotExampleSchema",
    "ProposerSchema",
    "SYSTEM_PROPOSE",
    "_build_propose_message",
    "_is_valid_dsl_program",
    "generate_few_shot_reasoning",
    "is_valid_dsl_program",
    "propose_self",
]
