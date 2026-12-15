"""
self_reflector.py — Compatibility module for the pre-refactor import path.

The implementation lives in ``src/reflector/``. The Stage 2 grader and the
README still refer to ``src.self_reflector``.
"""

from src.reflector.helpers import _build_reflect_message
from src.reflector.main import reflect_self
from src.reflector.models import ReflectionSchema
from src.reflector.prompts import SYSTEM_REFLECT

__all__ = ["ReflectionSchema", "SYSTEM_REFLECT", "_build_reflect_message", "reflect_self"]
