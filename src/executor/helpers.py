"""
executor/helpers.py - Helper functions for the executor.
"""
import json
from pathlib import Path
from typing import Optional

def normalize_program(prog: Optional[str]) -> str:
    """Normalize program string by stripping all whitespace and lowercasing."""
    if not prog:
        return ""
    return "".join(prog.split()).lower()


def classify_question_type(program: str) -> str:
    """
    Assign a question type based on the operations in the program.

    Returns one of: addition, subtraction, multiplication, division, table_op, or "other".
    """
    if not program:
        return "other"
    p_lower = program.lower()
    if "add" in p_lower:
        return "addition"
    elif "subtract" in p_lower:
        return "subtraction"
    elif "multiply" in p_lower:
        return "multiplication"
    elif "divide" in p_lower:
        return "division"
    elif "table_" in p_lower:
        return "table_op"
    return "other"

def _parse_row(row: dict, idx: int) -> list[tuple[str, str, str, str, list[list[str]], str]]:
    """
    Parse a flat dataset row into a single evaluation tuple (passage, question, gold, q_type, table, exe_ans).
    """
    passage = row.get("context") or ""
    question = row.get("question") or ""
    gold = row.get("answer") or ""
    table = row.get("table") or []
    exe_ans = row.get("exe_ans") or ""
    
    # Classify based on the gold program operations
    q_type = classify_question_type(gold)

    # Return as a single question result
    return [(passage, question, gold, q_type, table, exe_ans)]

class PredictionCache:
    """Simple on-disk cache for per-strategy, per-question prediction records.

    Stores a JSON mapping {"<strategy_id>::<question_id>": {...}} in a single
    JSON file. Designed for local experiments to avoid re-running unchanged
    strategy/example pairs.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def _key(self, strategy_id: str, question_id: str) -> str:
        return f"{strategy_id}::{question_id}"

    def get(self, strategy_id: str, question_id: str) -> dict | None:
        return self._data.get(self._key(strategy_id, question_id))

    def set(self, strategy_id: str, question_id: str, record: dict) -> None:
        self._data[self._key(strategy_id, question_id)] = record
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            # Fail silently on write errors; caching is an optimization.
            pass
