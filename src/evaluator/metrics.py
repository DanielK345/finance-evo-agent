"""
evaluator/metrics.py — The one evaluator used by EvoAgent and EvoACE.

`evaluate_program` (evaluator/main.py) stays the executor: it already handles
the Vietnamese table quirks (substring row match, "$ -61.1 ( 61.1 )" cells,
labels that contain parentheses). This module adds what the ACE design needs
on top of it:

- EA  (execution accuracy): executed value matches the gold value within a
  fixed absolute tolerance (the repo's rule, 1e-4 by default).
- PA  (program accuracy): canonicalised predicted program equals the
  canonicalised gold program. Diagnostic only.
- outcome classes: correct / lucky_guess / exec_mismatch / wrong_reasoning.
- plan family: the shape of a program (RATIO, PCT_CHANGE, ...), language-agnostic.
- extract_program: accepts every output format the prompts in this repo ask
  for (CoT JSON after </think>, a PROGRAM: line, a fenced block, a bare line).
"""

from __future__ import annotations

import json
import math
import re
from typing import Iterable, Optional

from .main import evaluate_program

DEFAULT_EA_TOLERANCE = 1e-4

TABLE_OPS = ("table_max", "table_min", "table_sum", "table_average")
BINARY_OPS = ("add", "subtract", "multiply", "divide", "exp", "greater")
ALL_OPS = BINARY_OPS + TABLE_OPS

OUTCOMES = ("correct", "lucky_guess", "exec_mismatch", "wrong_reasoning")

PLAN_FAMILIES = (
    "RATIO",
    "PCT_CHANGE",
    "DIFF",
    "SUM",
    "AVERAGE",
    "SHARE_OF_SUM",
    "SCALE",
    "RATIO_SCALED",
    "TABLE_AGG",
    "MULTI_STEP",
    "OTHER",
    "NO_PROGRAM",
)

_CONST_RE = re.compile(r"\bconst_(m1|\d+)\b", re.I)
_STEP_START = re.compile(
    r"^\s*(add|subtract|multiply|divide|exp|greater|table_(?:max|min|sum|average))\s*\(",
    re.I,
)
_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?$", re.I)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def split_steps(program: Optional[str]) -> list[tuple[str, str]]:
    """
    Split a flat program into (op, raw_argument_string) pairs.

    Parentheses inside arguments (row labels such as ``OPMargin(%)``) are kept
    with the argument, the same way ``evaluate_program`` parses them.
    """
    steps: list[tuple[str, str]] = []
    if not program:
        return steps
    op, args, depth = "", "", 0
    for ch in program:
        if depth == 0:
            if ch == "(":
                depth = 1
            elif ch.isalnum() or ch == "_":
                op += ch
            elif ch == ",":
                op = ""
            continue
        if ch == "(":
            depth += 1
            args += ch
        elif ch == ")":
            depth -= 1
            if depth == 0:
                steps.append((op.strip().lower(), args.strip()))
                op, args = "", ""
            else:
                args += ch
        else:
            args += ch
    return steps


def op_sequence(program: Optional[str]) -> list[str]:
    return [op for op, _ in split_steps(program)]


def count_ops(program: Optional[str]) -> int:
    return len(split_steps(program))


def _table_label(args: str) -> str:
    label, _, tail = args.rpartition(",")
    if tail.strip().lower() == "none" and label:
        return label.strip()
    return args.strip()


def step_args(op: str, args: str) -> list[str]:
    if op.startswith("table_"):
        return [_table_label(args), "none"]
    return [a.strip() for a in args.split(",")]


def _norm_label(text: str) -> str:
    from src.evaluator.helpers import strip_label_quotes

    return " ".join(strip_label_quotes(str(text)).lower().split())


def _const_value(token: str) -> Optional[float]:
    m = _CONST_RE.fullmatch(token.strip())
    if not m:
        return None
    return -1.0 if m.group(1).lower() == "m1" else float(m.group(1))


def parse_number(token: str) -> Optional[float]:
    """'5,735' -> 5735.0, '12%' -> 12.0 (the bare number; canonical_program divides by 100), 'const_100' -> 100.0."""
    const = _const_value(token)
    if const is not None:
        return const
    text = token.strip().replace(",", "").replace("%", "").replace("$", "").strip()
    if _NUMBER_RE.match(text):
        try:
            return float(text)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Execution and matching
# ---------------------------------------------------------------------------

def _replace_constants(program: str) -> str:
    def repl(m: re.Match) -> str:
        return "-1" if m.group(1).lower() == "m1" else m.group(1)

    return _CONST_RE.sub(repl, program)


def execute_program(program: Optional[str], table: Optional[list] = None) -> Optional[float]:
    """Execute a program with the repo executor; None when it cannot run."""
    if not program:
        return None
    try:
        value = evaluate_program(_replace_constants(program), table or [])
    except Exception:
        return None
    if value is None or isinstance(value, complex):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def gold_value(exe_ans, gold_program: Optional[str], table: Optional[list] = None) -> Optional[float]:
    """Gold value from `exe_ans`, falling back to executing the gold program."""
    if exe_ans not in (None, ""):
        try:
            return float(str(exe_ans).replace(",", ""))
        except (TypeError, ValueError):
            pass
    return execute_program(gold_program, table)


def ea_match(predicted: Optional[float], gold: Optional[float], tol: float = DEFAULT_EA_TOLERANCE) -> bool:
    if predicted is None or gold is None:
        return False
    try:
        return abs(float(predicted) - float(gold)) <= tol
    except (TypeError, ValueError, OverflowError):
        return False


COMMUTATIVE_OPS = ("add", "multiply")


def _canonical_operand(token: str) -> str:
    """'#0' stays a reference; '15%' is 0.15 (as the executor reads it); '100.00' is 100.0."""
    if token.startswith("#"):
        return token.replace(" ", "")
    num = parse_number(token)
    if num is None:
        return _norm_label(token)
    if token.strip().endswith("%"):
        num = num / 100.0
    return repr(num)


def canonical_program(program: Optional[str]) -> Optional[str]:
    """
    Canonical text for PA: number formatting, constants, case and spacing.

    Same rules as ViNumQA's strict PA (vinumqa/dsl.py::normalize_program_strict),
    so PA here is comparable with that repo: add and multiply are commutative
    (operands sorted) and a percent literal equals its decimal (15% == 0.15).
    """
    steps = split_steps(program)
    if not steps:
        return None
    out = []
    for op, args in steps:
        if op not in ALL_OPS:
            return None
        if op in TABLE_OPS:
            out.append(f"{op}({_norm_label(_table_label(args))}, none)")
            continue
        parts = step_args(op, args)
        if len(parts) != 2:
            return None
        canon = [_canonical_operand(a) for a in parts]
        if op in COMMUTATIVE_OPS:
            canon.sort()
        out.append(f"{op}({canon[0]}, {canon[1]})")
    return ", ".join(out)


def pa_match(predicted: Optional[str], gold: Optional[str]) -> bool:
    left = canonical_program(predicted)
    return left is not None and left == canonical_program(gold)


def outcome(ea: bool, pa: bool) -> str:
    if ea and pa:
        return "correct"
    if ea:
        return "lucky_guess"
    if pa:
        return "exec_mismatch"
    return "wrong_reasoning"


def score_prediction(
    predicted_program: Optional[str],
    gold_program: Optional[str],
    exe_ans,
    table: Optional[list] = None,
    tol: float = DEFAULT_EA_TOLERANCE,
) -> dict:
    """Execute and score one prediction; returns value, gold value, EA, PA, outcome."""
    pred_val = execute_program(predicted_program, table)
    gold_val = gold_value(exe_ans, gold_program, table)
    ea = ea_match(pred_val, gold_val, tol)
    pa = pa_match(predicted_program, gold_program) if gold_program else False
    return {
        "predicted_val": pred_val,
        "gold_val": gold_val,
        "ea": ea,
        "pa": pa,
        "outcome": outcome(ea, pa),
    }


# ---------------------------------------------------------------------------
# Plan family (program shape)
# ---------------------------------------------------------------------------

def _is_literal(arg: str) -> bool:
    return not arg.startswith("#") and parse_number(arg) is not None


def plan_family(program: Optional[str]) -> str:
    """
    Shape of a program. Language-agnostic, so it works on Vietnamese data.

    This dataset has no ``greater``/``exp``/``const_*`` in gold programs, so
    ACE's COMPARE family is dropped; growth is written either as
    ``subtract(new, old), divide(#0, old)`` or ``divide(new, old), subtract(#0, 1)``.
    """
    steps = split_steps(program)
    if not steps:
        return "NO_PROGRAM"
    ops = [op for op, _ in steps]
    if any(op in TABLE_OPS for op in ops):
        return "TABLE_AGG"
    n = len(ops)
    args = [step_args(op, a) for op, a in steps]
    if n == 1:
        return {"divide": "RATIO", "subtract": "DIFF", "add": "SUM", "multiply": "SCALE"}.get(ops[0], "OTHER")
    last_op, last_args = ops[-1], args[-1]
    if all(op == "add" for op in ops):
        return "SUM"
    if all(op == "add" for op in ops[:-1]) and last_op == "divide" and len(last_args) == 2:
        if last_args[0].startswith("#") and _is_literal(last_args[1]):
            return "AVERAGE"
        if last_args[1].startswith("#"):
            return "SHARE_OF_SUM"
    if n == 2:
        if ops == ["subtract", "divide"] and args[1][0] == "#0":
            return "PCT_CHANGE"
        if ops == ["divide", "subtract"] and args[1][0] == "#0" and parse_number(args[1][1]) == 1.0:
            return "PCT_CHANGE"
        if set(ops) <= {"multiply", "divide"}:
            return "RATIO_SCALED"
        return "OTHER"
    return "MULTI_STEP"


def steps_bucket(n_steps: int) -> str:
    return str(n_steps) if n_steps < 5 else "5+"


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _clean_candidate(text: str) -> Optional[str]:
    from src.model.helpers import clean_and_fix_program

    body = text.strip().strip("`").strip()
    body = re.sub(r"^\s*(program|chương trình|program syntax)\s*:\s*", "", body, flags=re.I)
    body = body.strip().strip('"').strip("'").rstrip(" .;,").strip()
    if not body or not _STEP_START.match(body):
        return None
    # Drop trailing prose after the last closing parenthesis.
    last = body.rfind(")")
    if last != -1:
        body = body[: last + 1]
    return clean_and_fix_program(body)


def extract_program(text: Optional[str]) -> Optional[str]:
    """
    Extract a DSL program from model output in any format used in this repo.

    Order: CoT JSON after </think> (the seed's format) -> any JSON
    "Program syntax" field -> last fenced block -> last "PROGRAM:" line ->
    last line that starts with a DSL operation.
    """
    if not text:
        return None
    from src.model.helpers import extract_answer

    found = extract_answer(text)
    if found:
        return found

    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in visible:
        # The chat template opened <think> itself, so only the closing tag is in the output:
        # the answer is what follows it, never a formula written while thinking.
        visible = visible.rsplit("</think>", 1)[1]
    if "<think>" in visible and "</think>" not in visible:
        # Unclosed think block (truncated): only look after it if anything follows.
        visible = visible.split("<think>", 1)[0]

    for m in reversed(list(re.finditer(r'"Program syntax"\s*:\s*"((?:[^"\\]|\\.)*)"', visible))):
        try:
            candidate = json.loads(f'"{m.group(1)}"')
        except json.JSONDecodeError:
            candidate = m.group(1)
        cleaned = _clean_candidate(candidate)
        if cleaned:
            return cleaned

    for block in reversed(re.findall(r"```[a-zA-Z]*\s*(.*?)```", visible, flags=re.S)):
        body = " ".join(re.split(r"program\s*:", block, flags=re.I)[-1].split())
        cleaned = _clean_candidate(body)
        if cleaned:
            return cleaned

    for m in reversed(list(re.finditer(r"PROGRAM\s*:\s*(.+)", visible, flags=re.I))):
        cleaned = _clean_candidate(m.group(1))
        if cleaned:
            return cleaned

    for line in reversed(visible.splitlines()):
        cleaned = _clean_candidate(line)
        if cleaned:
            return cleaned
    return None


# ---------------------------------------------------------------------------
# Gold check (rollout step 1)
# ---------------------------------------------------------------------------

def check_gold(rows: Iterable[dict], tol: float = DEFAULT_EA_TOLERANCE) -> dict:
    """
    Check that gold programs reproduce `exe_ans`.

    `rows` are flattened examples from `src.data` (keys: id, answer, exe_ans, table).
    """
    total = reproduced = exec_fail = 0
    mismatches: list[dict] = []
    families: dict[str, int] = {}
    for row in rows:
        program = row.get("answer") or ""
        exe_ans = row.get("exe_ans")
        if not program or exe_ans in (None, ""):
            continue
        total += 1
        families[plan_family(program)] = families.get(plan_family(program), 0) + 1
        value = execute_program(program, row.get("table") or [])
        if value is None:
            exec_fail += 1
            mismatches.append({"id": row.get("id"), "program": program, "exe_ans": exe_ans, "value": None})
            continue
        if ea_match(value, gold_value(exe_ans, None), tol):
            reproduced += 1
        else:
            mismatches.append({"id": row.get("id"), "program": program, "exe_ans": exe_ans, "value": value})
    return {
        "total": total,
        "reproduced": reproduced,
        "exec_fail": exec_fail,
        "mismatch": total - reproduced,
        "plan_families": dict(sorted(families.items(), key=lambda kv: -kv[1])),
        "mismatches": mismatches,
    }


__all__ = [
    "ALL_OPS",
    "BINARY_OPS",
    "DEFAULT_EA_TOLERANCE",
    "OUTCOMES",
    "PLAN_FAMILIES",
    "TABLE_OPS",
    "canonical_program",
    "check_gold",
    "count_ops",
    "ea_match",
    "execute_program",
    "extract_program",
    "gold_value",
    "op_sequence",
    "outcome",
    "pa_match",
    "parse_number",
    "plan_family",
    "score_prediction",
    "split_steps",
    "step_args",
    "steps_bucket",
]
