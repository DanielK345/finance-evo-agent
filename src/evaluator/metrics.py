"""
The FinQA DSL: execute a program, score it (EA, PA), and pull it out of model text.

PA follows ViNumQA's strict rules: add/multiply are commutative and a percent
literal equals its decimal. EA is an absolute tolerance of 1e-4.
"""

from __future__ import annotations

import math
import re
from typing import Optional

EA_TOLERANCE = 1e-4
TABLE_OPS = ("table_max", "table_min", "table_sum", "table_average")
ALL_OPS = ("add", "subtract", "multiply", "divide", "exp", "greater") + TABLE_OPS
COMMUTATIVE = ("add", "multiply")
_QUOTES = "\"'`“”‘’"
_STEP_START = re.compile(r"^\s*(add|subtract|multiply|divide|exp|greater|table_(?:max|min|sum|average))\s*\(", re.I)
_OP_CALL = re.compile(r"\b(add|subtract|multiply|divide|exp|greater|table_(?:max|min|sum|average))\s*\(", re.I)
_CONST = re.compile(r"\bconst_(m1|\d+)\b", re.I)
_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?$", re.I)
# "$ -1046 ( 1046 )": the number followed by its magnitude in parentheses.
_ANNOTATED = re.compile(r"^\s*\$?\s*([-+]?)\s*\$?\s*(\d[\d,]*\.?\d*|\.\d+)\s*%?\s*\(\s*[\d,]*\.?\d+\s*%?\s*\)\s*%?\s*$")
# "(79)" or "$ (1,234)": accounting negative.
_PAREN_NEGATIVE = re.compile(r"^\s*\$?\s*\(\s*\$?\s*(\d[\d,]*\.?\d*|\.\d+)\s*%?\s*\)\s*%?\s*$")


# -- parsing -----------------------------------------------------------------------

def split_steps(program: Optional[str]) -> list[tuple[str, str]]:
    """(op, raw argument string) pairs; parentheses inside row labels stay with the argument."""
    steps, op, args, depth = [], "", "", 0
    for ch in program or "":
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
        elif ch == ")":
            depth -= 1
            if depth == 0:
                steps.append((op.strip().lower(), args.strip()))
                op, args = "", ""
                continue
        args += ch
    return steps


def count_ops(program: Optional[str]) -> int:
    return len(split_steps(program))


def _strip_quotes(label: str) -> str:
    label = label.strip()
    while len(label) >= 2 and label[0] in _QUOTES and label[-1] in _QUOTES:
        label = label[1:-1].strip()
    return label


def _table_label(args: str) -> str:
    label, _, tail = args.rpartition(",")
    return _strip_quotes(label if tail.strip().lower() == "none" and label else args)


def _literal(arg: str) -> float:
    """'1,234' -> 1234.0, '20%' -> 0.2 (the convention of exe_ans), 'const_100' -> 100.0."""
    m = _CONST.fullmatch(arg.strip())
    if m:
        return -1.0 if m.group(1).lower() == "m1" else float(m.group(1))
    text = arg.strip().replace(",", "").replace("$", "")
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    if not _NUMBER.match(text):
        raise ValueError(f"not a number: {arg!r}")
    return float(text) / 100.0 if percent else float(text)


def cell_numbers(text) -> list[float]:
    text = str(text)
    scale = 0.01 if "%" in text else 1.0
    m = _ANNOTATED.match(text)
    if m:
        value = float(m.group(2).replace(",", ""))
        return [(-value if m.group(1) == "-" else value) * scale]
    m = _PAREN_NEGATIVE.match(text)
    if m:
        return [-float(m.group(1).replace(",", "")) * scale]
    return [float(n) * scale for n in re.findall(r"[-+]?\d*\.?\d+", text.replace(",", ""))]


# -- execution ----------------------------------------------------------------------

def _table_numbers(table: list, label: str) -> list[float]:
    want = label.lower()
    for row in table or []:
        if row and want and want in str(row[0]).lower():
            return [n for cell in row[1:] for n in cell_numbers(cell)]
    return []


def execute(program: Optional[str], table: Optional[list] = None) -> Optional[float]:
    """Value of a program, or None when it cannot run."""
    results: list[float] = []
    try:
        for op, args in split_steps(program):
            if op in TABLE_OPS:
                nums = _table_numbers(table, _table_label(args))
                if not nums:
                    return None
                fn = {"table_max": max, "table_min": min, "table_sum": sum,
                      "table_average": lambda v: sum(v) / len(v)}[op]
                results.append(fn(nums))
                continue
            values = []
            for a in (x.strip() for x in args.split(",")):
                if a.startswith("#"):
                    i = int(a[1:])
                    if i >= len(results):
                        return None
                    values.append(results[i])
                else:
                    values.append(_literal(a))
            a, b = values
            if op == "add":
                results.append(a + b)
            elif op == "subtract":
                results.append(a - b)
            elif op == "multiply":
                results.append(a * b)
            elif op == "divide":
                results.append(a / b)
            elif op == "exp":
                results.append(a ** b)
            elif op == "greater":                    # FinQA: "yes" / "no", scored as 1.0 / 0.0
                results.append(1.0 if a > b else 0.0)
            else:
                return None
        if not results:
            return None
        value = float(results[-1])
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, IndexError):
        return None
    return value if math.isfinite(value) else None


# -- scoring ---------------------------------------------------------------------------

def gold_value(exe_ans, program: str = "", table: Optional[list] = None) -> Optional[float]:
    if str(exe_ans).strip().lower() in ("yes", "no"):
        return 1.0 if str(exe_ans).strip().lower() == "yes" else 0.0
    if exe_ans not in (None, ""):
        try:
            return float(str(exe_ans).replace(",", ""))
        except ValueError:
            pass
    return execute(program, table)


def ea_match(value: Optional[float], gold: Optional[float]) -> bool:
    return value is not None and gold is not None and abs(value - gold) <= EA_TOLERANCE


def canonical(program: Optional[str]) -> Optional[str]:
    out = []
    for op, args in split_steps(program):
        if op not in ALL_OPS:
            return None
        if op in TABLE_OPS:
            out.append(f"{op}({' '.join(_table_label(args).lower().split())})")
            continue
        parts = [a.strip() for a in args.split(",")]
        if len(parts) != 2:
            return None
        canon = []
        for a in parts:
            if a.startswith("#"):
                canon.append(a.replace(" ", ""))
            else:
                try:
                    canon.append(repr(_literal(a)))
                except ValueError:
                    canon.append(a.lower())
        if op in COMMUTATIVE:
            canon.sort()
        out.append(f"{op}({canon[0]},{canon[1]})")
    return ",".join(out) or None


def pa_match(predicted: Optional[str], gold: Optional[str]) -> bool:
    left = canonical(predicted)
    return left is not None and left == canonical(gold)


# -- extraction from model output -------------------------------------------------------------

def _tidy(text: str) -> Optional[str]:
    body = text.strip().strip("`").strip()
    body = re.sub(r"^\s*program\s*:\s*", "", body, flags=re.I)
    body = re.split(r"\banswer\s*:", body, flags=re.I)[0].strip().strip('"').strip("'").rstrip(" .;,")
    if not body or not _STEP_START.match(body) or ")" not in body:
        return None
    body = body[: body.rfind(")") + 1]
    # A bare '#' means "the previous step".
    steps = 0
    out = []
    for i, ch in enumerate(body):
        steps += ch == ")"
        out.append(ch)
        if ch == "#" and not body[i + 1: i + 2].isdigit():
            out.append(str(max(0, steps - 1)))
    return "".join(out)


def extract_program(text: Optional[str]) -> Optional[str]:
    """Last ```fenced``` block, else last 'program:' line, else last line starting with an operation."""
    if not text:
        return None
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in visible:              # the template opened <think>: the answer follows the closing tag
        visible = visible.rsplit("</think>", 1)[1]
    visible = visible.split("<think>", 1)[0]
    for block in reversed(re.findall(r"```[a-zA-Z]*\s*(.*?)```", visible, flags=re.S)):
        body = re.split(r"program\s*:", block, flags=re.I)[-1]
        program = _tidy(" ".join(re.split(r"\banswer\s*:", body, flags=re.I)[0].split()))
        if program:
            return program
    for m in reversed(list(re.finditer(r"program\s*:\s*(.+)", visible, flags=re.I))):
        program = _tidy(m.group(1))
        if program:
            return program
    for line in reversed(visible.splitlines()):
        program = _tidy(line)
        if program:
            return program
    return None


def why_rejected(program: Optional[str]) -> str:
    """Kind of failure of a program that does not run: no_program | nested | reference | table | other."""
    if not program:
        return "no_program"
    steps = split_steps(program)
    for i, (_, args) in enumerate(steps):
        if _OP_CALL.search(args):
            return "nested"
        if any(int(n) >= i for n in re.findall(r"#(\d+)", args)):
            return "reference"
    return "table" if any(op in TABLE_OPS for op, _ in steps) else "other"
