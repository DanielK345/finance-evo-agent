"""
ace/gate.py — Static quality gate for candidate rules (curator stage S2, also
used inside Verify-Iterate).

Ported to FinQA-VN (doc 4.4): rules are written in Vietnamese, constants are
plain literals (no const_*), small literals (1-12, 100, 1000, ...) are
allowed as constants and denominators, the bad pattern is multiply(#N, 100),
and leakage covers Vietnamese company forms and 3-letter tickers.

Each check returns (ok, reason); `quality_gate` returns the first failure.
"""

from __future__ import annotations

import re
from typing import Optional

from .playbook import Playbook
from .text import normalize, rule_ops, word_jaccard

ALLOWED_CONSTANTS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 100, 1000, 10000, 100000, 1000000, 1000000000}

FIN_KEYWORDS = (
    "tăng trưởng", "tỷ lệ", "tỷ trọng", "phần trăm", "trung bình", "bình quân", "tổng", "chênh lệch",
    "doanh thu", "lợi nhuận", "chi phí", "giá trị", "mẫu số", "tử số", "kỳ gốc", "kỳ trước", "năm",
    "bảng", "hàng", "cột", "đơn vị", "triệu", "tỷ đồng", "nghìn", "thay đổi", "biến động", "cao nhất",
    "thấp nhất", "lớn nhất", "nhỏ nhất", "chiếm", "dự phóng", "dự kiến", "lãi", "nợ", "vốn", "tài sản",
    "cổ phiếu", "biên", "số liệu", "giảm", "tăng", "phần", "kỳ", "growth", "ratio", "percent", "total",
    "average", "change", "revenue", "income", "value",
)
DSL_OPS = ("add", "subtract", "multiply", "divide", "table_max", "table_min", "table_sum", "table_average")

FILLERS = (
    "xác định các giá trị liên quan", "xác định giá trị liên quan", "suy ra kết quả", "đáp án là",
    "câu trả lời là", "giá trị cụ thể", "identify the relevant values", "derive the result",
    "the answer is", "specific value", "avoid the",
)

# Whole-word company forms. "Công ty / Tập đoàn / Ngân hàng" count only when a
# capitalised proper name follows ("Công ty PVT"); the generic noun is fine.
_COMPANY_ALWAYS = re.compile(r"(?<!\w)(ctcp|corp|corporation|inc|llc|ltd|plc|holdings|jsc)(?!\w)", re.I)
_COMPANY_NAMED = re.compile(r"(?<!\w)(công ty|tập đoàn|ngân hàng|tổng công ty)\s+[A-ZĐ][\w&.-]*")
_TICKER = re.compile(r"(?<![\w#])[A-Z]{3}(?![\w])")
ACRONYM_ALLOW = {
    "EPS", "ROE", "ROA", "ROS", "VND", "USD", "EUR", "NIM", "NPL", "CAR", "LDR", "CIR", "FCF", "CFO",
    "OCF", "GDP", "CPI", "DSL", "TTM", "YOY", "QOQ", "DPS", "IPO", "ETF", "VAT", "CIT", "PIT", "FDI",
    "CEO", "LTM", "YTD", "NAV", "AUM", "SGA", "EBT", "BVS", "OPM", "GPM", "NPM", "COGS", "CAGR",
}
_NUMBER = re.compile(r"(?<![#\w.])(\d+(?:[.,]\d+)*)(?!\w)")
_YEAR = re.compile(r"(?<!\d)(19|20)\d{2}(?!\d)")
_CONST = re.compile(r"\bconst_\w+", re.I)
_NESTED = re.compile(r"\b(" + "|".join(DSL_OPS) + r")\s*\([^()]*\b(" + "|".join(DSL_OPS) + r")\s*\(", re.I)
_PLACEHOLDER = re.compile(r"^[^\W\d_][\w ]*$", re.UNICODE)

_PCT_CHANGE_TRIGGER = re.compile(r"tăng trưởng|thay đổi phần trăm|tốc độ (tăng|thay đổi)|phần trăm thay đổi|tăng bao nhiêu phần trăm|growth|percentage change", re.I)
_SHARE_TRIGGER = re.compile(r"tỷ trọng|chiếm|phần trăm (của|trong) tổng|share of", re.I)
_AVERAGE_TRIGGER = re.compile(r"trung bình|bình quân|average", re.I)

_NEW_ROLE = re.compile(r"mới|new|sau|hiện tại|cuối|kỳ này|năm sau|y2|current", re.I)
_OLD_ROLE = re.compile(r"cũ|old|gốc|trước|đầu|base|y1|previous|prior", re.I)
_PART_ROLE = re.compile(r"phần|part|bộ phận|mảng|thành phần", re.I)
_TOTAL_ROLE = re.compile(r"tổng|total", re.I)


def _literal(arg: str) -> Optional[float]:
    t = arg.strip().replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def check_length(rule: str, cfg) -> tuple[bool, str]:
    if not (cfg.min_chars <= len(rule) <= cfg.max_chars):
        return False, f"length {len(rule)} outside {cfg.min_chars}-{cfg.max_chars} chars"
    if len(rule.split()) < cfg.min_words:
        return False, f"fewer than {cfg.min_words} words"
    return True, ""


def check_vagueness(rule: str) -> tuple[bool, str]:
    low = normalize(rule)
    if not any(k in low for k in FIN_KEYWORDS) and not any(op + "(" in low.replace(" (", "(") for op in DSL_OPS):
        return False, "no financial or DSL keyword"
    for f in FILLERS:
        if f in low:
            return False, f"filler phrase: {f!r}"
    return True, ""


def check_leakage(rule: str) -> tuple[bool, str]:
    if _YEAR.search(rule):
        return False, "contains a year"
    for m in _NUMBER.finditer(rule):
        token = m.group(1)
        if "." in token or ("," in token and not token.replace(",", "").isdigit()):
            return False, f"contains a specific decimal number {token}"
        value = _literal(token)
        if value is None:
            continue
        if value not in ALLOWED_CONSTANTS and value >= 100:
            return False, f"contains a specific number {token}"
    if _COMPANY_ALWAYS.search(rule):
        return False, "contains a company suffix"
    if _COMPANY_NAMED.search(rule):
        return False, "names a company"
    for m in _TICKER.finditer(rule):
        if m.group(0) not in ACRONYM_ALLOW:
            return False, f"contains a ticker-like token {m.group(0)}"
    return True, ""


def check_dsl(rule: str) -> tuple[bool, str]:
    ops = rule_ops(rule)
    if len(ops) < 2:
        return False, "fewer than 2 DSL operations with parentheses"
    if _NESTED.search(rule):
        return False, "nested DSL operations"
    if _CONST.search(rule):
        return False, "uses const_* (this dataset writes constants as plain numbers)"
    for i, (op, args) in enumerate(ops):
        for a in args:
            if a.startswith("#"):
                try:
                    ref = int(a[1:])
                except ValueError:
                    return False, f"bad step reference {a}"
                if ref >= i:
                    return False, f"#{ref} used at step {i} refers to a later step"
        if op.startswith("table_") and (len(args) != 2 or args[1].lower() != "none"):
            return False, f"{op} must take (row_label, none)"
        if not op.startswith("table_") and len(args) != 2:
            return False, f"{op} must take two arguments"
    return True, ""


def check_bad_patterns(rule: str) -> tuple[bool, str]:
    ops = rule_ops(rule)
    for op, args in ops:
        if op == "multiply" and any(_literal(a) == 100 for a in args):
            return False, "multiplies by 100 (answers are decimal ratios)"
    for i, (op, args) in enumerate(ops):
        if op == "add" and len(args) == 2:
            n = _literal(args[1])
            if n is not None and 2 <= n <= 12:
                for op2, args2 in ops[i + 1 :]:
                    if op2 == "divide" and len(args2) == 2 and args2[0].startswith("#") and _literal(args2[1]) == n:
                        return False, "padded average add(x, N), divide(#k, N)"
    return True, ""


def check_denominator(rule: str) -> tuple[bool, str]:
    for op, args in rule_ops(rule):
        if op != "divide" or len(args) != 2:
            continue
        d = args[1].strip()
        if d.startswith("#"):
            continue
        lit = _literal(d)
        if lit is not None:
            if lit in ALLOWED_CONSTANTS:
                continue
            return False, f"divide denominator {d} is a specific number"
        if _PLACEHOLDER.match(d):
            continue
        return False, f"divide denominator {d!r} is not #N, a constant or a named role"
    return True, ""


def _bind(arg: str, roles: dict[str, float]) -> Optional[float]:
    if arg.startswith("#"):
        return None
    lit = _literal(arg)
    if lit is not None:
        return lit
    for pattern, value in roles.items():
        if re.search(pattern, arg, re.I):
            return value
    return None


def _run(ops: list[tuple[str, list[str]]], roles: dict[str, float]) -> Optional[float]:
    results: list[float] = []
    for op, args in ops:
        vals = []
        for a in args:
            if a.startswith("#"):
                try:
                    vals.append(results[int(a[1:])])
                except (ValueError, IndexError):
                    return None
            else:
                v = _bind(a, roles)
                if v is None:
                    return None
                vals.append(v)
        if len(vals) != 2:
            return None
        a, b = vals
        try:
            results.append({"add": a + b, "subtract": a - b, "multiply": a * b, "divide": a / b}[op])
        except (KeyError, ZeroDivisionError):
            return None
    return results[-1] if results else None


def check_synthetic(rule: str, tol: float = 0.05) -> tuple[bool, str]:
    """Bind named operands of known families to small values, execute, compare (relative tolerance)."""
    ops = [(op, a) for op, a in rule_ops(rule) if not op.startswith("table_")]
    if not ops:
        return True, ""
    trig = rule.split(",")[0] if "," in rule else rule
    if _PCT_CHANGE_TRIGGER.search(trig):
        roles = {_NEW_ROLE.pattern: 120.0, _OLD_ROLE.pattern: 100.0}
        got = _run(ops, roles)
        if got is not None and abs(got - 0.2) > tol * 0.2:
            return False, f"percent-change rule gives {got:.3f} on new=120, old=100 (expected 0.200)"
    elif _SHARE_TRIGGER.search(trig) and not ops[-1][1][-1].startswith("#"):
        # Only when the total is a named operand; "add parts, divide(part, #k)" builds its own total.
        roles = {_TOTAL_ROLE.pattern: 100.0, _PART_ROLE.pattern: 25.0}
        got = _run(ops, roles)
        if got is not None and abs(got - 0.25) > tol * 0.25:
            return False, f"share rule gives {got:.3f} on part=25, total=100 (expected 0.250)"
    elif _AVERAGE_TRIGGER.search(trig):
        last_op, last_args = ops[-1]
        if last_op == "divide" and last_args[0].startswith("#"):
            n = _literal(last_args[1])
            operands = {a for op, args in ops[:-1] if op == "add" for a in args if not a.startswith("#")}
            if n is not None and operands and len(operands) != int(n):
                return False, f"average divides by {int(n)} but sums {len(operands)} values"
    return True, ""


def _signature(rule: str) -> tuple:
    return tuple((op, tuple(normalize(a) for a in args)) for op, args in rule_ops(rule))


def check_duplicate(rule: str, playbook: Optional[Playbook], overlap: float) -> tuple[bool, str]:
    if playbook is None:
        return True, ""
    sig = _signature(rule)
    for b in playbook:
        if sig and sig == _signature(b.text):
            return False, f"same operations and operand roles as {b.id}"
        if word_jaccard(rule, b.text) >= overlap:
            return False, f"word overlap with {b.id} >= {overlap}"
    return True, ""


def quality_gate(rule: str, playbook: Optional[Playbook], cfg) -> tuple[bool, str, str]:
    """Returns (ok, check_name, reason)."""
    rule = (rule or "").strip()
    checks = [
        ("length", lambda: check_length(rule, cfg)),
        ("vagueness", lambda: check_vagueness(rule)),
        ("leakage", lambda: check_leakage(rule)),
        ("dsl", lambda: check_dsl(rule)),
        ("bad_pattern", lambda: check_bad_patterns(rule)),
        ("denominator", lambda: check_denominator(rule)),
        ("synthetic", lambda: check_synthetic(rule, cfg.synthetic_tolerance)),
        ("duplicate", lambda: check_duplicate(rule, playbook, cfg.duplicate_overlap)),
    ]
    for name, fn in checks:
        ok, reason = fn()
        if not ok:
            return False, name, reason
    return True, "", ""
