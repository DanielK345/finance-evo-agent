"""
ace/diagnosis.py — Rule-based diagnosis of an EA failure (first match wins).

Uses the gold program, so it runs only inside the inner loop on train.
"""

from __future__ import annotations

from typing import Optional

from src.evaluator.metrics import TABLE_OPS, count_ops, op_sequence, pa_match

DIAGNOSES = (
    "no_program",
    "exec_fail",
    "exec_mismatch",
    "sign_error",
    "magnitude_error",
    "missed_step",
    "extra_step",
    "wrong_aggregate",
    "wrong_direct_value",
    "wrong_operation",
    "wrong_value",
)

# Playbook section for each diagnosis (ACE: section chosen by error type).
SECTION_BY_DIAGNOSIS = {
    "no_program": "pg",
    "exec_fail": "ns",
    "exec_mismatch": "ns",
    "sign_error": "ns",
    "magnitude_error": "ns",
    "missed_step": "pg",
    "extra_step": "pg",
    "wrong_aggregate": "tr",
    "wrong_direct_value": "tr",
    "wrong_operation": "pg",
    "wrong_value": "ce",
}

# Section for the reflector's own error_type label, when it gives one.
SECTION_BY_ERROR_TYPE = {
    "unit_mismatch": "ns",
    "magnitude_error": "ns",
    "sign_error": "ns",
    "exec_mismatch": "ns",
    "exec_fail": "ns",
    "wrong_number": "tr",
    "wrong_row_col": "tr",
    "wrong_value": "tr",
    "wrong_direct_value": "tr",
    "wrong_aggregate": "tr",
    "wrong_operation": "pg",
    "wrong_formula": "pg",
    "missing_step": "pg",
    "missed_step": "pg",
    "extra_step": "pg",
    "no_program": "pg",
    "wrong_reasoning": "ce",
    "context": "ct",
}


def _uses_table(program: Optional[str]) -> bool:
    return any(op in TABLE_OPS for op in op_sequence(program))


def diagnose(
    predicted_program: Optional[str],
    predicted_val: Optional[float],
    gold_program: str,
    gold_val: Optional[float],
) -> str:
    if not predicted_program:
        return "no_program"
    if predicted_val is None:
        return "exec_fail"
    if pa_match(predicted_program, gold_program):
        return "exec_mismatch"
    if gold_val is not None and gold_val != 0 and predicted_val != 0:
        if (predicted_val > 0) != (gold_val > 0) and abs(abs(predicted_val) - abs(gold_val)) <= 0.01 * abs(gold_val):
            return "sign_error"
        ratio = abs(predicted_val / gold_val)
        for k in range(1, 7):
            for target in (10.0**k, 10.0**-k):
                if abs(ratio - target) <= 0.05 * target:
                    return "magnitude_error"
    n_pred, n_gold = count_ops(predicted_program), count_ops(gold_program)
    if n_pred < n_gold:
        return "missed_step"
    if n_pred > n_gold:
        return "extra_step"
    if _uses_table(predicted_program) != _uses_table(gold_program):
        return "wrong_aggregate"
    if op_sequence(predicted_program) == op_sequence(gold_program):
        return "wrong_direct_value"
    if n_pred == n_gold:
        return "wrong_operation"
    return "wrong_value"
