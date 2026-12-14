"""Unit tests for the unified evaluator (src/evaluator/metrics.py)."""

import pytest

from src.evaluator.helpers import cell_numbers
from src.evaluator.main import evaluate_program
from src.evaluator.metrics import (
    canonical_program,
    count_ops,
    ea_match,
    execute_program,
    extract_program,
    outcome,
    pa_match,
    plan_family,
    score_prediction,
    split_steps,
)


def test_percent_literals_follow_finqa_convention():
    assert evaluate_program("multiply(16000, 20%)", []) == pytest.approx(3200.0)
    assert evaluate_program("subtract(14.6%, 13.0%)", []) == pytest.approx(0.016)


def test_table_cells_parenthesised_and_annotated():
    assert cell_numbers("(79)") == [-79.0]
    assert cell_numbers("$ -1046 ( 1046 )") == [-1046.0]
    assert cell_numbers("20.5%") == [pytest.approx(0.205)]
    assert cell_numbers("1,234") == [1234.0]
    table = [["", "2019", "2020"], ["Giảm: thuế", "(79)", "(112)"]]
    assert evaluate_program("table_max(Giảm: thuế, none)", table) == -79.0


def test_split_steps_keeps_parentheses_inside_labels():
    steps = split_steps("table_average(OPMargin(%), none), divide(#0, 2)")
    assert steps == [("table_average", "OPMargin(%), none"), ("divide", "#0, 2")]
    assert count_ops("subtract(108.50, 100), divide(#0, 100)") == 2


def test_canonical_and_pa():
    assert canonical_program("Subtract(108.50, 100),  divide(#0, 100)") == "subtract(108.5, 100.0), divide(#0, 100.0)"
    assert pa_match("divide(911.3,2217.6)", "divide(911.30, 2217.6)")
    assert pa_match("divide(#0, const_100)".replace("#0", "5"), "divide(5, 100)")
    assert not pa_match("divide(2217.6, 911.3)", "divide(911.3, 2217.6)")
    assert not pa_match(None, "add(1, 2)")
    assert pa_match("table_max( Lãi  ròng , none)", "table_max(lãi ròng, none)")


def test_pa_matches_vinumqa_strict_rules():
    # add / multiply are commutative; subtract / divide are not
    assert pa_match("add(2, 1)", "add(1, 2)")
    assert pa_match("multiply(#0, 1.15)", "multiply(1.15, #0)")
    assert not pa_match("subtract(2, 1)", "subtract(1, 2)")
    # a percent literal is its decimal, as the executor reads it
    assert pa_match("add(1, 15%), divide(5310, #0)", "add(1, 0.15), divide(5310, #0)")
    assert execute_program("add(1, 15%), divide(5310, #0)") == pytest.approx(5310 / 1.15)
    assert not pa_match("add(1, 15), divide(5310, #0)", "add(1, 15%), divide(5310, #0)")


def test_execute_handles_constants_and_failures():
    assert execute_program("divide(50, const_100)") == pytest.approx(0.5)
    assert execute_program("divide(1, 0)") is None
    assert execute_program("") is None
    assert execute_program("foo(1, 2)") is None


def test_ea_and_outcomes():
    assert ea_match(0.08500001, 0.085)
    assert not ea_match(0.0852, 0.085)
    assert not ea_match(None, 0.085)
    assert outcome(True, True) == "correct"
    assert outcome(True, False) == "lucky_guess"
    assert outcome(False, True) == "exec_mismatch"
    assert outcome(False, False) == "wrong_reasoning"
    s = score_prediction("divide(10, 4)", "divide(10, 4)", "2.5")
    assert s["ea"] and s["pa"] and s["outcome"] == "correct"
    s = score_prediction("add(1, 1.5)", "divide(10, 4)", "2.5")
    assert s["outcome"] == "lucky_guess"


@pytest.mark.parametrize(
    "program,family",
    [
        ("divide(911.3, 2217.6)", "RATIO"),
        ("subtract(500, 450), divide(#0, 450)", "PCT_CHANGE"),
        ("divide(74, 64), subtract(#0, 1)", "PCT_CHANGE"),
        ("subtract(5829, 5735)", "DIFF"),
        ("add(6851, 9091), add(#0, 14606)", "SUM"),
        ("add(29, 24), add(#0, 21), divide(#1, 3)", "AVERAGE"),
        ("add(1, 2), add(#0, 3), divide(2, #1)", "SHARE_OF_SUM"),
        ("multiply(11228, 1.03)", "SCALE"),
        ("multiply(2200000, 2.2), divide(#0, 1000000)", "RATIO_SCALED"),
        ("table_max(Lãi ròng, none)", "TABLE_AGG"),
        ("subtract(1, 2), subtract(3, 4), divide(#0, #1)", "MULTI_STEP"),
        ("", "NO_PROGRAM"),
    ],
)
def test_plan_family(program, family):
    assert plan_family(program) == family


def test_extract_program_formats():
    cot = '<think>a</think>\n{"Reasoning": "x", "Program syntax": "subtract(7758, 7523), divide(#0, 7523)", "Numerical result": "0.03"}'
    assert extract_program(cot) == "subtract(7758, 7523), divide(#0, 7523)"
    assert extract_program("PROGRAM: divide(5, 10)") == "divide(5, 10)"
    assert extract_program("PROGRAM: invalid") is None
    assert extract_program("```plaintext\nprogram: add(1, 2),\nadd(#0, 3)\n```") == "add(1, 2), add(#0, 3)"
    assert extract_program("Kết quả là\nsubtract(3, 1).") == "subtract(3, 1)"
    assert extract_program("no program here") is None


def test_quoted_row_labels_execute_and_match():
    from src.evaluator.metrics import canonical_program, execute_program, pa_match

    table = [["", "2015", "2016"], ["quyết toán", "-10", "-12"]]
    assert execute_program('table_average("quyết toán", none)', table) == pytest.approx(-11.0)
    assert execute_program("table_sum(“quyết toán”, none)", table) == pytest.approx(-22.0)
    assert canonical_program('table_average("quyết toán", none)') == canonical_program("table_average(quyết toán, none)")
    assert pa_match("table_average('Quyết toán', none)", "table_average(quyết toán, none)")


def test_evoace_prompt_has_no_invalid_escape():
    from src.executor.prompts import build_messages, build_prompt, output_rule
    from src.strategy.helpers import make_ace_scaffold_vi

    msgs = build_messages(make_ace_scaffold_vi(), "Bối cảnh", "Câu hỏi?")
    assert "invalid" not in msgs[-1]["content"]
    assert "invalid" in output_rule("none")  # the plain harness prompt is unchanged
