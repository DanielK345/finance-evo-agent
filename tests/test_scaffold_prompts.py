"""Scaffold serialisation and the EvoACE message layout."""

from src.executor.prompts import PROMOTED_HEADER, RECALL_QUESTION, build_messages, build_system_message
from src.strategy.helpers import make_ace_scaffold_vi, make_seed_strategy
from src.strategy.models import CoTFormat, RetrievalConfig, Strategy


def test_old_strategy_json_still_loads():
    d = make_seed_strategy().to_dict()
    d.pop("promoted_rules")
    d["retrieval_config"] = {"enabled": False, "top_k": 3, "similarity_threshold": 0.75}
    s = Strategy.from_dict(d)
    assert s.promoted_rules == [] and s.retrieval_config.max_bullets == 7


def test_round_trip_keeps_promoted_rules():
    s = make_ace_scaffold_vi()
    s.promoted_rules = ["Khi tính tăng trưởng, dùng subtract(mới, cũ), divide(#0, cũ)."]
    s2 = Strategy.from_json(s.to_json())
    assert s2.promoted_rules == s.promoted_rules
    assert s2.cot_format == CoTFormat.NONE and s2.retrieval_config.enabled
    assert RetrievalConfig.from_dict({"enabled": True, "unknown": 1}).enabled


def test_messages_layout_without_and_with_bullets():
    s = make_ace_scaffold_vi()
    plain = build_messages(s, "Bối cảnh X", "Câu hỏi Y")
    assert [m["role"] for m in plain] == ["system", "user"]
    assert "PROGRAM:" in plain[-1]["content"] and "Câu hỏi: Câu hỏi Y" in plain[-1]["content"]
    with_b = build_messages(s, "P", "Q", bullets=["[pg-00001] Khi a, dùng add(x, y), divide(#0, 2)."])
    assert [m["role"] for m in with_b] == ["system", "user", "assistant", "user"]
    assert with_b[1]["content"] == RECALL_QUESTION and "[pg-00001]" in with_b[2]["content"]
    # The system message is identical with or without bullets (shared prefix).
    assert plain[0] == with_b[0]


def test_promoted_rules_and_train_examples():
    s = make_ace_scaffold_vi()
    assert PROMOTED_HEADER not in build_system_message(s)
    s.promoted_rules = ["Khi X, dùng add(a, b), divide(#0, 2)."]
    assert PROMOTED_HEADER in build_system_message(s)
    msgs = build_messages(s, "P", "Q", train_examples=[("Q1", "add(1, 2)")])
    assert "Chương trình: add(1, 2)" in msgs[-1]["content"]
