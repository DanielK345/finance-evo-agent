"""Generator reasoning modes: none (one PROGRAM: line), brief (analysis, no thinking), think."""

import json

import pytest

from src.ace.config import load_config
from src.ace.fake import FakeModel
from src.ace.retrieval import BulletRetriever, HashingEmbedder
from src.ace.runner import GenCache, Item, Runner
from src.evaluator.metrics import extract_program
from src.executor.prompts import build_messages, reasoning_rule
from src.model.main import GenerationResult
from src.strategy.helpers import make_ace_scaffold_vi


def _items():
    return [
        Item(qid="q1", question="Doanh thu tăng trưởng bao nhiêu phần trăm?", context="2018: 450; 2019: 500",
             table=[], gold_program="subtract(500, 450), divide(#0, 450)", gold_val=50 / 450, n_steps=2),
        Item(qid="q2", question="Mảng A chiếm bao nhiêu phần trăm tổng?", context="A 1, tổng 4", table=[],
             gold_program="divide(1, 4)", gold_val=0.25, n_steps=1),
    ]


def _runner(model, reasoning, cache=None, **kw):
    return Runner(model, make_ace_scaffold_vi(), BulletRetriever(HashingEmbedder()), cache=cache,
                  reasoning=reasoning, max_new_tokens=256, max_new_tokens_brief=1024, max_new_tokens_cot=4096, **kw)


def test_output_rules_per_mode():
    assert "PROGRAM:" in reasoning_rule("none") and "```plaintext" not in reasoning_rule("none")
    for mode in ("brief", "think"):
        rule = reasoning_rule(mode)
        assert "```plaintext" in rule and "program:" in rule and "answer:" in rule
    assert "ngắn gọn" in reasoning_rule("brief")
    with pytest.raises(ValueError):
        reasoning_rule("long")
    msgs = build_messages(make_ace_scaffold_vi(), "Bối cảnh", "Câu hỏi?", reasoning="brief")
    assert msgs[-1]["content"].endswith(reasoning_rule("brief"))


def test_modes_set_cap_thinking_and_cache_key(tmp_path):
    items = _items()
    model = FakeModel({it.question: it.gold_program for it in items}, base_skill=1.0)
    cache = GenCache(tmp_path / "c.jsonl")
    caps = {}
    for mode in ("none", "brief", "think"):
        r = _runner(model, mode, cache)
        caps[mode] = (r.token_cap, r.cot)
        preds = r.evaluate(items, None)
        assert all(p.ea and p.pa for p in preds), mode
        assert not any(p.cached for p in preds), f"{mode} must not reuse another mode's generations"
        prompt = r.render(r.request_for(items[0], None))
        assert json.loads(prompt)["thinking"] is (mode == "think")
    assert caps == {"none": (256, False), "brief": (1024, False), "think": (4096, True)}
    assert model.calls["generate_batch"] == 3


def test_none_mode_keeps_the_old_cache_key():
    model = FakeModel({})
    r = _runner(model, "none")
    assert "reasoning" not in r._settings()
    assert _runner(model, "brief")._settings()["reasoning"] == "brief"


class _Truncating(FakeModel):
    def generate_batch(self, prompts, cot_format=False, max_new_tokens=None, repetition_penalty=None, temperature=None):
        self.seen_temperature = temperature
        draft = "Ta thử subtract(500, 450), divide(#0, 450) rồi kiểm tra lại"
        return [GenerationResult(raw_output=draft, predicted_answer=None, input_tokens=10, output_tokens=max_new_tokens)
                for _ in prompts]


def test_think_cut_off_while_thinking_has_no_program():
    items = _items()
    model = _Truncating({})
    preds = _runner(model, "think", temperature=0.1).evaluate(items, None)
    assert all(p.program is None and p.truncated and not p.ea for p in preds)
    assert model.seen_temperature == 0.1


def test_extract_ignores_formulas_written_while_thinking():
    # template-opened <think>: only the closing tag is in the output
    text = "thử divide(1, 4) trước...\n</think>\nVậy:\n```plaintext\nprogram: subtract(500, 450), divide(#0, 450)\nanswer: 0.11\n```"
    assert extract_program(text) == "subtract(500, 450), divide(#0, 450)"
    assert extract_program("nháp add(1, 2)\n</think>\nkhông có chương trình") is None
    brief = "Doanh thu 2019 là 500, 2018 là 450.\n```plaintext\nprogram: subtract(500, 450), divide(#0, 450)\nanswer: 0.11111\n```"
    assert extract_program(brief) == "subtract(500, 450), divide(#0, 450)"


def test_config_rejects_unknown_reasoning():
    assert load_config().generation.reasoning == "none"
    with pytest.raises(ValueError):
        load_config(overrides={"generation": {"reasoning": "deep"}})
