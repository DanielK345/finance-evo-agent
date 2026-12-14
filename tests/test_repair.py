"""One rewrite attempt for a program the executor rejects (ViNumQA's step_sua)."""

from src.ace.fake import FakeModel
from src.ace.repair import REASONS, repair_turns, why_rejected
from src.ace.retrieval import BulletRetriever, HashingEmbedder
from src.ace.runner import GenCache, Item, Runner, summarize
from src.model.main import GenerationResult
from src.strategy.helpers import make_ace_scaffold_vi

TABLE = [["", "2019", "2020"], ["Doanh thu", "10", "30"]]


def test_reasons():
    assert why_rejected(None) == "no_program"
    assert why_rejected("divide(add(1, 2), 3)") == "nested"
    assert why_rejected("add(1, 2), divide(#1, 3)") == "reference"
    assert why_rejected("table_max(Lợi nhuận, none)", TABLE) == "table"
    assert why_rejected("divide(1, 0)") == "other"
    turns = repair_turns("table_max(X, none)", TABLE)
    assert [t["role"] for t in turns] == ["assistant", "user"]
    assert REASONS["table"] in turns[1]["content"] and "```plaintext" in turns[1]["content"]


class _BreaksFirst(FakeModel):
    """First answer uses a row label that does not exist; the rewrite is right (or stays wrong)."""

    def __init__(self, fix: str):
        super().__init__({})
        self.fix = fix
        self.seen = []

    def generate_batch(self, prompts, cot_format=False, max_new_tokens=None, repetition_penalty=None, temperature=None):
        self.calls["generate_batch"] += 1
        self.seen.append((list(prompts), cot_format))
        text = "PROGRAM: table_sum(Chi phí bịa, none)" if len(self.seen) == 1 else f"```plaintext\nprogram: {self.fix}\nanswer: 40\n```"
        return [GenerationResult(raw_output=text, predicted_answer=None, input_tokens=5, output_tokens=5) for _ in prompts]


def _items():
    return [Item(qid="q", question="Tổng doanh thu?", context="c", table=TABLE,
                 gold_program="table_sum(Doanh thu, none)", gold_val=40.0, n_steps=1)]


def _runner(model, **kw):
    return Runner(model, make_ace_scaffold_vi(), BulletRetriever(HashingEmbedder()), **kw)


def test_repair_replaces_only_a_runnable_rewrite(tmp_path):
    model = _BreaksFirst("table_sum(Doanh thu, none)")
    p = _runner(model, repair=True, cache=GenCache(tmp_path / "c.jsonl")).evaluate(_items(), None)[0]
    assert p.repaired and p.ea and p.pa and p.outcome == "correct" and p.output_tokens == 10
    assert model.seen[1][1] is False and "TỪ CHỐI" in model.seen[1][0][0]
    assert summarize([p])["repaired"] == 1
    bad = _BreaksFirst("table_sum(Vẫn bịa, none)")
    p = _runner(bad, repair=True).evaluate(_items(), None)[0]
    assert not p.repaired and p.program == "table_sum(Chi phí bịa, none)" and p.value is None


def test_no_repair_by_default():
    model = _BreaksFirst("table_sum(Doanh thu, none)")
    p = _runner(model).evaluate(_items(), None)[0]
    assert not p.repaired and model.calls["generate_batch"] == 1
