"""Config loading, the prompt-hash cache and batched scoring with the fake model."""

import pytest

from src.ace.config import load_config, parse_override, set_dotted
from src.ace.fake import FakeModel, corrupt
from src.ace.playbook import Playbook
from src.ace.retrieval import BulletRetriever, HashingEmbedder
from src.ace.runner import GenCache, Item, Runner, summarize
from src.strategy.helpers import make_ace_scaffold_vi


def _items():
    return [
        Item(qid="q1", question="Doanh thu tăng trưởng bao nhiêu phần trăm?", context="2018: 450; 2019: 500",
             table=[], gold_program="subtract(500, 450), divide(#0, 450)", gold_val=50 / 450, n_steps=2,
             family="PCT_CHANGE"),
        Item(qid="q2", question="Mảng A chiếm bao nhiêu phần trăm tổng?", context="A 1, tổng 4", table=[],
             gold_program="divide(1, 4)", gold_val=0.25, n_steps=1, family="RATIO"),
    ]


def test_config_defaults_overrides_and_typos(tmp_path):
    cfg = load_config()
    assert cfg.playbook.max_bullets == 30 and cfg.retrieval.max_bullets == 7
    p = tmp_path / "c.yaml"
    p.write_text("schedule:\n  batch_size: 4\nrun:\n  variant: A\n", encoding="utf-8")
    ov = {}
    set_dotted(ov, *parse_override("verify.rounds=2"))
    cfg = load_config(p, ov)
    assert cfg.schedule.batch_size == 4 and cfg.run.variant == "A" and cfg.verify.rounds == 2
    p.write_text("schedule:\n  batchsize: 4\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(p)


def test_corrupt_changes_program():
    assert corrupt("subtract(500, 450), divide(#0, 450)") == "subtract(500, 450), divide(#0, 500)"
    assert corrupt("divide(1, 4)") == "divide(4, 1)"
    assert corrupt("table_max(X, none)") == "table_min(X, none)"


def test_runner_scores_and_caches(tmp_path):
    items = _items()
    model = FakeModel({it.question: it.gold_program for it in items}, base_skill=1.0)
    cache = GenCache(tmp_path / "gen_cache.jsonl")
    runner = Runner(model, make_ace_scaffold_vi(), BulletRetriever(HashingEmbedder()), cache=cache)
    preds = runner.evaluate(items, Playbook.empty())
    assert [p.outcome for p in preds] == ["correct", "correct"]
    assert model.calls["generate_batch"] == 1
    again = runner.evaluate(items, Playbook.empty())
    assert all(p.cached for p in again) and model.calls["generate_batch"] == 1
    # The cache survives a restart.
    runner2 = Runner(model, make_ace_scaffold_vi(), BulletRetriever(HashingEmbedder()),
                     cache=GenCache(tmp_path / "gen_cache.jsonl"))
    assert all(p.cached for p in runner2.evaluate(items, None))
    s = summarize(preds, items)
    assert s["ea"] == 1.0 and s["plan_accuracy"] == 1.0 and s["ea_by_family"]["RATIO"] == 1.0


def test_runner_forced_bullet_and_retrieval():
    items = _items()
    model = FakeModel({it.question: it.gold_program for it in items}, base_skill=0.0, bullet_boost=1.0)
    runner = Runner(model, make_ace_scaffold_vi(), BulletRetriever(HashingEmbedder()))
    base = runner.evaluate(items[:1], Playbook.empty())
    assert not base[0].ea
    req = runner.request_for(items[0], Playbook.empty(),
                             forced="Khi tính doanh thu tăng trưởng phần trăm, dùng subtract(mới, cũ), divide(#0, cũ).")
    assert req.bullet_ids == ["candidate"]
    assert runner.run([req])[0].ea
    pb = Playbook.empty()
    pb.add("Khi hỏi mảng chiếm bao nhiêu phần trăm tổng, dùng add(a, b), divide(a, #0).", "pg")
    pred = runner.evaluate(items[1:], pb)[0]
    assert pred.bullet_ids == ["pg-00001"] and pred.ea
