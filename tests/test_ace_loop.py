"""The inner pass end to end on real FinQA-VN rows with the offline fake model, including resume."""

import json
from pathlib import Path

import pytest

from src.ace.clusters import ClusterSet
from src.ace.config import load_config
from src.ace.fake import FakeModel
from src.ace.loop import InnerPass, split_train, stratified_slice
from src.ace.playbook import Playbook
from src.ace.reflector import InnerReflector
from src.ace.retrieval import BulletRetriever, HashingEmbedder
from src.ace.runner import GenCache, Runner, items_from_rows
from src.data import _load_json_split
from src.strategy.helpers import make_ace_scaffold_vi

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def data():
    cs = ClusterSet.load()
    train = items_from_rows(_load_json_split(DATA / "train.json")[:400], cs)
    dev = items_from_rows(_load_json_split(DATA / "dev.json")[:30])
    return cs, train, dev


def _cfg():
    return load_config(overrides={
        "model": {"backend": "fake"},
        "reflector": {"backend": "fake"},
        "retrieval": {"embedder": "hashing"},
        "data": {"train_slice": 48, "holdout_size": 20, "strata": {"1": 20, "2": 20, "3": 8}},
        "schedule": {"batch_size": 8, "eval_every": 16, "patience": 50},
        "ab": {"min_processed": 8, "min_candidates": 4, "questions": 10},
        "maintenance": {"lift_size": 10, "tier1_min_age": 16, "final_prune_size": 10},
        "playbook": {"quarantine_steps": 20},
    })


def _build(cfg, cs, train, dev, out):
    gold = {it.question: it.gold_program for it in train + dev}
    model = FakeModel(gold, base_skill=0.45, bullet_boost=0.35)
    scaffold = make_ace_scaffold_vi()
    runner = Runner(model, scaffold, BulletRetriever(HashingEmbedder()), cache=GenCache(out / "gen_cache.jsonl"))
    reflector = InnerReflector(cfg.reflector, model=model, log_path=out / "ace" / "reflector_calls.jsonl")
    sl, hold = split_train(train, cfg, cfg.run.seed)
    return model, InnerPass(cfg, runner, reflector, cs, Playbook.empty(), sl, hold, dev, out / "ace")


def test_stratified_slice_respects_buckets(data):
    _, train, _ = data
    sl = stratified_slice(train, {"1": 10, "2": 10, "3": 4}, 24, 42)
    assert len(sl) == 24 and len({it.qid for it in sl}) == 24
    cfg = _cfg()
    s, h = split_train(train, cfg, 42)
    assert not ({it.qid for it in s} & {it.qid for it in h})


def test_inner_pass_produces_traces_and_rules(tmp_path, data):
    cs, train, dev = data
    cfg = _cfg()
    model, p = _build(cfg, cs, train, dev, tmp_path)
    stats = p.run()
    out = tmp_path / "ace"
    for name in ("steps.jsonl", "curator.jsonl", "reflector_calls.jsonl", "maintenance.jsonl", "state.json",
                 "summary.json", "playbook.md", "playbook_meta.json"):
        assert (out / name).exists(), name
    steps = [json.loads(l) for l in (out / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == 48 and len({s["qid"] for s in steps}) == 48
    assert stats["yields"]["failures"] > 0 and stats["yields"]["reflector_rules"] > 0
    assert stats["yields"]["admitted"] >= 1, stats["yields"]
    assert stats["control_dev"] is not None and stats["checkpoints"]
    assert (out / "checkpoints" / "composite" / "playbook.md").exists()
    stages = {json.loads(l)["stage"] for l in (out / "curator.jsonl").read_text(encoding="utf-8").splitlines()}
    assert "verify" in stages and "admitted" in stages
    # A finished pass is not redone.
    calls = model.calls["generate_batch"]
    _, p2 = _build(cfg, cs, train, dev, tmp_path)
    p2.run()
    assert p2.state.step == 48


def test_inner_pass_resumes_mid_run(tmp_path, data):
    cs, train, dev = data
    cfg = _cfg()
    _, p = _build(cfg, cs, train, dev, tmp_path)
    p.state.empty_dev = {"ea": 0.0, "pa": 0.0}
    for start in (0, 8):  # two batches, then "crash"
        p._process_batch(p.train[start:start + 8])
        p._checkpoint()
    assert p.state.step == 16
    _, p2 = _build(cfg, cs, train, dev, tmp_path)
    assert p2.state.step == 16 and len(p2.playbook) == len(p.playbook)
    p2.run()
    steps = [json.loads(l) for l in (tmp_path / "ace" / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == 48 and len({s["qid"] for s in steps}) == 48


def test_checkpoints_start_from_the_empty_playbook(tmp_path, data):
    """A playbook that does not beat the control is never handed back (reference notebook behaviour)."""
    cs, train, dev = data
    cfg = _cfg()
    _, p = _build(cfg, cs, train, dev, tmp_path)
    p.state.empty_dev = {"ea": 0.60, "pa": 0.50, "plan_accuracy": 0.7}
    p._seed_checkpoints()
    assert all(p.state.best[n].get("empty") for n in ("composite", "ea", "pa"))
    p.playbook.add("Khi hỏi tăng trưởng, dùng subtract(mới, cũ), divide(#0, cũ).", "pg", cluster="C01_pct_change")
    # The smoke-run case: higher PA and composite, lower EA than the control.
    updated = p._update_checkpoints({"ea": 0.59, "pa": 0.56, "plan_accuracy": 0.7})
    assert "ea" not in updated and "pa" in updated
    p.cfg.selection.final_checkpoint = "ea"
    assert len(p.selected_playbook()) == 0
    # A playbook that beats the control on EA (PA within the guard) is selected.
    assert "ea" in p._update_checkpoints({"ea": 0.62, "pa": 0.49, "plan_accuracy": 0.7})
    assert len(p.selected_playbook()) == 1
    # EA up but PA far below the control: the lucky-EA guard refuses it.
    p.state.best["ea"]["value"] = 0.62
    assert "ea" not in p._update_checkpoints({"ea": 0.70, "pa": 0.40, "plan_accuracy": 0.7})
