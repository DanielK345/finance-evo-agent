"""Outer EvoACE loop end to end with the offline fake model: variants, evidence, resume, eval."""

import csv
import json
from pathlib import Path

import pytest

from src.ace.evoace import evaluate_checkpoint, run_evoace
from src.ace.report import aggregate_seeds, mcnemar, render_report

SMALL = {
    "model": {"backend": "fake"},
    "reflector": {"backend": "fake"},
    "retrieval": {"embedder": "hashing"},
    "data": {"train_slice": 32, "holdout_size": 16, "dev_size": 24,
             "strata": {"1": 12, "2": 12, "3": 6, "4": 2}},
    "schedule": {"batch_size": 8, "eval_every": 16},
    "ab": {"min_processed": 8, "min_candidates": 4, "questions": 8},
    "maintenance": {"lift_size": 8, "tier1_min_age": 16, "final_prune_size": 8},
    "outer": {"T": 2},
}


def _cfg(variant: str) -> dict:
    cfg = json.loads(json.dumps(SMALL))
    cfg["run"] = {"variant": variant, "name": f"test_{variant}"}
    return cfg


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_mcnemar_exact():
    assert mcnemar([1, 1, 0], [1, 1, 0])["p_value"] == 1.0
    r = mcnemar([1] * 10, [0] * 10)
    assert r["fixed"] == 10 and r["broken"] == 0 and r["p_value"] < 0.01


def test_control_variant_writes_evidence(tmp_path):
    out = tmp_path / "control"
    proof = run_evoace(str(out), seed=7, overrides=_cfg("control"))
    assert proof["status"] == "success" and proof["variant"] == "control"
    for name in ("manifest.json", "config.yaml", "evoace_proof.json", "report.md",
                 "iter_000_eval_dev_ctrl.json", "iter_000_strategy.json"):
        assert (out / name).exists(), name
    assert 0.0 <= proof["best"]["ctrl_ea"] <= 1.0
    legacy = _load(out / "evolution_proof.json")
    assert legacy["best_dev_accuracy"] == legacy["baseline_accuracy"] == proof["best"]["ctrl_ea"]


@pytest.mark.parametrize("variant", ["B", "A"])
def test_variant_runs_and_resumes(tmp_path, variant):
    out = tmp_path / variant
    proof = run_evoace(str(out), seed=3, overrides=_cfg(variant))
    assert proof["status"] == "success"
    hist = proof["history"]
    assert len(hist) == (1 if variant == "B" else 2)
    for h in hist:
        it = h["iteration"]
        for name in (f"iter_{it:03d}_strategy.json", f"iter_{it:03d}_eval_dev.json",
                     f"iter_{it:03d}_eval_dev_ctrl.json", f"iter_{it:03d}_eval_train.json"):
            assert (out / name).exists(), name
        inner = out / "ace" / f"iter_{it:03d}"
        for name in ("steps.jsonl", "curator.jsonl", "maintenance.jsonl", "reflector_calls.jsonl",
                     "summary.json", "playbook.md", "outer_events.json"):
            assert (inner / name).exists(), name
        assert h["mcnemar"] is not None and 0.0 <= h["mcnemar"]["p_value"] <= 1.0
    # per-question records carry the EA/PA/outcome/bullet evidence
    q = _load(out / "iter_000_eval_dev.json")["per_question"][0]
    assert {"question_id", "ea", "pa", "outcome", "plan_family", "bullet_ids"} <= set(q)
    assert (out / "best" / "scaffold.json").exists() and (out / "best" / "playbook.md").exists()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "McNemar" in report and "Playbook" in report
    if variant == "A":
        assert hist[1]["parent_id"] is not None
    # the original repo's proof shape, read by the Stage 4 grader
    legacy = _load(out / "evolution_proof.json")
    assert legacy["status"] == "success" and legacy["best_dev_accuracy"] == proof["best"]["dev_ea"]
    assert legacy["baseline_accuracy"] == hist[0]["ctrl_ea"] and len(legacy["history"]) == len(hist)
    assert "finished_at" in _load(out / "manifest.json")

    first_wall = _load(out / "manifest.json")["wall_seconds_total"]
    again = run_evoace(str(out), seed=3, overrides=_cfg(variant))
    assert again["best"]["dev_ea"] == proof["best"]["dev_ea"]
    manifest = _load(out / "manifest.json")
    assert manifest["resumes"] == 1
    assert again["wall_seconds"] >= first_wall  # wall time accumulates over resumes
    strategies = [r for r in _load_history(out) if r["record_type"] == "strategy"]
    assert len(strategies) == len(hist)


def _load_history(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def test_eval_dev_and_test_submission(tmp_path):
    out = tmp_path / "B"
    run_evoace(str(out), seed=5, overrides=_cfg("B"))
    dev_path = Path(evaluate_checkpoint(str(out), split="dev", limit=10))
    d = _load(dev_path)
    assert len(d["per_question"]) == 10 and "mcnemar_vs_control" in d
    evaluate_checkpoint(str(out), split="test", limit=5)
    rows = _load(out / "test_predictions.json")
    assert len(rows) == 5 and {"id", "predicted_value"} <= set(rows[0])
    with open(out / "submission.csv", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == ["id", "Usage", "predicted_value"]


def test_aggregate_seeds(tmp_path):
    root = tmp_path / "runs"
    for seed in (1, 2):
        run_evoace(str(root / f"seed_{seed}"), seed=seed, overrides=_cfg("B"))
    agg = aggregate_seeds(root)
    assert agg["n"] == 2 and agg["seeds"] == [1, 2]
    assert "decision_gate_pass" in agg and len(agg["delta_ea"]["values"]) == 2
    md = render_report(_load(root / "seed_1" / "evoace_proof.json"))
    assert "Dev EA" in md and "seed 1" in md
