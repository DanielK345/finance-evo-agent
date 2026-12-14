"""The control ladder: every rung runs, rows and McNemar are written, broken rungs are skipped."""

import json
from pathlib import Path

from src.ace.ladder import load_ladder, run_ladder
from src.ace.fake import FakeModel
from src.model.main import GenerationResult

ROOT = Path(__file__).resolve().parent.parent


def _spec(tmp_path, extra=""):
    p = tmp_path / "ladder.yaml"
    p.write_text(
        "base:\n  run: {variant: control}\n  model: {backend: fake}\n"
        "rungs:\n"
        "  - {name: a, overrides: {}}\n"
        "  - name: b\n    overrides: {generation: {reasoning: brief, examples: 3, repair: true},"
        " scaffold: {source: vinumqa_vi}, data: {context_style: vinumqa}}\n" + extra, encoding="utf-8")
    return str(p)


def test_repo_ladder_config_loads():
    rungs = load_ladder(str(ROOT / "configs" / "ladder_dev.yaml"))
    assert [n for n, _ in rungs][0] == "1_base" and len(rungs) == 8
    assert rungs[-1][1].generation.repair and rungs[-1][1].generation.reasoning == "think"


def test_ladder_runs_and_compares(tmp_path):
    res = run_ladder(str(tmp_path / "out"), _spec(tmp_path), limit=30, probe=4, chunk=10)
    rows = res["rungs"]
    assert [r["status"] for r in rows] == ["done", "done"]
    assert rows[1]["vs_previous"]["against"] == "a" and rows[1]["vs_first"]["n"] == 30
    saved = json.loads((tmp_path / "out" / "ladder" / "b.json").read_text(encoding="utf-8"))
    assert len(saved["per_question"]) == 30
    assert "| a |" in (tmp_path / "out" / "report.md").read_text(encoding="utf-8")


def test_probe_skips_a_rung_without_programs(tmp_path):
    class Silent(FakeModel):
        def generate_batch(self, prompts, cot_format=False, max_new_tokens=None, repetition_penalty=None, temperature=None):
            return [GenerationResult(raw_output="không biết", predicted_answer=None, input_tokens=1, output_tokens=1)
                    for _ in prompts]

    res = run_ladder(str(tmp_path / "out"), _spec(tmp_path), limit=8, probe=4, model=Silent({}))
    assert all(r["status"].startswith("skipped") for r in res["rungs"])


def test_time_budget_stops_before_a_chunk(tmp_path):
    res = run_ladder(str(tmp_path / "out"), _spec(tmp_path), limit=8, probe=0, max_minutes=1e-9)
    assert all(r["status"].startswith("not finished") for r in res["rungs"])
