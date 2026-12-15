"""
bench.py - EvoAgent's seed strategy against Retrieve-Solve-Check on the whole dev split.

Both arms go through executor.evaluate(). Besides its accuracy, every prediction is
scored with the same EA/PA rules (evaluator/metrics.py). "lenient" re-reads the raw
output with a parser that accepts any layout, so that the baseline is not only
charged for output it did not format as asked.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

from src.data import load_dataset
from src.evaluator.metrics import ea_match, execute, extract_program, gold_value, pa_match
from src.executor import evaluate
from src.strategy.helpers import make_rsc_strategy, make_seed_strategy

ARMS = ("evoagent_seed", "rsc")
_JSON_PROGRAM = re.compile(r'"Program syntax"\s*:\s*"([^"]*)"')


def any_program(raw: str) -> Optional[str]:
    """The seed strategy's JSON field wherever it is, else any program the solver's parser finds."""
    found = _JSON_PROGRAM.findall(raw or "")
    return found[-1] if found else extract_program(raw)


def build_arm(name: str, model):
    if name == "rsc":
        return make_rsc_strategy(samples=5)
    model.max_new_tokens = 4096                              # what the harness gives a CoT strategy
    return make_seed_strategy()


def score(result, rows_by_id: dict) -> dict:
    n = len(result.per_question) or 1
    counts = {"ea": 0, "pa": 0, "lenient_ea": 0, "lenient_pa": 0, "no_program": 0}
    for q in result.per_question:
        row = rows_by_id[q.question_id]
        table, gold_program = row.get("table") or [], row.get("answer") or ""
        gold = gold_value(str(row.get("exe_ans") or ""), gold_program, table)
        for prefix, program in (("", q.predicted_answer),
                                ("lenient_", q.predicted_answer or any_program(q.raw_output))):
            counts[prefix + "ea"] += ea_match(execute(program, table) if program else None, gold)
            counts[prefix + "pa"] += pa_match(program, gold_program)
        counts["no_program"] += not q.predicted_answer
    return {
        "n": len(result.per_question), "accuracy": result.accuracy,
        **{k: counts[k] / n for k in ("ea", "pa", "lenient_ea", "lenient_pa")},
        "no_program": counts["no_program"],
        "tokens_in": result.total_input_tokens / n, "tokens_out": result.total_output_tokens / n,
        "minutes": round(result.elapsed_seconds / 60, 1),
    }


def render(rows: dict, model_name: str) -> str:
    lines = ["# EvoAgent seed vs Retrieve-Solve-Check, ViNumQA dev", "", f"Model {model_name}", "",
             "| Arm | n | EA | PA | Lenient EA / PA | EvoAgent accuracy | No program | In tokens | Out tokens | "
             "Minutes |", "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['n']} | {100 * r['ea']:.2f} | {100 * r['pa']:.2f} | "
                     f"{100 * r['lenient_ea']:.2f} / {100 * r['lenient_pa']:.2f} | {100 * r['accuracy']:.2f} | "
                     f"{r['no_program']} | {r['tokens_in']:.0f} | {r['tokens_out']:.0f} | {r['minutes']} |")
    return "\n".join(lines) + "\n"


def run_bench(out_dir: str, model, limit: int = 0, arms=ARMS, commit: Optional[Callable[[], None]] = None) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = load_dataset()["validation"]
    if limit:
        dev = dev.select(range(min(limit, len(dev))))
    rows_by_id = {str(r["id"]): r for r in dev}
    rows: dict = {}
    for name in arms:
        result = evaluate(build_arm(name, model), "dev", dev, model)
        rows[name] = score(result, rows_by_id)
        (out / f"{name}.json").write_text(
            json.dumps([q.__dict__ | {"passage": ""} for q in result.per_question], ensure_ascii=False, indent=1),
            encoding="utf-8")
        report = render(rows, model.model_name_or_path)
        (out / "report.md").write_text(report, encoding="utf-8")
        (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(report, flush=True)
        if commit:
            commit()
    return report
