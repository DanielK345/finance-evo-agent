"""
ace/report.py — Evidence for every run: paired tests, evoace_proof.json, report.md,
and a multi-seed aggregate.

Every dev number is reported next to its empty-playbook control on the same
scaffold, with an exact McNemar test on the paired per-question results
(doc 4.6: at EA ~ 0.65 on 584 questions one standard error is ~2 points).
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Optional


def mcnemar(with_ok: list[bool], ctrl_ok: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired outcomes."""
    b = sum(1 for w, c in zip(with_ok, ctrl_ok) if w and not c)   # fixed by the playbook
    c = sum(1 for w, c in zip(with_ok, ctrl_ok) if c and not w)   # broken by the playbook
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"fixed": b, "broken": c, "p_value": round(p, 6), "n": len(with_ok)}


def standard_error(acc: float, n: int) -> float:
    return math.sqrt(max(acc * (1 - acc), 0.0) / n) if n else 0.0


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{100 * x:.2f}"


def _duration(seconds: float) -> str:
    seconds = seconds or 0
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.2f} h"


def render_report(proof: dict) -> str:
    lines = [
        f"# EvoACE run report — {proof.get('run_name', '')} (variant {proof.get('variant')}, seed {proof.get('seed')})",
        "",
        f"- Status: **{proof.get('status')}**",
        f"- Model: `{proof.get('model')}` on {proof.get('gpu') or 'unknown GPU'}; reflector: `{proof.get('reflector_backend')}` (`{proof.get('reflector_model')}`)",
        f"- Commit: `{proof.get('commit')}`; config hash `{proof.get('config_hash')}`",
        f"- Wall time: {_duration(proof.get('wall_seconds', 0))}",
        "",
        "## Dev results (selection set) vs empty-playbook control",
        "",
        "| Iter | Scaffold | Dev EA | Dev PA | Ctrl EA | Ctrl PA | ΔEA | fixed / broken | McNemar p | Playbook | Promoted |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h in proof.get("history", []):
        d_ea = None if h.get("dev_ea") is None or h.get("ctrl_ea") is None else h["dev_ea"] - h["ctrl_ea"]
        mc = h.get("mcnemar") or {}
        lines.append(
            f"| {h['iteration']} | {h.get('scaffold_id', '')[:8]} | {_pct(h.get('dev_ea'))} | {_pct(h.get('dev_pa'))} | "
            f"{_pct(h.get('ctrl_ea'))} | {_pct(h.get('ctrl_pa'))} | "
            f"{'—' if d_ea is None else f'{100 * d_ea:+.2f}'} | {mc.get('fixed', '—')} / {mc.get('broken', '—')} | "
            f"{mc.get('p_value', '—')} | {h.get('playbook_size', 0)} | {h.get('promoted', 0)} |"
        )
    best = proof.get("best") or {}
    lines += [
        "",
        f"**Best (by dev EA):** iteration {best.get('iteration')} — EA {_pct(best.get('dev_ea'))}, PA {_pct(best.get('dev_pa'))}, "
        f"control EA {_pct(best.get('ctrl_ea'))} (± {_pct(best.get('se'))} one standard error).",
    ]
    if best.get("mcnemar"):
        p = best["mcnemar"]["p_value"]
        verdict = "significant at 0.05" if p < 0.05 else "NOT significant — within noise"
        lines.append(f"Paired test vs control: p = {p} ({verdict}).")
    lines += ["", "## Inner-loop yield (train only)", "", "| Iter | Steps | Train EA | Failures | Rules | Gate pass | Verified | A/B pass | Admitted | Unfixed |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for h in proof.get("history", []):
        y = h.get("yields") or {}
        lines.append(
            f"| {h['iteration']} | {h.get('steps', 0)} | {_pct(h.get('train_ea'))} | {y.get('failures', 0)} | "
            f"{y.get('reflector_rules', 0)} | {y.get('gate_pass', 0)} | {y.get('verified', 0)} | {y.get('ab_pass', 0)} | "
            f"{y.get('admitted', 0)} | {y.get('unfixed', 0)} |"
        )
    if proof.get("final_playbook"):
        lines += ["", "## Selected playbook", "", "```text", proof["final_playbook"].strip(), "```"]
    if proof.get("promoted_rules"):
        lines += ["", "## Rules promoted into the scaffold", ""] + [f"- {r}" for r in proof["promoted_rules"]]
    if proof.get("top_rejections"):
        lines += ["", "## Most common rejection reasons", ""] + [f"- {k}: {v}" for k, v in proof["top_rejections"]]
    c = proof.get("cost") or {}
    lines += [
        "",
        "## Cost",
        "",
        f"- Generator: {c.get('generator_calls', 0)} batched calls, {c.get('tokens_in', 0):,} input / {c.get('tokens_out', 0):,} output tokens, "
        f"cache hit rate {100 * (c.get('cache_hit_rate') or 0):.1f}%",
        f"- Reflector: {c.get('reflector_calls', 0)} calls, {c.get('reflector_tokens_in', 0):,} in / {c.get('reflector_tokens_out', 0):,} out, "
        f"${c.get('reflector_cost_usd', 0):.4f}",
        "",
        "## Where the evidence is",
        "",
        "- `history.jsonl`, `iter_XXX_strategy.json`, `iter_XXX_eval_{dev,dev_ctrl,train}.json`, `iter_XXX_reflection.json`",
        "- `ace/iter_XXX/`: `steps.jsonl`, `curator.jsonl`, `reflector_calls.jsonl`, `maintenance.jsonl`, `playbook.md`, `checkpoints/`",
        "- `best/`: scaffold + playbook used for dev/test predictions; `manifest.json`; `run.log`",
    ]
    return "\n".join(lines) + "\n"


def aggregate_seeds(run_root: Path) -> dict:
    """Mean ± std over seed_* directories that have an evoace_proof.json."""
    proofs = []
    for p in sorted(Path(run_root).glob("seed_*/evoace_proof.json")):
        proofs.append(json.loads(p.read_text(encoding="utf-8")))
    out = {"run_root": str(run_root), "seeds": [p.get("seed") for p in proofs], "n": len(proofs)}
    for key in ("dev_ea", "dev_pa", "ctrl_ea", "ctrl_pa"):
        vals = [p["best"][key] for p in proofs if p.get("best") and p["best"].get(key) is not None]
        if vals:
            out[key] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0, "values": vals}
    if "dev_ea" in out and "ctrl_ea" in out:
        deltas = [a - b for a, b in zip(out["dev_ea"]["values"], out["ctrl_ea"]["values"])]
        out["delta_ea"] = {"mean": statistics.mean(deltas), "std": statistics.stdev(deltas) if len(deltas) > 1 else 0.0,
                           "values": deltas}
        # Decision gate (doc 6, step 6): continue only if the gain beats the seed spread.
        out["decision_gate_pass"] = out["delta_ea"]["mean"] > out["dev_ea"]["std"] and out["delta_ea"]["mean"] > 0
    return out
