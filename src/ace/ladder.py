"""
ace/ladder.py — A ladder of control configurations on dev (no playbook, no training).

Each rung adds one change to the generator (reasoning, prompt, retrieved
examples, repair), so the difference between neighbouring rungs measures that
change alone, with a paired McNemar test. The model is loaded once. A short
probe of every rung runs first; a rung whose probe mostly yields no program is
skipped, and no new chunk starts after `max_minutes`. Everything is written
per rung and the generation cache is shared, so repeating the command resumes.

    out/
      ladder/<rung>.json    per-question predictions of one rung
      ladder.json           one summary row per rung
      report.md
      gen_cache.jsonl
"""

from __future__ import annotations

import copy
import json
import logging
import time
from pathlib import Path
from typing import Callable, Optional

from .clusters import ClusterSet
from .config import EvoACEConfig, load_config
from .evoace import (
    DATA_DIR,
    _save_eval,
    _write_json,
    build_model,
    config_hash,
    load_items,
    make_example_bank,
    make_runner,
    make_scaffold,
    setup_run_logging,
)
from .report import mcnemar
from .retrieval import BulletRetriever, HashingEmbedder
from .runner import GenCache, summarize

logger = logging.getLogger(__name__)

PROBE_MAX_NO_PROGRAM = 0.5


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_ladder(path: str) -> list[tuple[str, EvoACEConfig]]:
    """[(rung name, config)] — every rung is the file's `base` overrides plus its own."""
    import yaml

    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    base = spec.get("base") or {}
    rungs = [(r["name"], load_config(overrides=_merge(base, r.get("overrides") or {}))) for r in spec["rungs"]]
    if not rungs:
        raise ValueError(f"{path}: no rungs")
    names = [n for n, _ in rungs]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate rung names")
    if len({(c.model.name, c.model.backend, c.model.max_model_len, c.model.max_new_tokens_cot) for _, c in rungs}) != 1:
        raise ValueError(f"{path}: every rung must use the same model settings (the model is loaded once)")
    return rungs


def render_ladder(rows: list[dict], meta: dict) -> str:
    def pct(x):
        return "-" if x is None else f"{100 * x:.2f}"

    lines = [
        f"# Control ladder on dev ({meta.get('n_dev')} questions, empty playbook)",
        "",
        f"Model {meta.get('model')} | commit {meta.get('commit') or '?'} | {meta.get('minutes')} min",
        "",
        "| Rung | EA | PA | ΔEA vs previous (p) | ΔEA vs first (p) | No program | Not run | Truncated | Repaired | Out tokens | Minutes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r.get("status") != "done":
            lines.append(f"| {r['name']} | {r.get('status')} |" + " |" * 9)
            continue

        def delta(key):
            m = r.get(key)
            if not m:
                return "-"
            return f"{100 * m['delta']:+.2f} ({m['p_value']:.3g})"

        lines.append(
            f"| {r['name']} | {pct(r['ea'])} | {pct(r['pa'])} | {delta('vs_previous')} | {delta('vs_first')} | "
            f"{r.get('no_program')} | {r.get('exec_fail')} | {r.get('truncated')} | {r.get('repaired')} | "
            f"{r.get('avg_output_tokens', 0):.0f} | {r.get('minutes', 0):.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_ladder(
    out_dir: str,
    config: str = "configs/ladder_dev.yaml",
    limit: int = 0,
    probe: int = 16,
    max_minutes: float = 60.0,
    chunk: int = 128,
    model=None,
    commit: Optional[Callable[[], None]] = None,
    git_commit: str = "",
    data_dir: Path = DATA_DIR,
) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    setup_run_logging(out)
    rungs = load_ladder(config)
    clusters = ClusterSet.load()
    cache = GenCache(out / "gen_cache.jsonl")
    retriever = BulletRetriever(HashingEmbedder())  # never queried: every rung has an empty playbook

    data: dict[str, tuple] = {}

    def items_for(cfg):
        key = cfg.data.context_style
        if key not in data:
            data[key] = load_items(cfg, clusters, Path(data_dir))
        return data[key]

    first_cfg = rungs[0][1]
    train, dev, _ = items_for(first_cfg)
    if model is None:
        model = build_model(first_cfg, train + dev)

    def runner_for(cfg):
        train, dev, _ = items_for(cfg)
        dev = dev[:limit] if limit else dev
        return make_runner(cfg, model, make_scaffold(cfg), retriever, cache, make_example_bank(cfg, train)), dev

    def over_budget():
        return max_minutes and (time.time() - t0) / 60 > max_minutes

    def save_cache_and_commit():
        if commit:
            try:
                commit()
            except Exception as exc:
                logger.warning("Volume commit failed: %s", exc)

    # 1. probe: a broken format or thinking mode shows up after a few questions, not after 584
    skipped: dict[str, str] = {}
    if probe:
        for name, cfg in rungs:
            runner, dev = runner_for(cfg)
            t = time.time()
            s = summarize(runner.evaluate(dev[:probe], None))
            share = s["no_program"] / max(1, s["n"])
            logger.info("PROBE %s: EA %.3f, no program %d/%d, truncated %d, %.0f output tokens, %.0f s", name,
                        s["ea"], s["no_program"], s["n"], s["truncated"], s["avg_output_tokens"], time.time() - t)
            if share > PROBE_MAX_NO_PROGRAM:
                skipped[name] = f"skipped: probe had no program for {s['no_program']}/{s['n']}"
                logger.warning("%s %s", name, skipped[name])
        save_cache_and_commit()

    # 2. full dev, cheapest rungs first (the order of the file)
    rows: list[dict] = []
    ea_by_name: dict[str, list] = {}
    done_order: list[str] = []
    n_dev = 0
    for name, cfg in rungs:
        row = {"name": name, "status": skipped.get(name, "done"), "config_hash": config_hash(cfg)}
        rows.append(row)
        if name in skipped:
            continue
        path = out / "ladder" / f"{name}.json"
        runner, dev = runner_for(cfg)
        n_dev = len(dev)
        preds = []
        t = time.time()
        for i in range(0, len(dev), chunk):
            if over_budget():
                row["status"] = f"not finished: {max_minutes:.0f} min budget reached at {i}/{len(dev)}"
                logger.warning("%s %s", name, row["status"])
                break
            preds += runner.evaluate(dev[i: i + chunk], None)
            logger.info("%s: %d/%d, EA %.3f so far", name, len(preds), len(dev), sum(p.ea for p in preds) / len(preds))
            save_cache_and_commit()
        if row["status"] != "done":
            continue
        s = _save_eval(path, "dev", runner.scaffold, dev, preds, {"rung": name, "config_hash": row["config_hash"]})
        ea_by_name[name] = [p.ea for p in preds]
        row.update({k: s.get(k) for k in ("n", "ea", "pa", "no_program", "exec_fail", "truncated", "repaired",
                                          "avg_output_tokens", "plan_accuracy")})
        row["minutes"] = (time.time() - t) / 60
        for key, other in (("vs_previous", done_order[-1] if done_order else None),
                           ("vs_first", done_order[0] if done_order else None)):
            if other:
                m = mcnemar(ea_by_name[name], ea_by_name[other])
                m["delta"] = (sum(ea_by_name[name]) - sum(ea_by_name[other])) / max(1, len(dev))
                row[key] = dict(m, against=other)
        done_order.append(name)
        meta = {"model": model.model_name_or_path, "commit": git_commit, "n_dev": n_dev,
                "minutes": round((time.time() - t0) / 60, 1)}
        _write_json(out / "ladder.json", {**meta, "rungs": rows})
        (out / "report.md").write_text(render_ladder(rows, meta), encoding="utf-8")
        save_cache_and_commit()

    meta = {"model": model.model_name_or_path, "commit": git_commit, "n_dev": n_dev,
            "minutes": round((time.time() - t0) / 60, 1)}
    report = render_ladder(rows, meta)
    _write_json(out / "ladder.json", {**meta, "rungs": rows})
    (out / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    save_cache_and_commit()
    return {**meta, "rungs": rows, "report": report}
