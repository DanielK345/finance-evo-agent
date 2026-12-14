"""
Generator settings compared on dev with NO playbook. Each variant is a base config
plus overrides; `against` names the earlier variant it is paired with (McNemar).
The model is loaded once and the generation cache is shared, so repeating the
command resumes.

    out/  <variant>.json, compare.json, report.md, gen_cache.jsonl
"""

from __future__ import annotations

import time
from pathlib import Path

from .config import load_config
from .data import DATA_DIR
from .data import load_split
from .evaluate import data_dir_of, make_generator, mcnemar, predict, write_json
from .generator import summarize


def render(rows: list[dict], model: str) -> str:
    lines = ["# Generator comparison (empty playbook)", "", f"Model {model}", "",
             "| Variant | Data | n | EA | PA | Greedy EA / PA | Unanimous | ΔEA (p) | No program | Not run | "
             "Truncated | Repaired | Out tokens | Minutes |",
             "|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        d = r.get("delta")
        delta = f"{100 * d['ea']:+.2f} vs {d['against']} ({d['p_value']:g})" if d else "-"
        where = f"{r.get('data', 'data')}/{r.get('split', 'dev')}"
        greedy = f"{100 * r.get('greedy_ea', r['ea']):.2f} / {100 * r.get('greedy_pa', r['pa']):.2f}"
        lines.append(f"| {r['name']} | {where} | {r['n']} | {100 * r['ea']:.2f} | {100 * r['pa']:.2f} | {greedy} | "
                     f"{100 * r.get('unanimous', 1):.0f}% | {delta} | {r['no_program']} | "
                     f"{r['not_run']} | {r['truncated']} | {r['repaired']} | {r['avg_tokens_out']:.0f} | {r['minutes']} |")
    return "\n".join(lines) + "\n"


def compare_run(spec_path: str, out_dir: str, model=None, commit=None, data_dir: Path = DATA_DIR,
                limit: int = 0) -> str:
    import yaml

    spec = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    rows: list[dict] = []
    correct: dict[str, list[bool]] = {}
    for variant in spec["variants"]:
        t0 = time.time()
        name = variant["name"]
        cfg = load_config(spec.get("config"), variant.get("set") or {})
        gen, _, dev = make_generator(cfg, out, model, data_dir)
        model = gen.model                                  # loaded once
        split = variant.get("split", "dev")
        items = dev if split == "dev" else load_split(split, data_dir_of(cfg, data_dir), cfg.generator.prompt)
        if any(it.gold_val is None for it in items):
            raise ValueError(f"{name}: split {split!r} of {data_dir_of(cfg, data_dir)} has no gold answers")
        preds = predict(gen, items[:limit] if limit else items, None, on_chunk=commit)
        correct[name] = [p.ea for p in preds]
        row = dict(summarize(preds), name=name, minutes=round((time.time() - t0) / 60, 1),
                   generator=cfg.to_dict()["generator"], data=cfg.data_dir or "data", split=split)
        against = variant.get("against")
        if against:
            base = next(r for r in rows if r["name"] == against)
            row["delta"] = dict(mcnemar(correct[name], correct[against]), against=against, ea=row["ea"] - base["ea"])
        rows.append(row)
        write_json(out / f"{name}.json", [p.to_dict() for p in preds])
        write_json(out / "compare.json", rows)
        report = render(rows, model.name)
        (out / "report.md").write_text(report, encoding="utf-8")
        print(report.splitlines()[-1], flush=True)
        if commit:
            commit()
    return report
