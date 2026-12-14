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
from .evaluate import make_generator, mcnemar, predict, write_json
from .generator import summarize


def render(rows: list[dict], model: str) -> str:
    lines = [f"# Generator comparison on dev ({rows[0]['n']} questions, empty playbook)", "", f"Model {model}", "",
             "| Variant | EA | PA | ΔEA (p) | No program | Not run | Truncated | Repaired | Out tokens | Minutes |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        d = r.get("delta")
        delta = f"{100 * d['ea']:+.2f} vs {d['against']} ({d['p_value']:g})" if d else "-"
        lines.append(f"| {r['name']} | {100 * r['ea']:.2f} | {100 * r['pa']:.2f} | {delta} | {r['no_program']} | "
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
        preds = predict(gen, dev[:limit] if limit else dev, None, on_chunk=commit)
        correct[name] = [p.ea for p in preds]
        row = dict(summarize(preds), name=name, minutes=round((time.time() - t0) / 60, 1),
                   generator=cfg.to_dict()["generator"])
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
