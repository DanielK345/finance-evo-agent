"""Score a playbook on dev (paired with the empty one) or write test predictions and submission.csv."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Optional

from .config import load_config
from .data import DATA_DIR, Item, load_split
from .generator import Cache, Generator, Prediction, summarize
from .model import build_model
from .playbook import Playbook
from .retrieval import ExampleBank


def mcnemar(with_ok: list[bool], ctrl_ok: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired outcomes."""
    b = sum(w and not c for w, c in zip(with_ok, ctrl_ok))
    c = sum(c and not w for w, c in zip(with_ok, ctrl_ok))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)
    return {"fixed": b, "broken": c, "p_value": round(p, 6)}


def predict(gen: Generator, items: list[Item], playbook: Optional[Playbook], k: int = 7, chunk: int = 128,
            on_chunk=None) -> list[Prediction]:
    preds: list[Prediction] = []
    for i in range(0, len(items), chunk):
        part = items[i: i + chunk]
        bullets = [playbook.retrieve(it.question, k) for it in part] if playbook and len(playbook) else None
        preds += gen.run(part, bullets)
        if on_chunk:
            on_chunk()
    return preds


def data_dir_of(cfg, default: Path = DATA_DIR) -> Path:
    if not cfg.data_dir:
        return Path(default)
    path = Path(cfg.data_dir)
    return path if path.is_absolute() else Path(default).parent / path


def make_generator(cfg, run: Path, model=None, data_dir: Path = DATA_DIR):
    data_dir = data_dir_of(cfg, data_dir)
    train = load_split("train", data_dir, cfg.generator.prompt)
    dev = load_split("dev", data_dir, cfg.generator.prompt)
    if model is None:
        model = build_model(cfg, train + dev)
    memory = None
    if cfg.generator.memory:
        path = Path(cfg.generator.memory)
        memory = json.loads((path if path.is_absolute() else Path(run) / path).read_text(encoding="utf-8"))
    bank = ExampleBank(train, cfg.generator.examples, memory) if cfg.generator.examples > 0 else None
    return Generator(model, cfg.generator, bank, Cache(run / "gen_cache.jsonl")), train, dev


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate_run(run_dir: str, split: str = "test", limit: int = 0, empty: bool = False, model=None,
                 commit=None, data_dir: Path = DATA_DIR) -> dict:
    """Evaluate a finished run's best playbook (or --empty) on dev or test."""
    run = Path(run_dir)
    cfg = load_config(run / "config.yaml")
    playbook = None if empty else Playbook.load(run / "best_playbook.json")
    gen, _, dev = make_generator(cfg, run, model, data_dir)
    items = dev if split == "dev" else load_split(split, data_dir, cfg.generator.prompt)
    items = items[:limit] if limit else items
    preds = predict(gen, items, playbook, cfg.train.bullets_per_question, on_chunk=commit)
    result: dict = {"split": split, "playbook_size": len(playbook) if playbook else 0}
    if split == "dev":
        ctrl = predict(gen, items, None, on_chunk=commit)
        result.update(summarize(preds), control=summarize(ctrl),
                      mcnemar=mcnemar([p.ea for p in preds], [p.ea for p in ctrl]))
        write_json(run / "dev_eval.json", dict(result, per_question=[p.to_dict() for p in preds]))
    else:
        write_json(run / f"{split}_predictions.json", [p.to_dict() for p in preds])
        with (run / "submission.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "Usage", "predicted_value"])
            for p in preds:
                w.writerow([p.qid, "Public", p.value if p.value is not None else 0.0])
        result.update(n=len(preds), without_value=sum(p.value is None for p in preds))
    if commit:
        commit()
    return result
