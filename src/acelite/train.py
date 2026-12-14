"""
The ACE-lite loop.

    batch of train questions -> generate with the playbook -> for each wrong answer the
    reflector proposes a rule -> VERIFY: the rule must fix that question (EA and PA) and
    break none of its nearest train questions -> curator adds it (dedup, max N)
    every gate_every questions: dev gate, keep the best playbook that beats the empty one
    end: full dev, paired McNemar against the empty playbook

Output directory: config.yaml, state.json (resume), gen_cache.jsonl, steps.jsonl,
rules.jsonl, best_playbook.json, summary.json, report.md
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from .config import Config
from .data import DATA_DIR, Item
from .dsl import split_steps
from .evaluate import make_generator, mcnemar, predict, write_json
from .generator import Generator, summarize
from .playbook import Playbook
from .reflector import build_prompt, build_reflector
from .retrieval import is_noisy

logger = logging.getLogger(__name__)


def check_rule(rule: Optional[str], item: Item, playbook: Playbook, duplicate_jaccard: float) -> Optional[str]:
    """Why a proposed rule is rejected before any generation, or None."""
    if not rule:
        return "no_rule"
    if not 20 <= len(rule) <= 220:
        return "length"
    own = set(re.findall(r"\d{3,}", item.question + " " + item.context + " " + item.program)) - {"100", "1000"}
    if own & set(re.findall(r"\d{3,}", rule)):
        return "copies_numbers"
    if playbook.duplicate_of(rule, duplicate_jaccard):
        return "duplicate"
    return None


class Trainer:
    def __init__(self, cfg: Config, out_dir: str, gen: Generator, train: list[Item], dev: list[Item],
                 reflector=None, commit: Optional[Callable[[], None]] = None):
        self.cfg, self.out, self.gen, self.commit_fn = cfg, Path(out_dir), gen, commit
        self.out.mkdir(parents=True, exist_ok=True)
        self.reflector = reflector or build_reflector(cfg.reflector)
        rng = random.Random(cfg.seed)
        pool = [it for it in train if not is_noisy(it)]
        rng.shuffle(pool)
        self.questions = pool[: cfg.train.questions]
        self.dev = dev
        gate = list(dev)
        rng.shuffle(gate)
        self.gate = gate[: cfg.train.gate_size]
        state_path = self.out / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        self.playbook = (Playbook.from_dict(state["playbook"]) if state else Playbook(cfg.train.max_bullets))
        self.done = state.get("done", 0)
        self.best = state.get("best")                    # {"ea", "pa", "step", "playbook"} on the gate set
        self.gates = state.get("gates", [])
        self.counts = Counter(state.get("counts", {}))
        self.seconds_before = state.get("seconds", 0.0)
        self.cost_before = state.get("cost_usd", 0.0)
        self.t0 = time.time()

    # -- bookkeeping -----------------------------------------------------------
    def seconds(self) -> float:
        return self.seconds_before + time.time() - self.t0

    def commit(self) -> None:
        if self.commit_fn:
            try:
                self.commit_fn()
            except Exception as exc:                     # a failed commit must not kill a long run
                logger.warning("Volume commit failed: %s", exc)

    def save(self) -> None:
        write_json(self.out / "state.json", {
            "done": self.done, "playbook": self.playbook.to_dict(), "best": self.best, "gates": self.gates,
            "counts": dict(self.counts), "seconds": self.seconds(),
            "cost_usd": self.cost_before + self.reflector.cost_usd,
        })
        self.commit()

    def log(self, name: str, records: list[dict]) -> None:
        with (self.out / name).open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)

    # -- one batch ---------------------------------------------------------------
    def step(self, batch: list[Item]) -> None:
        k = self.cfg.train.bullets_per_question
        shown = [self.playbook.retrieve(it.question, k) for it in batch]
        preds = self.gen.run(batch, shown)
        for p in preds:
            self.playbook.record(p.bullet_ids, p.ea)
        self.counts["questions"] += len(batch)
        self.counts["correct_first_try"] += sum(p.ea for p in preds)
        self.log("steps.jsonl", [dict(p.to_dict(), raw=p.raw[:2000]) for p in preds])
        pending = [(it, p, "") for it, p in zip(batch, preds) if not p.ea]
        for round_no in range(1, self.cfg.train.rounds + 1):
            if not pending:
                return
            pending = self.verify(pending, round_no)

    def verify(self, pending: list, round_no: int) -> list:
        """Propose one rule per failure and keep those that fix it and break no neighbour. Returns the rest."""
        t = self.cfg.train
        lines = "\n".join(f"- {b.text}" for b in self.playbook.bullets) or "(chưa có)"
        rules = self.reflector.propose(pending, [build_prompt(it, p, lines, fb) for it, p, fb in pending])
        records, retry, candidates = [], [], []
        for (item, pred, _), rule in zip(pending, rules):
            why = check_rule(rule, item, self.playbook, t.duplicate_jaccard)
            if why:
                records.append({"qid": item.qid, "round": round_no, "rule": rule, "accepted": False, "why": why})
                if why != "duplicate":
                    retry.append((item, pred, why))
                continue
            candidates.append((item, pred, rule))
        # one batch: each target with its rule, each neighbour with and without it
        items, shown, spans = [], [], []
        for item, _, rule in candidates:
            near = self.gen.bank.nearest(item, t.neighbours) if self.gen.bank else []
            start = len(items)
            for q in [item] + near:
                items.append(q)
                shown.append([f"[mới] {rule}"] + self.playbook.retrieve(q.question, t.bullets_per_question - 1))
            for q in near:
                items.append(q)
                shown.append(self.playbook.retrieve(q.question, t.bullets_per_question - 1))
            spans.append((start, len(near)))
        preds = self.gen.run(items, shown)
        for (item, pred, rule), (start, n) in zip(candidates, spans):
            target, with_rule = preds[start], preds[start + 1: start + 1 + n]
            without = preds[start + 1 + n: start + 1 + 2 * n]
            broken = sum((b.ea and not a.ea) or (b.pa and not a.pa) for a, b in zip(with_rule, without))
            why = None
            if not (target.ea and target.pa):
                why = "did_not_fix"
            elif broken:
                why = f"broke_{broken}_neighbours"
            elif self.playbook.duplicate_of(rule, t.duplicate_jaccard):
                why = "duplicate"
            records.append({"qid": item.qid, "round": round_no, "rule": rule, "accepted": why is None, "why": why})
            if why is None:
                self.playbook.add(rule, self.done)
            elif why != "duplicate":
                retry.append((item, pred, why))
        for r in records:
            self.counts["rules_proposed"] += 1
            self.counts["rules_accepted" if r["accepted"] else "rejected_" + r["why"].split("_")[0]] += 1
        self.log("rules.jsonl", records)
        return retry

    # -- dev gate and the end ----------------------------------------------------------
    def gate_check(self) -> None:
        if not len(self.playbook):
            return
        k = self.cfg.train.bullets_per_question
        empty = summarize(predict(self.gen, self.gate, None, on_chunk=self.commit))
        now = summarize(predict(self.gen, self.gate, self.playbook, k, on_chunk=self.commit))
        eligible = now["pa"] >= empty["pa"] - self.cfg.train.pa_guard and now["ea"] > empty["ea"]
        better = eligible and (self.best is None or now["ea"] > self.best["ea"])
        if better:
            self.best = {"ea": now["ea"], "pa": now["pa"], "step": self.done, "playbook": self.playbook.to_dict()}
        self.gates.append({"step": self.done, "playbook_size": len(self.playbook), "ea": now["ea"], "pa": now["pa"],
                           "empty_ea": empty["ea"], "empty_pa": empty["pa"], "kept": better})
        logger.info("Gate @%d: EA %.4f (empty %.4f), PA %.4f (empty %.4f)%s", self.done, now["ea"], empty["ea"],
                    now["pa"], empty["pa"], " — kept" if better else "")

    def run(self) -> dict:
        t = self.cfg.train
        next_gate = (self.done // t.gate_every + 1) * t.gate_every
        while self.done < len(self.questions):
            if self.seconds() / 60 > t.max_minutes:
                logger.warning("Time budget of %.0f min reached at %d questions.", t.max_minutes, self.done)
                break
            batch = self.questions[self.done: self.done + t.batch_size]
            self.step(batch)
            self.done += len(batch)
            logger.info("%d/%d questions, playbook %d", self.done, len(self.questions), len(self.playbook))
            if self.done >= next_gate:
                self.gate_check()
                next_gate += t.gate_every
            self.save()
        if not self.gates or self.gates[-1]["step"] != self.done:
            self.gate_check()
            self.save()
        return self.finalize()

    def finalize(self) -> dict:
        k = self.cfg.train.bullets_per_question
        empty_preds = predict(self.gen, self.dev, None, on_chunk=self.commit)
        empty = summarize(empty_preds)
        chosen, result, mc = Playbook(self.cfg.train.max_bullets), empty, {"fixed": 0, "broken": 0, "p_value": 1.0}
        candidate_result, chosen_preds = None, empty_preds
        # With no snapshot past the gate, the last playbook is still measured, but never selected.
        candidate = Playbook.from_dict(self.best["playbook"]) if self.best else self.playbook
        if len(candidate):
            preds = predict(self.gen, self.dev, candidate, k, on_chunk=self.commit)
            candidate_result = summarize(preds)
            mc = mcnemar([p.ea for p in preds], [p.ea for p in empty_preds])
            write_json(self.out / "dev_candidate.json", [p.to_dict() for p in preds])
            if self.best and candidate_result["ea"] > empty["ea"] and candidate_result["pa"] >= empty["pa"] - self.cfg.train.pa_guard:
                chosen, result, chosen_preds = candidate, candidate_result, preds
        chosen.save(self.out / "best_playbook.json")
        write_json(self.out / "dev_empty.json", [p.to_dict() for p in empty_preds])
        # The gate picked the snapshot on self.gate, so also score the dev questions it never saw.
        seen = {it.qid for it in self.gate}
        holdout = {name: summarize([p for p in ps if p.qid not in seen])
                   for name, ps in (("empty", empty_preds), ("selected", chosen_preds),
                                    ("candidate", preds if len(candidate) else empty_preds))}
        summary = {
            "model": self.gen.model.name, "seed": self.cfg.seed, "questions": self.done,
            "dev_empty": empty, "dev_candidate": candidate_result,
            "candidate_from_gate": bool(self.best), "dev_best": result, "mcnemar": mc,
            "dev_outside_gate": holdout,
            "playbook_size": len(chosen), "gates": self.gates, "counts": dict(self.counts),
            "reflector_cost_usd": round(self.cost_before + self.reflector.cost_usd, 4),
            "tokens_in": self.gen.tokens_in, "tokens_out": self.gen.tokens_out,
            "minutes": round(self.seconds() / 60, 1), "config": self.cfg.to_dict(),
        }
        write_json(self.out / "summary.json", summary)
        report = render(summary, chosen)
        (self.out / "report.md").write_text(report, encoding="utf-8")
        print("\n" + report)
        self.commit()
        return summary


def render(s: dict, playbook: Playbook) -> str:
    def row(name, r):
        if not r:
            return f"| {name} | - | - | - |"
        return f"| {name} | {100 * r['ea']:.2f} | {100 * r['pa']:.2f} | {r['not_run']} |"

    m = s["mcnemar"]
    g = s["config"]["generator"]
    return "\n".join([
        f"# ACE-lite report: {s['model']}, seed {s['seed']}",
        "",
        f"Generator: reasoning {g['reasoning']}, {g['examples']} kNN examples, repair {g['repair']}. "
        f"{s['questions']} train questions, {s['minutes']} min, reflector ${s['reflector_cost_usd']}.",
        "",
        "## Dev",
        "| Playbook | EA | PA | Not run |",
        "|---|---:|---:|---:|",
        row("empty", s["dev_empty"]),
        row("best gate snapshot" if s["candidate_from_gate"] else "last playbook (none passed the gate)",
            s["dev_candidate"]),
        row(f"**selected ({s['playbook_size']} rules)**", s["dev_best"]),
        row(f"empty, {s['dev_outside_gate']['empty']['n']} questions outside the gate", s["dev_outside_gate"]["empty"]),
        row("selected, outside the gate", s["dev_outside_gate"]["selected"]),
        row("snapshot or last playbook, outside the gate", s["dev_outside_gate"]["candidate"]),
        "",
        f"McNemar (snapshot vs empty): fixed {m['fixed']}, broken {m['broken']}, p = {m['p_value']}",
        "",
        "## Rules",
        ", ".join(f"{k}: {v}" for k, v in sorted(s["counts"].items())),
        "",
        "## Selected playbook",
        playbook.markdown(),
        "",
    ])


def train_run(cfg: Config, out_dir: str, model=None, commit=None, data_dir: Path = DATA_DIR) -> dict:
    """Entry point of the CLI and Modal. Resumes if out_dir has state."""
    import yaml

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger().addHandler(handler)
    try:
        reflector = build_reflector(cfg.reflector)       # fail on a missing key before loading the model
        (out / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
        gen, train, dev = make_generator(cfg, out, model, data_dir)
        return Trainer(cfg, out_dir, gen, train, dev, reflector=reflector, commit=commit).run()
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
