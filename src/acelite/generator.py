"""Questions -> predictions: prompt, prompt-hash cache, one batched generation, one repair, scoring."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .config import GeneratorCfg
from .data import Item
from .dsl import ea_match, execute, extract_program, pa_match, why_rejected
from .prompts import build_messages, repair_turns
from .retrieval import ExampleBank


@dataclass
class Prediction:
    qid: str
    program: Optional[str]
    value: Optional[float]
    ea: bool
    pa: bool
    raw: str
    bullet_ids: list = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    repaired: bool = False
    truncated: bool = False
    votes: list = field(default_factory=list)       # sizes of the value groups (self-consistency)
    greedy_ea: Optional[bool] = None                # before the vote
    greedy_pa: Optional[bool] = None
    calls: int = 1                                  # generations spent on this question

    def to_dict(self) -> dict:
        return asdict(self)


def vote(cands: list[tuple]) -> tuple:
    """
    cands: (program, value, is_greedy). Majority vote on the value (EA tolerance); a tie goes to the
    group holding the greedy answer, whose program is then kept; otherwise the group's most common
    program. Returns (program, value, group sizes). With no runnable candidate: the greedy one.
    """
    groups: list[list] = []
    for program, value, greedy in cands:
        if value is None:
            continue
        group = next((g for g in groups if ea_match(value, g[0][1])), None)
        if group is None:
            groups.append(group := [])
        group.append((program, value, greedy))
    greedy = next(c for c in cands if c[2])
    if not groups:
        return greedy[0], greedy[1], []
    best = max(groups, key=lambda g: (len(g), any(m[2] for m in g)))
    sizes = sorted((len(g) for g in groups), reverse=True)
    if any(m[2] for m in best):
        return greedy[0], greedy[1], sizes
    programs = [m[0] for m in best]
    program = max(programs, key=programs.count)
    return program, next(m[1] for m in best if m[0] == program), sizes


class Cache:
    """Append-only JSONL keyed by hash(model, settings, prompt): safe on a Modal volume, resumable."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.data: dict[str, list] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    k, v = json.loads(line)
                    self.data[k] = v
                except (json.JSONDecodeError, ValueError):
                    continue

    def add(self, entries: list[tuple[str, list]]) -> None:
        self.data.update(entries)
        if self.path and entries:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.writelines(json.dumps([k, v], ensure_ascii=False) + "\n" for k, v in entries)


class Generator:
    def __init__(self, model, cfg: GeneratorCfg, bank: Optional[ExampleBank] = None, cache: Optional[Cache] = None):
        self.model, self.cfg, self.bank = model, cfg, bank
        self.cache = cache or Cache(None)
        self.tokens_in = self.tokens_out = 0

    def _generate(self, prompts: list[str], max_tokens: int) -> list[tuple[str, int, int]]:
        keys = [hashlib.sha256(json.dumps([self.model.name, max_tokens, self.cfg.temperature, p]).encode()).hexdigest()
                for p in prompts]
        missing = {k: p for k, p in zip(keys, prompts) if k not in self.cache.data}
        if missing:
            outs = self.model.generate(list(missing.values()), max_tokens, self.cfg.temperature)
            self.tokens_in += sum(o[1] for o in outs)
            self.tokens_out += sum(o[2] for o in outs)
            self.cache.add([(k, list(o)) for k, o in zip(missing, outs)])
        return [tuple(self.cache.data[k]) for k in keys]

    def run(self, items: list[Item], bullets: Optional[list[list]] = None) -> list[Prediction]:
        """bullets[i]: the playbook Bullets (or rule strings) shown for items[i]."""
        if not items:
            return []
        c = self.cfg
        thinking = c.reasoning == "think"
        cap = c.max_tokens_think if thinking else c.max_tokens
        bullets = bullets or [[] for _ in items]
        rendered = [[b if isinstance(b, str) else b.render() for b in bs] for bs in bullets]
        messages = [
            build_messages(it.context, it.question, c.reasoning,
                           self.bank.block(it) if self.bank else "", rs or None, c.prompt)
            for it, rs in zip(items, rendered)
        ]
        outs = self._generate([self.model.prompt(m, thinking) for m in messages], cap)
        preds = []
        for it, bs, (raw, tin, tout) in zip(items, bullets, outs):
            truncated = tout >= cap
            cut_thought = thinking and truncated and "</think>" not in raw   # any formula there is a draft
            program = None if cut_thought else extract_program(raw)
            preds.append(self._score(it, program, raw, [b.id for b in bs if not isinstance(b, str)], tin, tout,
                                     truncated))
        if c.repair:
            self._repair(items, messages, preds)
        if c.samples > 1:
            self._vote(items, [self.model.prompt(m, thinking) for m in messages], preds, thinking, cap)
        return preds

    def _samples(self, prompts: list[str], k: int, cap: int) -> list[list[tuple]]:
        """k sampled answers per prompt, cached per (prompt, sample index)."""
        t = self.cfg.sample_temperature
        keys = [[hashlib.sha256(json.dumps([self.model.name, cap, t, p, j]).encode()).hexdigest() for j in range(k)]
                for p in prompts]
        missing = [(key, p) for p, ks in zip(prompts, keys) for key in ks if key not in self.cache.data]
        if missing:
            outs = self.model.generate([p for _, p in missing], cap, t)
            self.tokens_in += sum(o[1] for o in outs)
            self.tokens_out += sum(o[2] for o in outs)
            self.cache.add([(key, list(o)) for (key, _), o in zip(missing, outs)])
        return [[tuple(self.cache.data[key]) for key in ks] for ks in keys]

    def _vote(self, items, prompts, preds: list[Prediction], thinking: bool, cap: int) -> None:
        """
        Majority vote over executed values; a tie goes to the greedy answer, whose program is kept if it wins.
        With early_stop = m, m answers are sampled first and the remaining ones only for the questions where
        one of those m does not equal the greedy value.
        """
        k = self.cfg.samples - 1
        first = self.cfg.early_stop if 0 < self.cfg.early_stop < k else k

        def run(it, raw, tout):
            cut = thinking and tout >= cap and "</think>" not in raw
            program = None if cut else extract_program(raw)
            return program, execute(program, it.table) if program else None

        drawn = self._samples(prompts, first, cap)
        if first < k:
            split = [i for i, (it, p, outs) in enumerate(zip(items, preds, drawn))
                     if p.value is None or not all(v is not None and ea_match(v, p.value)
                                                   for v in (run(it, raw, tout)[1] for raw, _, tout in outs))]
            for i, outs in zip(split, self._samples([prompts[i] for i in split], k, cap)):
                drawn[i] = outs
        for it, p, outs in zip(items, preds, drawn):
            p.greedy_ea, p.greedy_pa = p.ea, p.pa
            cands = [(p.program, p.value, True)]
            for raw, tin, tout in outs:
                p.tokens_in += tin
                p.tokens_out += tout
                p.calls += 1
                cands.append((*run(it, raw, tout), False))
            program, value, p.votes = vote(cands)
            if program == p.program:
                continue                                # the greedy answer won: nothing changes
            p.program, p.value = program, value
            p.ea, p.pa = ea_match(p.value, it.gold_val), pa_match(program, it.program)

    def _score(self, item: Item, program, raw, ids, tin, tout, truncated) -> Prediction:
        value = execute(program, item.table) if program else None
        return Prediction(item.qid, program, value, ea_match(value, item.gold_val), pa_match(program, item.program),
                          raw, ids, tin, tout, truncated=truncated)

    def _repair(self, items, messages, preds: list[Prediction]) -> None:
        todo = [i for i, p in enumerate(preds) if p.value is None]
        if not todo:
            return
        prompts = [self.model.prompt(messages[i] + repair_turns(preds[i].program, why_rejected(preds[i].program)), False)
                   for i in todo]
        for i, (raw, tin, tout) in zip(todo, self._generate(prompts, self.cfg.max_tokens)):
            p, it = preds[i], items[i]
            p.tokens_in += tin
            p.tokens_out += tout
            p.calls += 1
            program = extract_program(raw)
            value = execute(program, it.table) if program else None
            if value is None:
                continue                                        # keep the original answer
            p.program, p.value, p.repaired = program, value, True
            p.raw += "\n\n=== SỬA ===\n" + raw
            p.ea, p.pa = ea_match(value, it.gold_val), pa_match(program, it.program)


def summarize(preds: list[Prediction]) -> dict:
    n = len(preds) or 1
    return {"n": len(preds), "ea": sum(p.ea for p in preds) / n, "pa": sum(p.pa for p in preds) / n,
            "no_program": sum(not p.program for p in preds), "not_run": sum(p.value is None for p in preds),
            "repaired": sum(p.repaired for p in preds), "truncated": sum(p.truncated for p in preds),
            "avg_tokens_out": sum(p.tokens_out for p in preds) / n,
            "avg_tokens_in": sum(p.tokens_in for p in preds) / n, "avg_calls": sum(p.calls for p in preds) / n,
            "greedy_ea": sum(p.ea if p.greedy_ea is None else p.greedy_ea for p in preds) / n,
            "greedy_pa": sum(p.pa if p.greedy_pa is None else p.greedy_pa for p in preds) / n,
            "unanimous": sum(len(p.votes) == 1 for p in preds) / n}
