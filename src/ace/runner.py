"""
ace/runner.py — Batched generation and scoring for the inner loop.

Every generator call in EvoACE (training step, verify re-runs, both A/B arms,
lift runs, dev evaluation) goes through `Runner.run`, which:

1. retrieves bullets per question (or takes the ones given),
2. renders the EvoACE message layout (executor/prompts.build_messages),
3. looks every prompt up in a prompt-hash cache and sends only the misses to
   the model in ONE generate_batch call,
4. extracts, executes and scores each program (EA, PA, outcome).

The cache is keyed by hash(prompt, sampling settings, model), not by
(strategy, question): the "without" arm of every A/B and most lift runs are
cache hits.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from src.evaluator.metrics import (
    count_ops,
    ea_match,
    execute_program,
    extract_program,
    gold_value,
    outcome,
    pa_match,
    plan_family,
)
from src.executor.prompts import REASONING_MODES, build_messages
from src.strategy.models import CoTFormat, Strategy

from .playbook import Bullet, Playbook
from .repair import repair_turns
from .retrieval import BulletRetriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data items
# ---------------------------------------------------------------------------

@dataclass
class Item:
    qid: str
    question: str
    context: str
    table: list
    gold_program: str = ""
    exe_ans: str = ""
    gold_val: Optional[float] = None
    n_steps: int = 0
    family: str = ""
    cluster: str = ""          # training only (reads gold)

    @property
    def has_gold(self) -> bool:
        return bool(self.gold_program) or self.gold_val is not None


def items_from_rows(rows, clusters=None) -> list[Item]:
    """Flattened rows from src.data (keys: id, context, question, answer, exe_ans, table)."""
    out = []
    for idx, r in enumerate(rows):
        gold = r.get("answer") or ""
        exe = r.get("exe_ans") or ""
        table = r.get("table") or []
        item = Item(
            qid=str(r.get("id", idx)),
            question=r.get("question") or "",
            context=r.get("context") or "",
            table=table,
            gold_program=gold,
            exe_ans=str(exe),
            gold_val=gold_value(exe, gold, table) if (gold or exe) else None,
            n_steps=count_ops(gold),
            family=plan_family(gold) if gold else "",
        )
        if clusters is not None and gold:
            item.cluster = clusters.assign(item.question, gold)
        out.append(item)
    return out


@dataclass
class Prediction:
    qid: str
    program: Optional[str]
    value: Optional[float]
    ea: bool
    pa: bool
    outcome: str
    raw: str
    bullet_ids: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    truncated: bool = False       # output reached the token cap
    repaired: bool = False        # the program did not run and was rewritten once

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Request:
    item: Item
    bullets: list[str] = field(default_factory=list)       # rendered bullet lines
    bullet_ids: list[str] = field(default_factory=list)
    train_examples: list[tuple[str, str]] = field(default_factory=list)
    examples_block: str = ""       # retrieved train examples (ace/examples.py)


# ---------------------------------------------------------------------------
# Prompt-hash cache (append-only JSONL: safe on a Modal volume, resumable)
# ---------------------------------------------------------------------------

class GenCache:
    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        if self.path and self.path.exists():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        self._data[rec["k"]] = rec["v"]
                    except (json.JSONDecodeError, KeyError):
                        continue
            logger.info("Loaded %d cached generations from %s", len(self._data), self.path)

    @staticmethod
    def key(prompt: str, settings: dict) -> str:
        h = hashlib.sha256()
        h.update(prompt.encode("utf-8"))
        h.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
        return h.hexdigest()

    def get(self, key: str) -> Optional[dict]:
        v = self._data.get(key)
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    def put_many(self, entries: list[tuple[str, dict]]) -> None:
        if not entries:
            return
        with self._lock:
            for k, v in entries:
                self._data[k] = v
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    for k, v in entries:
                        fh.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._data)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"entries": len(self._data), "hits": self.hits, "misses": self.misses,
                "hit_rate": (self.hits / total) if total else 0.0}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

class Runner:
    def __init__(
        self,
        model,
        scaffold: Strategy,
        retriever: BulletRetriever,
        cache: Optional[GenCache] = None,
        max_new_tokens: int = 256,
        max_new_tokens_cot: int = 4096,
        repetition_penalty: float = 1.0,
        ea_tolerance: float = 1e-4,
        reasoning: str = "none",
        max_new_tokens_brief: int = 1024,
        temperature: Optional[float] = None,
        examples=None,
        repair: bool = False,
    ):
        """examples: an ace.examples.ExampleBank; when set, every question gets its k nearest train examples."""
        if reasoning not in REASONING_MODES:
            raise ValueError(f"reasoning must be one of {REASONING_MODES}, not {reasoning!r}")
        self.model = model
        self.scaffold = scaffold
        self.retriever = retriever
        self.cache = cache
        self.max_new_tokens = max_new_tokens
        self.max_new_tokens_cot = max_new_tokens_cot
        self.max_new_tokens_brief = max_new_tokens_brief
        self.repetition_penalty = repetition_penalty
        self.ea_tolerance = ea_tolerance
        self.reasoning = reasoning
        self.temperature = temperature
        self.examples = examples
        self.repair = repair
        self.generated_tokens_in = 0
        self.generated_tokens_out = 0
        self.generation_calls = 0
        self.generation_seconds = 0.0

    @property
    def mode(self) -> str:
        """cot_json (a CoT scaffold's own JSON format) or the configured reasoning: none | brief | think."""
        return "cot_json" if self.scaffold.cot_format != CoTFormat.NONE else self.reasoning

    @property
    def cot(self) -> bool:
        """Thinking mode on (the chat template opens <think>)."""
        return self.mode in ("cot_json", "think")

    @property
    def token_cap(self) -> int:
        if self.cot:
            return self.max_new_tokens_cot
        return self.max_new_tokens_brief if self.mode == "brief" else self.max_new_tokens

    def _settings(self) -> dict:
        s = {
            "model": getattr(self.model, "model_name_or_path", "unknown"),
            "max_new_tokens": self.token_cap,
            "repetition_penalty": self.repetition_penalty,
            "temperature": self.temperature if self.temperature is not None else getattr(self.model, "temperature", 0.0),
            "cot": self.cot,
        }
        if self.mode in ("brief", "think"):
            s["reasoning"] = self.mode  # the old key set is kept for "none", so existing caches still hit
        return s

    # -- request builders ------------------------------------------------
    def request_for(
        self,
        item: Item,
        playbook: Optional[Playbook],
        forced: Optional[str] = None,
        exclude: Optional[set[str]] = None,
        update_counts: bool = False,
        train_examples: Optional[list[tuple[str, str]]] = None,
    ) -> Request:
        """
        Bullets for one question: `forced` (a candidate rule, shown first) plus
        retrieved playbook bullets up to the scaffold's max_bullets.
        """
        cfg = self.scaffold.retrieval_config
        bullets: list[str] = []
        ids: list[str] = []
        if forced:
            bullets.append(f"[mới] {forced}")
            ids.append("candidate")
        if playbook is not None and cfg.enabled and len(playbook):
            limit = cfg.max_bullets - len(bullets)
            got: list[Bullet] = self.retriever.retrieve(
                item.question, playbook, cfg, update_counts=update_counts, exclude=exclude, limit=limit
            )
            bullets += [b.render() for b in got]
            ids += [b.id for b in got]
        if self.examples is not None:
            # Retrieved examples replace the training-only multi-step few-shot, so every
            # arm (training, verify, A/B, lift, dev, control) sees the same examples.
            return Request(item=item, bullets=bullets, bullet_ids=ids, examples_block=self.examples.block(item))
        return Request(item=item, bullets=bullets, bullet_ids=ids, train_examples=train_examples or [])

    def messages(self, req: Request) -> list[dict]:
        return build_messages(
            self.scaffold,
            req.item.context,
            req.item.question,
            bullets=req.bullets or None,
            train_examples=req.train_examples or None,
            reasoning=self.reasoning,
            examples_block=req.examples_block,
        )

    def render(self, req: Request) -> str:
        return self.model.format_prompt(messages=self.messages(req), enable_thinking=self.cot)

    # -- execution -----------------------------------------------------------
    def _generate(self, prompts: list[str], settings: dict) -> list[dict]:
        """Cache-backed generation: only prompts not seen before reach the model, in one batch."""
        keys = [GenCache.key(p, settings) for p in prompts]
        outputs: list[Optional[dict]] = [None] * len(prompts)
        miss_idx: list[int] = []
        seen: dict[str, int] = {}
        for i, k in enumerate(keys):
            hit = self.cache.get(k) if self.cache is not None else None
            if hit is not None:
                outputs[i] = dict(hit, cached=True)
            elif k in seen:
                continue  # duplicate prompt in this batch: filled below
            else:
                seen[k] = i
                miss_idx.append(i)
        if miss_idx:
            t0 = time.time()
            kwargs = {"temperature": self.temperature} if self.temperature is not None else {}
            gens = self.model.generate_batch(
                [prompts[i] for i in miss_idx],
                cot_format=settings["cot"],
                max_new_tokens=settings["max_new_tokens"],
                repetition_penalty=self.repetition_penalty,
                **kwargs,
            )
            self.generation_seconds += time.time() - t0
            self.generation_calls += 1
            new_entries = []
            for i, g in zip(miss_idx, gens):
                rec = {"raw": g.raw_output, "in": g.input_tokens, "out": g.output_tokens}
                outputs[i] = dict(rec, cached=False)
                self.generated_tokens_in += g.input_tokens
                self.generated_tokens_out += g.output_tokens
                new_entries.append((keys[i], rec))
            if self.cache is not None:
                self.cache.put_many(new_entries)
        for i, k in enumerate(keys):
            if outputs[i] is None:
                outputs[i] = dict(outputs[seen[k]], cached=True)
        return outputs

    def run(self, requests: list[Request]) -> list[Prediction]:
        if not requests:
            return []
        outputs = self._generate([self.render(r) for r in requests], self._settings())
        preds = [self._score(r, o) for r, o in zip(requests, outputs)]
        if self.repair:
            self._repair(requests, preds)
        return preds

    def _repair(self, requests: list[Request], preds: list[Prediction]) -> None:
        """One rewrite for every program that does not execute (ace/repair.py); kept only if it runs."""
        todo = [i for i, p in enumerate(preds) if p.value is None]
        if not todo:
            return
        prompts = [
            self.model.format_prompt(
                messages=self.messages(requests[i]) + repair_turns(preds[i].program, requests[i].item.table),
                enable_thinking=False,
            )
            for i in todo
        ]
        settings = dict(self._settings(), max_new_tokens=self.max_new_tokens_brief, cot=False, repair=True)
        for i, out in zip(todo, self._generate(prompts, settings)):
            item, pred = requests[i].item, preds[i]
            pred.input_tokens += out.get("in", 0)
            pred.output_tokens += out.get("out", 0)
            program = extract_program(out.get("raw", ""))
            value = execute_program(program, item.table) if program else None
            if value is None:
                continue
            pred.program, pred.value, pred.repaired = program, value, True
            pred.raw = pred.raw + "\n\n=== SỬA ===\n" + out.get("raw", "")
            pred.ea = ea_match(value, item.gold_val, self.ea_tolerance) if item.gold_val is not None else False
            pred.pa = pa_match(program, item.gold_program) if item.gold_program else False
            pred.outcome = outcome(pred.ea, pred.pa)

    def _score(self, req: Request, out: dict) -> Prediction:
        raw = out.get("raw", "")
        truncated = out.get("out", 0) >= self.token_cap
        if self.mode == "think" and truncated and "</think>" not in raw:
            program = None  # cut off while thinking: any formula in the text is a draft, not an answer
        else:
            program = extract_program(raw)
        value = execute_program(program, req.item.table) if program else None
        ea = ea_match(value, req.item.gold_val, self.ea_tolerance) if req.item.gold_val is not None else False
        pa = pa_match(program, req.item.gold_program) if req.item.gold_program else False
        return Prediction(
            qid=req.item.qid,
            program=program,
            value=value,
            ea=ea,
            pa=pa,
            outcome=outcome(ea, pa),
            raw=raw,
            bullet_ids=list(req.bullet_ids),
            input_tokens=out.get("in", 0),
            output_tokens=out.get("out", 0),
            cached=bool(out.get("cached")),
            truncated=truncated,
        )

    # -- convenience -----------------------------------------------------------
    def evaluate(
        self,
        items: list[Item],
        playbook: Optional[Playbook],
        exclude: Optional[set[str]] = None,
    ) -> list[Prediction]:
        """Evaluate a split with a playbook (None or empty = control). No count updates."""
        reqs = [self.request_for(it, playbook, exclude=exclude) for it in items]
        return self.run(reqs)

    def stats(self) -> dict:
        return {
            "generation_calls": self.generation_calls,
            "generation_seconds": round(self.generation_seconds, 2),
            "tokens_in": self.generated_tokens_in,
            "tokens_out": self.generated_tokens_out,
            "cache": self.cache.stats() if self.cache is not None else None,
        }


def summarize(preds: list[Prediction], items: Optional[list[Item]] = None) -> dict:
    """EA, PA, outcome distribution, and EA by plan family / step bucket when items are given."""
    n = len(preds)
    if n == 0:
        return {"n": 0, "ea": 0.0, "pa": 0.0, "outcomes": {}, "no_program": 0}
    out = {
        "n": n,
        "ea": sum(p.ea for p in preds) / n,
        "pa": sum(p.pa for p in preds) / n,
        "outcomes": {},
        "no_program": sum(1 for p in preds if not p.program),
        "exec_fail": sum(1 for p in preds if p.program and p.value is None),
        "truncated": sum(1 for p in preds if p.truncated),
        "repaired": sum(1 for p in preds if p.repaired),
        "avg_output_tokens": sum(p.output_tokens for p in preds) / n,
    }
    for p in preds:
        out["outcomes"][p.outcome] = out["outcomes"].get(p.outcome, 0) + 1
    if items is not None:
        by_id = {it.qid: it for it in items}
        fam: dict[str, list[int]] = {}
        steps: dict[str, list[int]] = {}
        plan_ok = 0
        for p in preds:
            it = by_id.get(p.qid)
            if it is None:
                continue
            f = it.family or "UNKNOWN"
            fam.setdefault(f, [0, 0])
            fam[f][0] += int(p.ea)
            fam[f][1] += 1
            b = str(it.n_steps) if it.n_steps < 5 else "5+"
            steps.setdefault(b, [0, 0])
            steps[b][0] += int(p.ea)
            steps[b][1] += 1
            plan_ok += int(plan_family(p.program) == it.family)
        out["ea_by_family"] = {k: round(v[0] / v[1], 4) for k, v in sorted(fam.items())}
        out["count_by_family"] = {k: v[1] for k, v in sorted(fam.items())}
        out["ea_by_steps"] = {k: round(v[0] / v[1], 4) for k, v in sorted(steps.items())}
        out["plan_accuracy"] = plan_ok / n
    return out
