"""
ace/loop.py — One inner ACE pass under a frozen scaffold (train only).

Per mini-batch of B training questions (B = 1 reproduces ACE exactly):

    1. one generate_batch call for the batch (bullets retrieved per question)
    2. score; diagnose every EA failure (gold-based, training only)
    3. Verify-Iterate, batched: one reflector call per round for all open
       failures, one generate call per round for all rules that pass the gate
    4. curator: S0-S2 per candidate, S3 A/B for all survivors in ONE generate
       call (both arms), then S4 dedup + insert sequentially in a fixed order
    5. append traces (steps.jsonl, curator.jsonl, reflector_calls.jsonl),
       save playbook + state, commit the Modal volume every N batches

Maintenance every `eval_every` processed questions: dev evaluation, bullet
lift on held-out TRAIN questions, Tier-1 promotion, ablation, budget
eviction, checkpoints (composite / EA-strict / PA) and early stop.

Trade-off of B > 1: questions in a batch do not see rules admitted for
earlier questions in the same batch, and A/B runs against the pre-batch
playbook. Dedup still sees rules admitted earlier in the batch.

A pass resumes from state.json: the playbook, curator state, counters and
the processed question ids are restored and finished questions are skipped.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from src.evaluator.metrics import ea_match, execute_program, plan_family
from src.executor.helpers import classify_question_type

from .clusters import ClusterSet
from .curator import Candidate, Curator
from .diagnosis import diagnose
from .gate import quality_gate
from .playbook import Playbook
from .reflector import InnerReflector, ReflectCase, build_reflect_prompt, find_counterfactuals
from .retrieval import SentenceTransformerEmbedder
from .runner import Item, Prediction, Runner, summarize
from .text import word_jaccard

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data selection
# ---------------------------------------------------------------------------

def _bucket(n_steps: int) -> str:
    return str(n_steps) if n_steps < 5 else "5+"


def gold_reproduces(item: Item, tol: float = 1e-4) -> bool:
    value = execute_program(item.gold_program, item.table)
    return ea_match(value, item.gold_val, tol)


def stratified_slice(items: list[Item], strata: dict, total: int, seed: int) -> list[Item]:
    """Sample `total` items stratified by gold step count; small buckets are taken whole and the rest refilled."""
    rng = random.Random(seed)
    by_bucket: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_bucket[_bucket(it.n_steps)].append(it)
    for b in by_bucket.values():
        rng.shuffle(b)
    want_total = sum(strata.values()) or 1
    targets = {b: int(round(n * total / want_total)) for b, n in strata.items()}
    picked: list[Item] = []
    for b, n in targets.items():
        take = by_bucket.get(b, [])[:n]
        picked += take
        by_bucket[b] = by_bucket.get(b, [])[len(take):]
    # Refill from the largest remaining buckets.
    while len(picked) < min(total, len(items)):
        rest = sorted((b for b in by_bucket if by_bucket[b]), key=lambda b: -len(by_bucket[b]))
        if not rest:
            break
        picked.append(by_bucket[rest[0]].pop())
    picked = picked[:total]
    rng.shuffle(picked)
    return picked


def split_train(all_items: list[Item], cfg, seed: int) -> tuple[list[Item], list[Item]]:
    """(slice for the inner loop, held-out train questions for lift). Disjoint."""
    usable = [it for it in all_items if it.gold_program and it.gold_val is not None]
    if cfg.data.skip_gold_mismatch:
        before = len(usable)
        usable = [it for it in usable if gold_reproduces(it)]
        if before != len(usable):
            logger.info("Skipped %d training questions whose gold program does not reproduce exe_ans.", before - len(usable))
    rng = random.Random(seed + 1)
    shuffled = list(usable)
    rng.shuffle(shuffled)
    holdout = shuffled[: cfg.data.holdout_size]
    hold_ids = {it.qid for it in holdout}
    pool = [it for it in usable if it.qid not in hold_ids]
    train_slice = stratified_slice(pool, cfg.data.strata, cfg.data.train_slice, seed)
    return train_slice, holdout


def stratified_subset(items: list[Item], n: int, seed: int) -> list[Item]:
    """A subset of size n spread over step buckets (for lift measurements)."""
    if n >= len(items):
        return list(items)
    rng = random.Random(seed)
    by_bucket: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        by_bucket[_bucket(it.n_steps)].append(it)
    for b in by_bucket.values():
        rng.shuffle(b)
    out: list[Item] = []
    order = sorted(by_bucket)
    while len(out) < n:
        progressed = False
        for b in order:
            if by_bucket[b] and len(out) < n:
                out.append(by_bucket[b].pop())
                progressed = True
        if not progressed:
            break
    return out


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class PassState:
    step: int = 0                                   # processed training questions
    batches: int = 0
    processed: list[str] = field(default_factory=list)
    solved: list[str] = field(default_factory=list)  # qids answered correctly (EA and PA)
    failed: list[list[str]] = field(default_factory=list)  # [qid, diagnosis]
    diag_counts: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)
    next_maintenance: int = 0
    maintenance_rounds: int = 0
    evals_without_improvement: int = 0
    best: dict = field(default_factory=dict)        # checkpoint name -> scores
    empty_dev: Optional[dict] = None                # control: same scaffold, empty playbook
    early_stopped: bool = False
    finished: bool = False
    yields: dict = field(default_factory=lambda: {"failures": 0, "reflector_rules": 0, "gate_pass": 0,
                                                  "verified": 0, "ab_pass": 0, "admitted": 0, "unfixed": 0})
    unfixed: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    seconds: float = 0.0

    def save(self, path: Path, curator_state: dict) -> None:
        d = asdict(self)
        d["curator"] = curator_state
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> tuple["PassState", dict]:
        d = json.loads(path.read_text(encoding="utf-8"))
        curator_state = d.pop("curator", {})
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known}), curator_state


def _append_jsonl(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _truncate_jsonl(path: Path, max_step: int) -> None:
    """On resume, drop trace lines written after the last saved state."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("step", 0) <= max_step:
            keep.append(line)
    path.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

@dataclass
class _Open:
    """A failure going through Verify-Iterate."""
    item: Item
    pred: Prediction
    diagnosis: str
    retrieved: list[str]
    counterfactuals: list[tuple[str, str]]
    feedback: Optional[dict] = None
    earlier: list[str] = field(default_factory=list)
    rounds: int = 0
    pending_rule: Optional[str] = None
    pending_error_type: str = ""
    done: bool = False
    verified_rule: Optional[str] = None
    error_type: str = ""
    reason: str = ""


class InnerPass:
    def __init__(
        self,
        cfg,
        runner: Runner,
        reflector: InnerReflector,
        clusters: ClusterSet,
        playbook: Playbook,
        train_items: list[Item],
        holdout_items: list[Item],
        dev_items: list[Item],
        out_dir: Path,
        outer_iter: int = 0,
        commit: Optional[Callable[[], None]] = None,
    ):
        self.cfg = cfg
        self.runner = runner
        self.reflector = reflector
        self.clusters = clusters
        self.playbook = playbook
        self.train = train_items
        self.by_qid = {it.qid: it for it in train_items}
        self.holdout = holdout_items
        self.dev = dev_items
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.outer_iter = outer_iter
        self.commit = commit
        self.curator = Curator(cfg, clusters, log_path=self.out / "curator.jsonl")
        self.state = PassState(next_maintenance=cfg.schedule.eval_every)
        self.embedder = runner.retriever.embedder
        self.lift_items = stratified_subset(holdout_items if cfg.maintenance.lift_split == "holdout" else dev_items,
                                            cfg.maintenance.lift_size, cfg.run.seed)
        self.train_preds: dict[str, dict] = {}
        self._resume()

    # -- persistence -------------------------------------------------------------
    @property
    def state_path(self) -> Path:
        return self.out / "state.json"

    def _resume(self) -> None:
        if not self.state_path.exists():
            return
        self.state, cur = PassState.load(self.state_path)
        self.curator.load_state(cur)
        if (self.out / "playbook_meta.json").exists():
            self.playbook = Playbook.load(self.out)
        for name in ("steps.jsonl", "curator.jsonl", "reflector_calls.jsonl", "maintenance.jsonl"):
            _truncate_jsonl(self.out / name, self.state.step)
        steps = self.out / "steps.jsonl"
        if steps.exists():
            for line in steps.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.train_preds[rec["qid"]] = rec
        logger.info("Resumed inner pass at step %d (%d bullets, finished=%s).",
                    self.state.step, len(self.playbook), self.state.finished)

    def _checkpoint(self, force_commit: bool = False) -> None:
        self.state.seconds = time.time() - self.state.started_at
        self.playbook.save(self.out)
        self.state.save(self.state_path, self.curator.state())
        if self.commit and (force_commit or self.state.batches % max(1, self.cfg.schedule.commit_every_batches) == 0):
            try:
                self.commit()
            except Exception as exc:  # a failed commit must not kill a long run
                logger.warning("Volume commit failed: %s", exc)

    # -- helpers ------------------------------------------------------------------
    def _train_examples(self, item: Item) -> list[tuple[str, str]]:
        g = self.cfg.generation
        if not g.train_fewshot or item.n_steps < g.train_fewshot_min_steps:
            return []
        k = 2 if item.n_steps == 3 else 3
        solved = set(self.state.solved)
        pool = [it for it in self.train if it.qid != item.qid and
                (it.n_steps == item.n_steps or (item.n_steps >= 4 and it.n_steps >= 4))]
        if not pool:
            return []
        if self.embedder is not None:
            qv = self.embedder.encode([item.question])[0]
            sims = self.embedder.encode([p.question for p in pool]) @ qv
        else:
            sims = [0.0] * len(pool)
        threshold = 0.4 if isinstance(self.embedder, SentenceTransformerEmbedder) else -math.inf
        ranked = sorted(zip(pool, sims), key=lambda x: (x[0].qid not in solved, -float(x[1]), x[0].qid))
        return [(p.question, p.gold_program) for p, s in ranked if float(s) >= threshold][:k]

    def _solved_items(self) -> list[Item]:
        return [self.by_qid[q] for q in self.state.solved if q in self.by_qid]

    def _failed_pool(self) -> list[tuple[Item, str]]:
        return [(self.by_qid[q], d) for q, d in self.state.failed if q in self.by_qid]

    # -- main loop ---------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        if self.state.empty_dev is None and cfg.maintenance.dev_eval and self.dev:
            # Same subset as the maintenance evals, so the PA guard compares like with like.
            mc = cfg.maintenance
            dev_items = self.dev[: mc.dev_size] if mc.dev_size else self.dev
            preds = self.runner.evaluate(dev_items, None)
            self.state.empty_dev = summarize(preds, dev_items)
            self._seed_checkpoints()
            logger.info("[inner %d] control (empty playbook) dev EA=%.4f PA=%.4f",
                        self.outer_iter, self.state.empty_dev["ea"], self.state.empty_dev["pa"])
            self._checkpoint()
        queue = [it for _ in range(cfg.schedule.epochs) for it in self.train]
        # With several epochs a question can come back; track by (epoch, qid).
        pending = []
        seen: Counter = Counter(self.state.processed)
        for it in queue:
            if seen[it.qid] > 0:
                seen[it.qid] -= 1
                continue
            pending.append(it)
        B = max(1, cfg.schedule.batch_size)
        if not self.state.finished:
            for start in range(0, len(pending), B):
                if self.state.early_stopped:
                    break
                batch = pending[start : start + B]
                t0 = time.time()
                self._process_batch(batch)
                logger.info(
                    "[inner %d] step %d/%d | playbook=%d | batch %.1fs | yields=%s",
                    self.outer_iter, self.state.step, len(queue), len(self.playbook), time.time() - t0,
                    self.state.yields,
                )
                if self.state.step >= self.state.next_maintenance:
                    self._maintenance()
                    while self.state.next_maintenance <= self.state.step:
                        self.state.next_maintenance += cfg.schedule.eval_every
                self._checkpoint()
            if not self.state.early_stopped or self.state.maintenance_rounds == 0:
                self._maintenance(final=True)
            if cfg.maintenance.final_prune:
                self._final_prune()
            self.state.finished = True
            self._checkpoint(force_commit=True)
        return self._finish()

    def _process_batch(self, batch: list[Item]) -> None:
        cfg = self.cfg
        reqs = [
            self.runner.request_for(it, self.playbook, update_counts=True, train_examples=self._train_examples(it))
            for it in batch
        ]
        preds = self.runner.run(reqs)
        step_records = []
        opens: list[_Open] = []
        for it, req, p in zip(batch, reqs, preds):
            self.state.step += 1
            self.state.processed.append(it.qid)
            self.state.outcomes[p.outcome] = self.state.outcomes.get(p.outcome, 0) + 1
            rec = {
                "step": self.state.step, "outer_iter": self.outer_iter, "qid": it.qid, "cluster": it.cluster,
                "family": it.family, "n_steps": it.n_steps, "question": it.question, "gold": it.gold_program,
                "gold_val": it.gold_val, "program": p.program, "value": p.value, "ea": p.ea, "pa": p.pa,
                "outcome": p.outcome, "pred_family": plan_family(p.program), "bullet_ids": p.bullet_ids,
                "train_examples": len(req.train_examples), "tokens_in": p.input_tokens,
                "tokens_out": p.output_tokens, "cached": p.cached, "diagnosis": None, "verify": None,
            }
            if p.outcome == "correct":
                self.state.solved.append(it.qid)
            if not p.ea:
                diag = diagnose(p.program, p.value, it.gold_program, it.gold_val)
                rec["diagnosis"] = diag
                self.state.failed.append([it.qid, diag])
                self.state.diag_counts[diag] = self.state.diag_counts.get(diag, 0) + 1
                self.state.yields["failures"] += 1
                cf = []
                if len(self.state.processed) >= cfg.reflector.counterfactual_min_processed:
                    cf = find_counterfactuals(it, self._solved_items(), self.embedder, cfg.reflector.max_counterfactuals)
                opens.append(_Open(item=it, pred=p, diagnosis=diag, retrieved=list(req.bullets), counterfactuals=cf))
            step_records.append(rec)

        candidates = self._verify_iterate(opens)
        admitted = self._curate(candidates)

        by_qid = {r["qid"]: r for r in step_records}
        for o in opens:
            by_qid[o.item.qid]["verify"] = {
                "rounds": o.rounds, "verified": o.verified_rule is not None, "rule": o.verified_rule or (o.earlier[-1] if o.earlier else None),
                "reason": o.reason, "admitted": admitted.get(o.item.qid),
            }
        for r in step_records:
            self.train_preds[r["qid"]] = r
        _append_jsonl(self.out / "steps.jsonl", step_records)
        self.state.batches += 1

    # -- Verify-Iterate (batched across the failures of a mini-batch) ---------------
    def _verify_iterate(self, opens: list[_Open]) -> list[Candidate]:
        cfg = self.cfg
        step = self.state.step
        for rnd in range(cfg.verify.rounds):
            active = [o for o in opens if not o.done]
            if not active:
                break
            prompts, meta = [], []
            for o in active:
                case = ReflectCase(item=o.item, pred=o.pred, diagnosis=o.diagnosis, retrieved=o.retrieved,
                                   counterfactuals=o.counterfactuals, feedback=o.feedback, round_idx=rnd, step=step)
                prompts.append(build_reflect_prompt(case, self.playbook, self.clusters, cfg.reflector))
                meta.append({"step": step, "outer_iter": self.outer_iter, "qid": o.item.qid, "round": rnd,
                             "diagnosis": o.diagnosis, "cluster": o.item.cluster})
            outs = self.reflector.reflect(prompts, meta)
            to_rerun: list[_Open] = []
            for o, out in zip(active, outs):
                o.rounds = rnd + 1
                if out is None or not out.get("new_strategy"):
                    o.done, o.reason = True, "reflector returned no rule"
                    continue
                if rnd == 0:
                    self.playbook.apply_tags(out.get("bullet_tags", []))
                rule = out["new_strategy"].strip()
                self.state.yields["reflector_rules"] += 1
                if o.earlier and max(word_jaccard(rule, r) for r in o.earlier) >= cfg.verify.paraphrase_jaccard:
                    o.done, o.reason = True, "paraphrase of an earlier attempt"
                    continue
                o.earlier.append(rule)
                o.error_type = str(out.get("error_type", ""))
                cand = Candidate(rule=rule, cluster=o.item.cluster, diagnosis=o.diagnosis, error_type=o.error_type,
                                 source_qid=o.item.qid, step=step, outer_iter=self.outer_iter, verify_rounds=rnd + 1)
                ok, check, reason = quality_gate(rule, self.playbook, cfg.gate)
                if not ok:
                    o.feedback = {"reason": f"quality gate ({check}): {reason}", "previous": rule}
                    o.reason = o.feedback["reason"]
                    self.curator.log_verify(cand, False, o.reason)
                    continue
                self.state.yields["gate_pass"] += 1
                o.pending_rule = rule
                to_rerun.append(o)
            if to_rerun:
                reqs = [self.runner.request_for(o.item, self.playbook, forced=o.pending_rule) for o in to_rerun]
                results = self.runner.run(reqs)
                for o, res in zip(to_rerun, results):
                    cand = Candidate(rule=o.pending_rule, cluster=o.item.cluster, diagnosis=o.diagnosis,
                                     error_type=o.error_type, source_qid=o.item.qid, step=step,
                                     outer_iter=self.outer_iter, verify_rounds=o.rounds)
                    if res.ea and (res.pa or not cfg.verify.require_pa):
                        o.done, o.verified_rule, o.reason = True, o.pending_rule, "fixed its own case"
                        self.state.yields["verified"] += 1
                        self.curator.log_verify(cand, True, o.reason)
                    else:
                        o.feedback = {"reason": "the rule did not fix the case", "previous": o.pending_rule}
                        o.reason = o.feedback["reason"]
                        self.curator.log_verify(cand, False, o.reason)
                    o.pending_rule = None
        cands = []
        for o in opens:
            if o.verified_rule:
                cands.append(Candidate(rule=o.verified_rule, cluster=o.item.cluster, diagnosis=o.diagnosis,
                                       error_type=o.error_type, source_qid=o.item.qid, step=step,
                                       outer_iter=self.outer_iter, verify_rounds=o.rounds))
            else:
                if not o.done:
                    o.reason = o.reason or f"no rule passed in {cfg.verify.rounds} rounds"
                self.state.yields["unfixed"] += 1
                if len(self.state.unfixed) < 200:
                    self.state.unfixed.append({
                        "qid": o.item.qid, "cluster": o.item.cluster, "question": o.item.question,
                        "gold": o.item.gold_program, "pred": o.pred.program, "diagnosis": o.diagnosis,
                        "reason": o.reason, "last_rule": o.earlier[-1] if o.earlier else None,
                    })
        return cands

    # -- Curator ---------------------------------------------------------------------
    def _curate(self, cands: list[Candidate]) -> dict[str, str]:
        cfg = self.cfg
        admitted: dict[str, str] = {}
        if not cands:
            return admitted
        survivors = []
        for c in cands:
            ok, stage, reason = self.curator.precheck(c, self.playbook)
            if ok:
                survivors.append(c)
            else:
                self.curator.log(c, stage, False, reason)
        failed_pool = self._failed_pool()
        ab_results: dict[int, tuple[bool, str, dict]] = {}
        if survivors and self.curator.ab_needed(self.state.step, len(failed_pool)):
            total_fail = max(1, sum(self.state.diag_counts.values()))
            reqs, spans = [], []
            for i, c in enumerate(survivors):
                val = self.curator.ab_select(c, failed_pool, cfg.run.seed)
                start = len(reqs)
                reqs += [self.runner.request_for(it, self.playbook) for it in val]
                reqs += [self.runner.request_for(it, self.playbook, forced=c.rule) for it in val]
                spans.append((i, start, len(val)))
            res = self.runner.run(reqs)
            for i, start, n in spans:
                c = survivors[i]
                rare = self.state.diag_counts.get(c.diagnosis, 0) / total_fail < cfg.ab.rare_share
                ab_results[i] = self.curator.ab_decide(c, res[start : start + n], res[start + n : start + 2 * n], rare)
        for i, c in enumerate(survivors):
            metrics = None
            if i in ab_results:
                ok, reason, metrics = ab_results[i]
                if not ok:
                    self.curator.log(c, "ab", False, reason, metrics)
                    continue
                self.state.yields["ab_pass"] += 1
            ok, reason = self.curator.dedup(c, self.playbook)
            if not ok:
                self.curator.log(c, "dedup", False, reason, metrics)
                continue
            if len(self.playbook.by_cluster(c.cluster)) >= self.curator.quota_for(c.cluster):
                self.curator.log(c, "quota", False, "quota filled earlier in this batch", metrics)
                continue
            b = self.curator.insert(c, self.playbook)
            self.state.yields["admitted"] += 1
            admitted[c.source_qid] = b.id
            self.curator.log(c, "admitted", True, f"inserted as {b.id}" + ("" if metrics else " (A/B skipped: too few processed questions)"), metrics)
            self._enforce_budget()
        return admitted

    def _enforce_budget(self) -> list[str]:
        """Above max_bullets, evict old non-Tier-1 bullets with helpful - 2*harmful <= 0, lowest first."""
        mc = self.cfg.maintenance
        evicted = []
        while len(self.playbook) > self.playbook.max_bullets:
            cands = [b for b in self.playbook if b.tier != 1 and self.state.step - b.birth_step >= mc.evict_min_age
                     and b.helpful - 2 * b.harmful <= 0]
            if not cands:
                cands = [b for b in self.playbook if b.tier != 1]
            if not cands:
                break
            worst = min(cands, key=lambda b: (b.helpful - 2 * b.harmful, b.lift_ema if b.lift_ema is not None else 0.0, b.birth_step))
            self.playbook.remove(worst.id)
            evicted.append(worst.id)
        if evicted:
            _append_jsonl(self.out / "maintenance.jsonl", [{"step": self.state.step, "event": "evict", "bullets": evicted}])
        return evicted

    # -- Maintenance -------------------------------------------------------------------
    def _lift(self, items: list[Item]) -> dict[str, tuple[float, float]]:
        """Per bullet: (dPA, dEA) of the playbook with vs without that bullet."""
        bullets = self.playbook.list()
        if not bullets or not items:
            return {}
        reqs = [self.runner.request_for(it, self.playbook) for it in items]
        for b in bullets:
            reqs += [self.runner.request_for(it, self.playbook, exclude={b.id}) for it in items]
        res = self.runner.run(reqs)
        n = len(items)
        base = res[:n]
        out = {}
        for k, b in enumerate(bullets):
            without = res[n * (k + 1) : n * (k + 2)]
            dpa = (sum(p.pa for p in base) - sum(p.pa for p in without)) / n
            dea = (sum(p.ea for p in base) - sum(p.ea for p in without)) / n
            out[b.id] = (dpa, dea)
        return out

    def _maintenance(self, final: bool = False) -> None:
        cfg, mc, st = self.cfg, self.cfg.maintenance, self.state
        st.maintenance_rounds += 1
        rec: dict = {"step": st.step, "event": "maintenance", "final": final, "playbook_size": len(self.playbook)}
        # 1. Lift on held-out train questions (or dev, if configured), EMA, tiers, ablation.
        lifts = self._lift(self.lift_items)
        promoted, demoted, ablated = [], [], []
        tier1_threshold = mc.tier1_min_lift
        if st.step >= mc.tier1_relax_after and len(self.playbook.tier1()) < mc.tier1_relax_below:
            tier1_threshold = 0.0
        for bid, (dpa, dea) in lifts.items():
            b = self.playbook.get(bid)
            b.lift_history.append(round(dpa, 4))
            b.lift_ema = dpa if b.lift_ema is None else mc.lift_ema_alpha * dpa + (1 - mc.lift_ema_alpha) * b.lift_ema
            eligible = (st.step - b.birth_step >= mc.tier1_min_age and len(b.lift_history) >= mc.tier1_min_measurements
                        and b.lift_ema >= tier1_threshold and b.lift_history[-1] >= 0)
            if eligible and b.tier != 1:
                b.tier = 1
                promoted.append(bid)
            elif not eligible and b.tier == 1:
                b.tier = 2
                demoted.append(bid)
        tier1 = sorted(self.playbook.tier1(), key=lambda b: -(b.lift_ema or 0))
        for b in tier1[self.playbook_cfg_tier1_max():]:
            b.tier = 2
            demoted.append(b.id)
        if len(self.playbook) >= mc.ablate_min_playbook:
            for b in list(self.playbook):
                if b.tier != 1 and b.uses >= mc.ablate_min_uses and b.lift_ema is not None and b.lift_ema < mc.ablate_max_lift:
                    self.playbook.remove(b.id)
                    ablated.append(b.id)
        evicted = self._enforce_budget()
        rec.update({"lift": {k: [round(v[0], 4), round(v[1], 4)] for k, v in lifts.items()}, "promoted": promoted,
                    "demoted": demoted, "ablated": ablated, "evicted": evicted, "tier1_threshold": tier1_threshold})
        # 2. Dev evaluation and checkpoints (selection only).
        if mc.dev_eval and self.dev:
            dev_items = self.dev[: mc.dev_size] if mc.dev_size else self.dev
            preds = self.runner.evaluate(dev_items, self.playbook)
            dev = summarize(preds, dev_items)
            rec["dev"] = {k: dev[k] for k in ("ea", "pa", "plan_accuracy", "no_program")}
            improved = self._update_checkpoints(dev)
            rec["checkpoints_updated"] = improved
            st.evals_without_improvement = 0 if "composite" in improved else st.evals_without_improvement + 1
            if st.evals_without_improvement >= cfg.schedule.patience and not final:
                st.early_stopped = True
                rec["early_stop"] = True
            logger.info("[inner %d] maintenance @%d dev EA=%.4f PA=%.4f (control EA=%.4f) | playbook=%d tier1=%d | updated=%s",
                        self.outer_iter, st.step, dev["ea"], dev["pa"], (st.empty_dev or {}).get("ea", float("nan")),
                        len(self.playbook), len(self.playbook.tier1()), improved)
        else:
            self._save_checkpoint("last", {"step": st.step})
        _append_jsonl(self.out / "maintenance.jsonl", [rec])

    def playbook_cfg_tier1_max(self) -> int:
        return self.runner.scaffold.retrieval_config.tier1_max

    def _save_checkpoint(self, name: str, scores: dict, playbook: Optional[Playbook] = None) -> None:
        d = self.out / "checkpoints" / name
        (playbook if playbook is not None else self.playbook).save(d)
        (d / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")

    def _scores(self, dev: dict, playbook_size: int) -> dict:
        sel, st = self.cfg.selection, self.state
        empty_pa = (st.empty_dev or {}).get("pa", 0.0)
        return {"step": st.step, "ea": dev["ea"], "pa": dev["pa"], "plan_accuracy": dev.get("plan_accuracy"),
                "composite": sel.w_ea * dev["ea"] + sel.w_pa * dev["pa"], "playbook_size": playbook_size,
                "empty_ea": (st.empty_dev or {}).get("ea"), "empty_pa": empty_pa,
                "pa_ok": dev["pa"] >= empty_pa - sel.pa_guard}

    @staticmethod
    def _rules(scores: dict) -> dict[str, tuple[float, bool]]:
        """checkpoint -> (value to maximize, allowed). EA and composite need PA >= control PA - guard."""
        return {"composite": (scores["composite"], scores["pa_ok"]),
                "ea": (scores["ea"], scores["pa_ok"]),
                "pa": (scores["pa"], True)}

    def _seed_checkpoints(self) -> None:
        """
        As in the reference notebook, every best snapshot starts as the starting
        (empty) playbook with the control's dev score: a learned playbook is only
        selected if it beats the control, never just because it was evaluated first.
        """
        empty = Playbook.empty(self.cfg.playbook.max_bullets)
        scores = dict(self._scores(self.state.empty_dev, 0), step=0, empty=True)
        for name, (value, _) in self._rules(scores).items():
            self.state.best[name] = {"value": value, **scores}
            self._save_checkpoint(name, scores, empty)

    def _update_checkpoints(self, dev: dict) -> list[str]:
        st = self.state
        scores = self._scores(dev, len(self.playbook))
        updated = []
        for name, (value, allowed) in self._rules(scores).items():
            prev = st.best.get(name)
            if allowed and (prev is None or value > prev["value"] + 1e-12):
                st.best[name] = {"value": value, **scores}
                self._save_checkpoint(name, scores)
                updated.append(name)
        self._save_checkpoint("last", scores)
        return updated

    def _final_prune(self) -> None:
        """
        After training, prune the SELECTED checkpoint (not the live playbook, which may
        not be the one handed back): drop bullets whose lift on a held-out subset is
        below the threshold, and adopt the result only if its dev score improves.
        """
        mc, st = self.cfg.maintenance, self.state
        name = self.cfg.selection.final_checkpoint
        d = self.out / "checkpoints" / name
        rec: dict = {"step": st.step, "event": "final_prune", "checkpoint": name, "pruned": [], "adopted": False}
        best = st.best.get(name)
        if name == "last" or not best or best.get("empty") or not (d / "playbook_meta.json").exists():
            rec["skipped"] = "the selected checkpoint is the empty playbook" if best and best.get("empty") else "no checkpoint"
            _append_jsonl(self.out / "maintenance.jsonl", [rec])
            return
        live = self.playbook
        self.playbook = Playbook.load(d)
        try:
            items = stratified_subset(self.holdout if mc.lift_split == "holdout" else self.dev, mc.final_prune_size,
                                      self.cfg.run.seed + 7)
            lifts = self._lift(items)
            rec["lift"] = {k: round(v[0], 4) for k, v in lifts.items()}
            rec["pruned"] = [bid for bid, (dpa, _) in lifts.items() if dpa < mc.final_prune_lift]
            if rec["pruned"] and mc.dev_eval and self.dev:
                for bid in rec["pruned"]:
                    self.playbook.remove(bid)
                dev_items = self.dev[: mc.dev_size] if mc.dev_size else self.dev
                scores = self._scores(summarize(self.runner.evaluate(dev_items, self.playbook), dev_items),
                                      len(self.playbook))
                value, allowed = self._rules(scores)[name]
                rec["dev"] = {"ea": scores["ea"], "pa": scores["pa"], "value": value, "before": best["value"]}
                if allowed and value > best["value"] + 1e-12:
                    st.best[name] = {"value": value, **scores, "pruned": rec["pruned"]}
                    self._save_checkpoint(name, scores)
                    rec["adopted"] = True
        finally:
            self.playbook = live
        _append_jsonl(self.out / "maintenance.jsonl", [rec])

    # -- Result for the outer loop ------------------------------------------------------
    def selected_playbook(self) -> Playbook:
        name = self.cfg.selection.final_checkpoint
        d = self.out / "checkpoints" / name
        if name != "last" and (d / "playbook_meta.json").exists():
            return Playbook.load(d)
        return self.playbook

    def _reflector_stats(self) -> dict:
        """Aggregated from reflector_calls.jsonl, so the numbers survive a resume."""
        path = self.out / "reflector_calls.jsonl"
        agg = {"backend": self.reflector.backend, "calls": 0, "parse_failures": 0, "tokens_in": 0,
               "tokens_out": 0, "cost_usd": 0.0}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                agg["calls"] += 1
                agg["parse_failures"] += 0 if r.get("parsed") else 1
                agg["tokens_in"] += r.get("tokens_in", 0)
                agg["tokens_out"] += r.get("tokens_out", 0)
                agg["cost_usd"] += r.get("cost_usd", 0.0)
        agg["cost_usd"] = round(agg["cost_usd"], 4)
        return agg

    def _finish(self) -> dict:
        st = self.state
        recs = [self.train_preds[q] for q in dict.fromkeys(st.processed) if q in self.train_preds]
        n = max(1, len(recs))
        by_cluster: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_family: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        by_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in recs:
            by_cluster[r["cluster"]][0] += int(r["ea"])
            by_cluster[r["cluster"]][1] += 1
            by_family[r["family"]][0] += int(r["ea"])
            by_family[r["family"]][1] += int(r["pred_family"] == r["family"])
            by_family[r["family"]][2] += 1
            t = classify_question_type(r["gold"])
            by_type[t][0] += int(r["ea"])
            by_type[t][1] += 1
        selected = self.selected_playbook()
        tier1 = [{"id": b.id, "text": b.text, "lift_ema": b.lift_ema, "uses": b.uses, "cluster": b.cluster,
                  "share_retrieved": b.uses / n} for b in selected.tier1()]
        stats = {
            "outer_iter": self.outer_iter,
            "steps": st.step,
            "train_ea": sum(r["ea"] for r in recs) / n,
            "train_pa": sum(r["pa"] for r in recs) / n,
            "outcomes": st.outcomes,
            "diagnoses": st.diag_counts,
            "ea_by_cluster": {k: round(v[0] / v[1], 4) for k, v in sorted(by_cluster.items())},
            "count_by_cluster": {k: v[1] for k, v in sorted(by_cluster.items())},
            "ea_by_family": {k: round(v[0] / v[2], 4) for k, v in sorted(by_family.items())},
            "plan_accuracy_by_family": {k: round(v[1] / v[2], 4) for k, v in sorted(by_family.items())},
            "accuracy_by_type": {k: round(v[0] / v[1], 4) for k, v in sorted(by_type.items())},
            "count_by_type": {k: v[1] for k, v in sorted(by_type.items())},
            "yields": st.yields,
            "unfixed": st.unfixed[:30],
            "rejections": self.curator.reject_reasons[-30:],
            "curator": self.curator.summary(),
            "tier1": tier1,
            "playbook_final": self.playbook.summary(),
            "playbook_selected": selected.summary(),
            "selected_checkpoint": self.cfg.selection.final_checkpoint,
            "checkpoints": st.best,
            "control_dev": st.empty_dev,
            "early_stopped": st.early_stopped,
            "maintenance_rounds": st.maintenance_rounds,
            "seconds": round(st.seconds, 1),
            "seconds_per_step": round(st.seconds / max(1, st.step), 3),
            "runner": self.runner.stats(),
            "reflector": self._reflector_stats(),
        }
        (self.out / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        stats["_playbook"] = selected
        return stats
