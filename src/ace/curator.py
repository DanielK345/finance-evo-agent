"""
ace/curator.py — Deterministic curator: decides whether a verified rule enters the playbook.

Stages run in order; the first rejection stops the pipeline:

    S0 quarantine   same rule text rejected recently (cooldown in steps)
    S1 cluster quota the cluster already has its quota of bullets
    S2 quality gate  static checks (ace/gate.py)
    S3 A/B           re-run validation questions with and without the rule
    S4 dedup         trigger + operation signature against existing bullets
    insert           section chosen by error type

S3 needs the generator, so the inner loop runs it (batched across all
candidates of a mini-batch) and hands the predictions to `ab_decide`.
Every decision is written to curator.jsonl with its stage and reason.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .clusters import ClusterSet
from .diagnosis import SECTION_BY_DIAGNOSIS, SECTION_BY_ERROR_TYPE
from .gate import quality_gate
from .playbook import Bullet, Playbook
from .runner import Item, Prediction
from .text import jaccard, normalize, rule_ops, trigger_of, word_overlap, word_set

STAGES = ("quarantine", "quota", "gate", "ab", "dedup", "admitted")


@dataclass
class Candidate:
    rule: str
    cluster: str
    diagnosis: str
    error_type: str = ""
    source_qid: str = ""
    step: int = 0
    outer_iter: int = 0
    origin: str = "reflector"
    verify_rounds: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def section(self) -> str:
        et = (self.error_type or "").strip().lower()
        return SECTION_BY_ERROR_TYPE.get(et) or SECTION_BY_DIAGNOSIS.get(self.diagnosis, "ce")


class Curator:
    def __init__(self, cfg, clusters: ClusterSet, log_path: Optional[Path] = None):
        """cfg: the full EvoACEConfig (uses gate, ab, dedup, playbook sections)."""
        self.cfg = cfg
        self.clusters = clusters
        self.log_path = Path(log_path) if log_path else None
        self.quarantine: dict[str, int] = {}
        self.stage_counts: Counter = Counter()
        self.reject_reasons: list[dict] = []

    # -- state (for resume) -----------------------------------------------------
    def state(self) -> dict:
        return {"quarantine": dict(self.quarantine), "stage_counts": dict(self.stage_counts)}

    def load_state(self, d: dict) -> None:
        self.quarantine = dict(d.get("quarantine", {}))
        self.stage_counts = Counter(d.get("stage_counts", {}))

    # -- logging -----------------------------------------------------------------
    def log(self, cand: Candidate, stage: str, ok: bool, reason: str = "", metrics: Optional[dict] = None) -> None:
        rec = {
            "step": cand.step,
            "outer_iter": cand.outer_iter,
            "stage": stage,
            "accepted": ok,
            "reason": reason,
            "rule": cand.rule,
            "cluster": cand.cluster,
            "diagnosis": cand.diagnosis,
            "error_type": cand.error_type,
            "section": cand.section,
            "source_qid": cand.source_qid,
            "origin": cand.origin,
            "verify_rounds": cand.verify_rounds,
        }
        if metrics:
            rec["metrics"] = metrics
        self.stage_counts[f"{stage}:{'pass' if ok else 'reject'}"] += 1
        if not ok:
            self.quarantine[normalize(cand.rule)] = cand.step
            self.reject_reasons.append({"stage": stage, "reason": reason, "rule": cand.rule, "cluster": cand.cluster})
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def log_verify(self, cand: Candidate, ok: bool, reason: str) -> None:
        """Verify-Iterate outcomes are logged too (stage 'verify'); they do not quarantine."""
        if self.log_path:
            rec = {"step": cand.step, "outer_iter": cand.outer_iter, "stage": "verify", "accepted": ok,
                   "reason": reason, "rule": cand.rule, "cluster": cand.cluster, "diagnosis": cand.diagnosis,
                   "source_qid": cand.source_qid, "verify_round": cand.verify_rounds}
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.stage_counts[f"verify:{'pass' if ok else 'reject'}"] += 1

    # -- S0 - S2 ------------------------------------------------------------------
    def quota_for(self, cluster: str) -> int:
        pc = self.cfg.playbook
        return pc.per_cluster_fallback if cluster == self.clusters.fallback else pc.per_cluster

    def precheck(self, cand: Candidate, playbook: Playbook) -> tuple[bool, str, str]:
        key = normalize(cand.rule)
        last = self.quarantine.get(key)
        if last is not None and cand.step - last < self.cfg.playbook.quarantine_steps:
            return False, "quarantine", f"same rule rejected at step {last}"
        if len(playbook.by_cluster(cand.cluster)) >= self.quota_for(cand.cluster):
            return False, "quota", f"cluster {cand.cluster} already has {self.quota_for(cand.cluster)} bullets"
        ok, check, reason = quality_gate(cand.rule, playbook, self.cfg.gate)
        if not ok:
            return False, "gate", f"{check}: {reason}"
        return True, "", ""

    # -- S3 -------------------------------------------------------------------------
    def ab_needed(self, n_processed: int, n_failed_pool: int) -> bool:
        ab = self.cfg.ab
        return ab.enabled and n_processed >= ab.min_processed and n_failed_pool >= ab.min_candidates

    def ab_select(self, cand: Candidate, failed_pool: list[tuple[Item, str]], seed: int) -> list[Item]:
        """
        Validation questions: earlier FAILED training cases (not the current one),
        mixed across step counts, preferring the same diagnosis.
        failed_pool: (item, diagnosis) pairs.
        """
        n = self.cfg.ab.questions
        rng = random.Random(f"{seed}:{cand.source_qid}:{cand.rule}")
        pool = [(it, d) for it, d in failed_pool if it.qid != cand.source_qid]
        same = [it for it, d in pool if d == cand.diagnosis]
        other = [it for it, d in pool if d != cand.diagnosis]
        rng.shuffle(same)
        rng.shuffle(other)
        picked = same[: n // 2]
        rest = other + same[n // 2 :]
        # Mix step counts: round-robin over step buckets.
        buckets: dict[int, list[Item]] = {}
        for it in rest:
            buckets.setdefault(min(it.n_steps, 5), []).append(it)
        order = sorted(buckets)
        while len(picked) < n and any(buckets.values()):
            for b in order:
                if buckets[b] and len(picked) < n:
                    picked.append(buckets[b].pop())
        return picked

    def ab_decide(
        self,
        cand: Candidate,
        without: list[Prediction],
        with_rule: list[Prediction],
        rare: bool,
    ) -> tuple[bool, str, dict]:
        ab = self.cfg.ab
        n = max(1, len(without))
        ea0, ea1 = sum(p.ea for p in without), sum(p.ea for p in with_rule)
        pa0, pa1 = sum(p.pa for p in without), sum(p.pa for p in with_rule)
        pa_lost = sum(1 for a, b in zip(without, with_rule) if a.pa and not b.pa)
        to_lucky = sum(1 for a, b in zip(without, with_rule) if a.outcome == "correct" and b.outcome == "lucky_guess")
        gain = ab.w_ea * (ea1 - ea0) / n + ab.w_pa * (pa1 - pa0) / n
        threshold = ab.min_gain_rare if rare else ab.min_gain_common
        metrics = {"n": len(without), "ea_without": ea0, "ea_with": ea1, "pa_without": pa0, "pa_with": pa1,
                   "pa_lost": pa_lost, "correct_to_lucky": to_lucky, "gain": round(gain, 4),
                   "threshold": threshold, "rare": rare}
        if pa_lost > ab.pa_harm_tolerance:
            return False, f"{pa_lost} questions lose PA (> {ab.pa_harm_tolerance})", metrics
        if to_lucky:
            return False, f"{to_lucky} questions go from correct to lucky_guess", metrics
        if gain < threshold:
            return False, f"gain {gain:.4f} < {threshold}", metrics
        return True, "", metrics

    # -- S4 + insert ------------------------------------------------------------------
    def dedup(self, cand: Candidate, playbook: Playbook) -> tuple[bool, str]:
        d = self.cfg.dedup
        trig = trigger_of(cand.rule)
        ops = [op for op, _ in rule_ops(cand.rule)]
        for b in playbook:
            b_ops = [op for op, _ in rule_ops(b.text)]
            b_trig = trigger_of(b.text)
            if set(ops) == set(b_ops) and word_overlap(trig, b_trig) >= d.trigger_overlap:
                return False, f"same operation set and trigger overlap >= {d.trigger_overlap} with {b.id}"
            if ops[:3] == b_ops[:3] and jaccard(word_set(trig), word_set(b_trig)) >= d.trigger_jaccard:
                return False, f"same first 3 operations and trigger Jaccard >= {d.trigger_jaccard} with {b.id}"
        return True, ""

    def insert(self, cand: Candidate, playbook: Playbook) -> Bullet:
        return playbook.add(
            cand.rule,
            cand.section,
            cluster=cand.cluster,
            step=cand.step,
            outer_iter=cand.outer_iter,
            origin=cand.origin,
            source_qid=cand.source_qid,
        )

    def summary(self) -> dict:
        return {"stage_counts": dict(self.stage_counts), "quarantined": len(self.quarantine)}


def candidate_to_dict(c: Candidate) -> dict:
    return asdict(c)
