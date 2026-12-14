"""
ace/clusters.py — Question clusters for the inner loop (training only).

A cluster gives the inner reflector targeted hints (lesson, canonical
pattern, common wrong patterns) and caps how many playbook rules one question
family can collect. Assignment reads the GOLD program, so clusters exist only
on train inside the inner loop; they never reach dev or test prompts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.evaluator.metrics import count_ops, op_sequence, plan_family

from .text import normalize

DEFAULT_CLUSTERS_PATH = Path(__file__).with_name("clusters_vi.json")


@dataclass
class Cluster:
    id: str
    families: list[str]
    kw_regex: str
    lesson: str
    canonical_pattern: str
    top_wrong_patterns: list[str] = field(default_factory=list)
    section: str = "ce"
    min_steps: int = 0
    max_steps: int = 99
    ops_any: list[str] = field(default_factory=list)

    def keyword_hit(self, question: str) -> bool:
        return bool(re.search(self.kw_regex, normalize(question)))


class ClusterSet:
    def __init__(self, clusters: list[Cluster], fallback: str):
        if not clusters:
            raise ValueError("Cluster file has no clusters.")
        self.clusters = clusters
        self.by_id = {c.id: c for c in clusters}
        if fallback not in self.by_id:
            raise ValueError(f"Fallback cluster {fallback!r} is not defined.")
        self.fallback = fallback

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "ClusterSet":
        path = Path(path or DEFAULT_CLUSTERS_PATH)
        if not path.exists():
            # Fail loudly: a missing cluster file would silently disable quotas and hints.
            raise FileNotFoundError(f"Cluster file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        clusters = [Cluster(**c) for c in data["clusters"]]
        return cls(clusters, data.get("fallback", clusters[-1].id))

    def get(self, cluster_id: str) -> Cluster:
        return self.by_id.get(cluster_id) or self.by_id[self.fallback]

    def assign(self, question: str, gold_program: str) -> str:
        """
        Cluster of a training question, from its gold program's shape.

        Among clusters that accept the plan family, step count and ops, the first
        whose keywords match the question wins; without a keyword match the last
        candidate (the most general one for that family) wins.
        """
        family = plan_family(gold_program)
        n = count_ops(gold_program)
        ops = set(op_sequence(gold_program))
        candidates = [
            c
            for c in self.clusters
            if family in c.families
            and c.min_steps <= n <= c.max_steps
            and (not c.ops_any or ops & set(c.ops_any))
        ]
        if not candidates:
            return self.fallback
        for c in candidates:
            if c.keyword_hit(question):
                return c.id
        return candidates[-1].id

    def ids(self) -> list[str]:
        return [c.id for c in self.clusters]
