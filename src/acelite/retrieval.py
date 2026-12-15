"""BM25 over short Vietnamese texts: kNN train examples and playbook bullets use the same index."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Optional

from .data import Item
from .dsl import ea_match, execute
from .prompts import NOTE_LABEL

_WORD = re.compile(r"[0-9a-zA-ZÀ-ỹ]+")
_MULTIPLY_100 = re.compile(r"multiply\s*\(\s*(?:#\d+\s*,\s*100|100\s*,\s*#\d+)\s*\)", re.I)
MAX_LABELS = 8


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(unicodedata.normalize("NFC", text or "").lower()) if len(w) > 1]


class BM25:
    """Deterministic BM25 (ties go to the lower index). max_df: ignore words in more than this share of texts."""

    def __init__(self, texts: list[str], max_df: float = 1.0, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        tokens = [words(t) for t in texts]
        self.lengths = [len(t) for t in tokens]
        self.avg = (sum(self.lengths) / len(self.lengths)) if tokens else 1.0
        self.tf = [Counter(t) for t in tokens]
        n = len(tokens) or 1
        df = Counter(w for t in tokens for w in set(t))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        cap = max(1, int(n * max_df))
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(tokens):
            for w in set(t):
                if df[w] <= cap:
                    self.index[w].append(i)

    def rank(self, query: str) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for w in set(words(query)):
            for i in self.index.get(w, ()):
                f = self.tf[i][w]
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                scores[i] += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (denom or 1.0)
        return [i for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def is_noisy(item: Item) -> bool:
    """Gold not worth imitating: multiply(#n, 100), or a program that misses its own exe_ans."""
    if not item.program or _MULTIPLY_100.search(item.program) or item.gold_val is None:
        return True
    return not ea_match(execute(item.program, item.table), item.gold_val)


class ExampleBank:
    """
    k nearest TRAIN questions, shown as question / [row labels] / program / answer
    (a port of ViNumQA's KhoViDu, MIT). Train only, so it is legitimate on dev
    and test; a question never retrieves itself.

    memory (memory.py) adds, per qid, the model's own analysis of a case it solved
    or a verified note about a case it failed.
    """

    def __init__(self, train: list[Item], k: int = 3, memory: Optional[dict] = None):
        self.k, self.memory = k, memory or {}
        self.items = [it for it in train if not is_noisy(it)]
        self.bm25 = BM25([it.question for it in self.items], max_df=0.15)
        self._memo: dict[str, list[int]] = {}

    def nearest(self, item: Item, k: Optional[int] = None) -> list[Item]:
        k = self.k if k is None else k
        ranked = self._memo.get(item.question)
        if ranked is None:
            ranked = self._memo[item.question] = self.bm25.rank(item.question)[:64]
        return [self.items[i] for i in ranked if self.items[i].qid != item.qid][:k]

    def block(self, item: Item) -> str:
        parts = []
        for n, ex in enumerate(self.nearest(item), 1):
            case = self.memory.get(ex.qid, {})
            program = " ".join((case.get("program") or ex.program).split())
            lines = [f"Ví dụ {n}:", f"Câu hỏi: {ex.question}"]
            if "table_" in program.lower():
                labels = [str(r[0]).strip() for r in ex.table[1:] if isinstance(r, list) and r and str(r[0]).strip()]
                if labels:
                    more = f" … (+{len(labels) - MAX_LABELS} hàng nữa)" if len(labels) > MAX_LABELS else ""
                    lines.append("Nhãn hàng của bảng: " + " | ".join(labels[:MAX_LABELS]) + more)
            if case.get("note"):
                lines.append(f"{NOTE_LABEL}: {case['note']}")
            answer = [f"program: {program}", f"answer: {ex.exe_ans}"]
            if case.get("analysis"):                          # the shape the model is asked to answer in
                answer = [case["analysis"], "```plaintext", *answer, "```"]
            parts.append("\n".join(lines + ["Output:"] + answer))
        return "\n".join(parts)
