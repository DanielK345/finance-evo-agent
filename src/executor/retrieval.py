"""
executor/retrieval.py - k nearest TRAIN questions for Strategy.retrieval_config.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

from src.evaluator.metrics import ea_match, execute, gold_value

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


def is_noisy(row: dict) -> bool:
    """Gold not worth imitating: multiply(#n, 100), or a program that misses its own exe_ans."""
    program, exe, table = (row.get("answer") or ""), str(row.get("exe_ans") or ""), row.get("table") or []
    if not program or _MULTIPLY_100.search(program):
        return True
    gold = gold_value(exe, program, table)
    return gold is None or not ea_match(execute(program, table), gold)


class ExampleBank:
    """
    Shown as question / [row labels] / program / answer (a port of ViNumQA's KhoViDu, MIT).
    Train only, so it is legitimate on dev and test; a question never retrieves itself.
    """

    def __init__(self, train_rows):
        self.rows = [r for r in train_rows if not is_noisy(r)]
        self.bm25 = BM25([r["question"] for r in self.rows], max_df=0.15)

    def nearest(self, question: str, question_id: str, k: int) -> list[dict]:
        ranked = self.bm25.rank(question)[:64]
        return [self.rows[i] for i in ranked if str(self.rows[i]["id"]) != question_id][:k]

    def block(self, question: str, question_id: str, k: int) -> str:
        parts = []
        for n, ex in enumerate(self.nearest(question, question_id, k), 1):
            program = " ".join(ex["answer"].split())
            lines = [f"Ví dụ {n}:", f"Câu hỏi: {ex['question']}"]
            if "table_" in program.lower():
                table = ex.get("table") or []
                labels = [str(r[0]).strip() for r in table[1:] if r and str(r[0]).strip()]
                if labels:
                    more = f" … (+{len(labels) - MAX_LABELS} hàng nữa)" if len(labels) > MAX_LABELS else ""
                    lines.append("Nhãn hàng của bảng: " + " | ".join(labels[:MAX_LABELS]) + more)
            lines += ["Output:", f"program: {program}", f"answer: {ex['exe_ans']}"]
            parts.append("\n".join(lines))
        return "\n".join(parts)


@lru_cache(maxsize=1)
def train_bank() -> ExampleBank:
    from src.data import load_dataset

    return ExampleBank(list(load_dataset()["train"]))
