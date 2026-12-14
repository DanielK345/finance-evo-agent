"""
ace/examples.py — Retrieved train examples (kNN few-shot) for every question.

A port of ViNumQA's example bank (vinumqa/fewshot.py::KhoViDu, MIT): BM25 over
the question text, k nearest TRAIN questions, each shown as its question, its
gold program and answer, plus the table's row labels when the program uses
table_*. On ViNumQA (Qwen3-8B, self-consistency) replacing the two fixed
examples with three retrieved ones added 4.63 EA. ViNumQA measured why it pays:
the whole train set uses only 86 distinct operation sequences, and for 66% of
test questions one of the top-3 neighbours has the gold's sequence.

Examples come from the train split only, so they are legitimate for dev and
test. A question never retrieves itself (same id). Noisy gold is left out of
the bank: programs with multiply(#n, 100) and programs that do not reproduce
their own exe_ans.

BM25 is self-contained and deterministic (ties go to the lower index).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Optional

from src.evaluator.metrics import ea_match, execute_program

from .runner import Item

_WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹ]+", re.UNICODE)
MULTIPLY_100_RE = re.compile(r"multiply\s*\(\s*(?:#\d+\s*,\s*100|100\s*,\s*#\d+)\s*\)", re.I)
COMMON_SHARE = 0.15   # words in more than this share of questions are not indexed
MAX_LABELS = 8

EXAMPLES_HEADER = "Các câu hỏi tương tự đã có lời giải đúng (tham khảo cách lập chương trình):"


def words(text: str) -> list[str]:
    """Lower-cased tokens of 2+ characters (ViNumQA's tach_tu)."""
    t = unicodedata.normalize("NFC", text or "").lower()
    return [w for w in _WORD_RE.findall(t) if len(w) > 1]


def is_noisy(item: Item, tol: float = 1e-4) -> bool:
    """Gold that should not be imitated: multiply(#n, 100), or a program that misses its own exe_ans."""
    prog = item.gold_program or ""
    if not prog.strip() or MULTIPLY_100_RE.search(prog):
        return True
    if item.gold_val is None:
        return True
    return not ea_match(execute_program(prog, item.table), item.gold_val, tol)


def _row_labels(table: list) -> str:
    labels = [str(r[0]).strip() for r in (table or [])[1:] if isinstance(r, list) and r and str(r[0]).strip()]
    if not labels:
        return ""
    shown = labels[:MAX_LABELS]
    more = f" … (+{len(labels) - len(shown)} hàng nữa)" if len(labels) > len(shown) else ""
    return "Nhãn hàng của bảng: " + " | ".join(shown) + more


class ExampleBank:
    def __init__(self, pool: list[Item], k: int = 3, filter_noisy: bool = True, k1: float = 1.5, b: float = 0.75):
        self.k = k
        self.k1, self.b = k1, b
        self.items = [it for it in pool if it.gold_program and not (filter_noisy and is_noisy(it))]
        self.n_filtered = len([it for it in pool if it.gold_program]) - len(self.items)
        self.tokens = [words(it.question) for it in self.items]
        self.lengths = [len(t) for t in self.tokens]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 1.0
        n = len(self.items) or 1
        df: Counter = Counter()
        for t in self.tokens:
            df.update(set(t))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        cap = max(1, int(n * COMMON_SHARE))
        self.index: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(self.tokens):
            for w in set(t):
                if df[w] <= cap:
                    self.index[w].append(i)
        self.tf = [Counter(t) for t in self.tokens]
        self._memo: dict[tuple[str, str], list[int]] = {}

    def __len__(self) -> int:
        return len(self.items)

    def rank(self, question: str, k: Optional[int] = None, exclude_id: Optional[str] = None) -> list[int]:
        k = self.k if k is None else k
        key = (question, exclude_id or "")
        if key in self._memo:
            return self._memo[key][:k]
        q = words(question)
        scores: dict[int, float] = defaultdict(float)
        for w in set(q):
            for i in self.index.get(w, ()):
                f = self.tf[i][w]
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += self.idf.get(w, 0.0) * (f * (self.k1 + 1)) / (denom or 1.0)
        if exclude_id is not None:
            scores = {i: s for i, s in scores.items() if self.items[i].qid != exclude_id}
        ranked = [i for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
        self._memo[key] = ranked[: max(k, self.k)]
        return ranked[:k]

    def lookup(self, item: Item) -> list[Item]:
        return [self.items[i] for i in self.rank(item.question, exclude_id=item.qid)]

    def block(self, item: Item) -> str:
        """ViNumQA's example text (Ví dụ N / Câu hỏi / [row labels] / Output / program / answer); '' if none."""
        parts = []
        for n, ex in enumerate(self.lookup(item), 1):
            prog = " ".join(ex.gold_program.split())
            lines = [f"Ví dụ {n}:", f"Câu hỏi: {ex.question}"]
            if "table_" in prog.lower():
                labels = _row_labels(ex.table)
                if labels:
                    lines.append(labels)
            lines += ["Output:", f"program: {prog}", f"answer: {ex.exe_ans}"]
            parts.append("\n".join(lines))
        return "\n".join(parts)
