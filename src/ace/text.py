"""
ace/text.py — Text utilities that work on Vietnamese.

Vietnamese words span several space-separated syllables ("tăng trưởng",
"tỷ trọng"), so lexical matching uses lowercased NFC syllables plus syllable
bigrams. Diacritics are kept: "tăng" and "tầng" are different words.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_RULE_OP_RE = re.compile(
    r"\b(add|subtract|multiply|divide|exp|greater|table_max|table_min|table_sum|table_average)\s*\(([^()]*)\)",
    re.I,
)
# Leading condition words of a rule, Vietnamese first. The trigger is the clause after them.
_TRIGGER_LEAD = re.compile(
    r"^\s*(khi|nếu|với|đối với|trong trường hợp|lúc|when|for|if)\b[\s,:]*", re.I
)
_TRIGGER_END = re.compile(
    r",|\b(dùng|sử dụng|hãy|thì|phải|cần|lấy|viết|use|apply|write|compute|then)\b", re.I
)

# Common Vietnamese function syllables that carry no topic signal.
STOPWORDS = {
    "là", "của", "và", "các", "những", "một", "trong", "cho", "được", "có", "với", "từ",
    "đến", "này", "đó", "theo", "khi", "nếu", "thì", "bao", "nhiêu", "gì", "nào", "vào",
    "ra", "về", "để", "bằng", "hay", "hoặc", "trên", "dưới", "tại", "the", "of", "a", "an",
    "to", "in", "is", "and", "or", "for", "what", "how",
}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).lower()


def syllables(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize(text))


def tokenize(text: str, bigrams: bool = True, drop_stopwords: bool = True) -> list[str]:
    """Syllables plus syllable bigrams, for BM25 over Vietnamese text."""
    sylls = syllables(text)
    content = [s for s in sylls if not (drop_stopwords and s in STOPWORDS)]
    tokens = list(content)
    if bigrams:
        tokens += [f"{a}_{b}" for a, b in zip(sylls, sylls[1:])]
    return tokens


def word_set(text: str) -> set[str]:
    return {s for s in syllables(text) if s not in STOPWORDS}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def word_jaccard(a: str, b: str) -> float:
    return jaccard(word_set(a), word_set(b))


def word_overlap(a: str, b: str) -> float:
    """Overlap coefficient: |A ∩ B| / min(|A|, |B|)."""
    sa, sb = word_set(a), word_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def trigger_of(rule: str) -> str:
    """The condition clause of a rule: "Khi <trigger>, dùng ..." -> "<trigger>"."""
    text = str(rule or "").strip()
    m = _TRIGGER_LEAD.match(text)
    if m:
        text = text[m.end():]
    end = _TRIGGER_END.search(text)
    if end:
        text = text[: end.start()]
    return text.strip(" .;:")


def rule_ops(rule: str) -> list[tuple[str, list[str]]]:
    """DSL operations written with parentheses in a rule, with their argument lists."""
    out = []
    for m in _RULE_OP_RE.finditer(str(rule or "")):
        args = [a.strip() for a in m.group(2).split(",")] if m.group(2).strip() else []
        out.append((m.group(1).lower(), args))
    return out
