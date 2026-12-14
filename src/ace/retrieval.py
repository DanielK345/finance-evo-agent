"""
ace/retrieval.py — Bullet retrieval: semantic + BM25 + value + freshness, in two tiers.

score = w_semantic * semantic   (embedding cosine, min-max normalised over candidates)
      + w_bm25     * bm25       (BM25 of question vs bullet, divided by the max)
      + w_value    * value      (helpful / (helpful + harmful + 1); 0.5 if never tagged)
      + w_fresh    * freshness  (1 / (1 + times retrieved))

Tier 1 (proven bullets): the top `tier1_included`. Tier 2: the top
`tier2_included`, at most `tier2_per_section` from one section. While Tier 1
is empty, the top `max_bullets` overall.

Embedders: "sentence-transformers:<model>" (multilingual, for real runs),
"hashing" (deterministic character n-gram vectors; offline tests), or "none"
(semantic weight dropped — logged loudly, never silent).
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from typing import Optional, Sequence

import numpy as np

from src.strategy.models import RetrievalConfig

from .playbook import Bullet, Playbook
from .text import normalize, tokenize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------

class Embedder:
    name = "base"

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self._encode(missing)
            for t, v in zip(missing, vecs):
                n = float(np.linalg.norm(v))
                self._cache[t] = v / n if n > 0 else v
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return np.stack([self._cache[t] for t in texts])


class HashingEmbedder(Embedder):
    """Character 3-gram + syllable hashing vectors. Deterministic, no download."""

    name = "hashing"

    def __init__(self, dim: int = 512):
        super().__init__()
        self.dim = dim

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            norm = normalize(t)
            feats = tokenize(norm) + [norm[j : j + 3] for j in range(max(0, len(norm) - 2))]
            for f in feats:
                h = int(hashlib.md5(f.encode("utf-8")).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return out


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 64):
        super().__init__()
        from sentence_transformers import SentenceTransformer  # fail loudly if missing

        self.name = f"sentence-transformers:{model_name}"
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


def make_embedder(spec: str, device: str = "cpu") -> Optional[Embedder]:
    spec = (spec or "none").strip()
    if spec == "none":
        logger.warning("Retrieval embedder disabled (embedder: none): semantic score weight is 0.")
        return None
    if spec == "hashing":
        return HashingEmbedder()
    if spec.startswith("sentence-transformers:"):
        return SentenceTransformerEmbedder(spec.split(":", 1)[1], device=device)
    raise ValueError(f"Unknown embedder spec {spec!r}; use none, hashing or sentence-transformers:<model>.")


# ---------------------------------------------------------------------------
# BM25 over the (small) bullet set
# ---------------------------------------------------------------------------

def bm25_scores(query: str, docs: Sequence[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    toks = [tokenize(d) for d in docs]
    if not toks:
        return []
    n = len(toks)
    avgdl = sum(len(t) for t in toks) / n or 1.0
    df = Counter()
    for t in toks:
        df.update(set(t))
    q = tokenize(query)
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for term in q:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * len(t) / avgdl))
        scores.append(s)
    return scores


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class BulletRetriever:
    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder

    def score(self, question: str, bullets: list[Bullet], cfg: RetrievalConfig) -> list[tuple[Bullet, float]]:
        if not bullets:
            return []
        texts = [b.text for b in bullets]
        bm = bm25_scores(question, texts)
        bm_max = max(bm) if bm else 0.0
        bm_norm = [s / bm_max if bm_max > 0 else 0.0 for s in bm]
        w_sem = cfg.w_semantic
        if self.embedder is not None:
            qv = self.embedder.encode([question])[0]
            bv = self.embedder.encode(texts)
            cos = bv @ qv
            lo, hi = float(cos.min()), float(cos.max())
            sem = [1.0 if hi - lo < 1e-9 else (float(c) - lo) / (hi - lo) for c in cos]
        else:
            sem = [0.0] * len(bullets)
            w_sem = 0.0
        out = []
        for b, s_sem, s_bm in zip(bullets, sem, bm_norm):
            score = w_sem * s_sem + cfg.w_bm25 * s_bm + cfg.w_value * b.value + cfg.w_fresh / (1 + b.uses)
            out.append((b, score))
        return out

    def retrieve(
        self,
        question: str,
        playbook: Playbook,
        cfg: RetrievalConfig,
        update_counts: bool = False,
        exclude: Optional[set[str]] = None,
        limit: Optional[int] = None,
    ) -> list[Bullet]:
        if not cfg.enabled or len(playbook) == 0:
            return []
        limit = cfg.max_bullets if limit is None else limit
        candidates = [b for b in playbook if not exclude or b.id not in exclude]
        scored = sorted(self.score(question, candidates, cfg), key=lambda x: (-x[1], x[0].id))
        tier1 = [(b, s) for b, s in scored if b.tier == 1][: cfg.tier1_max]
        if not tier1:
            chosen = [b for b, _ in scored[:limit]]
        else:
            chosen = [b for b, _ in tier1[: cfg.tier1_included]]
            per_section: Counter = Counter()
            t2 = []
            for b, _ in scored:
                if b.tier == 1 or len(t2) >= cfg.tier2_included:
                    continue
                if per_section[b.section] >= cfg.tier2_per_section:
                    continue
                per_section[b.section] += 1
                t2.append(b)
            chosen = (chosen + t2)[:limit]
        if update_counts:
            for b in chosen:
                b.uses += 1
        return chosen
