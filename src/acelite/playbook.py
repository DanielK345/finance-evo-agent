"""The playbook: at most N rules, deduplicated, retrieved by BM25, the least useful evicted first."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .retrieval import BM25, words


@dataclass
class Bullet:
    id: str
    text: str
    step: int = 0
    shown: int = 0
    right: int = 0

    @property
    def score(self) -> float:
        return (self.right + 1) / (self.shown + 2)

    def render(self) -> str:
        return f"[{self.id}] {self.text}"


def jaccard(a: str, b: str) -> float:
    x, y = set(words(a)), set(words(b))
    return len(x & y) / len(x | y) if x | y else 1.0


class Playbook:
    def __init__(self, max_bullets: int = 30, bullets: list[Bullet] | None = None, next_id: int = 1):
        self.max_bullets = max_bullets
        self.bullets = list(bullets or [])
        self.next_id = next_id

    def __len__(self) -> int:
        return len(self.bullets)

    def duplicate_of(self, text: str, threshold: float) -> str | None:
        return next((b.id for b in self.bullets if jaccard(b.text, text) >= threshold), None)

    def add(self, text: str, step: int = 0) -> Bullet:
        if len(self.bullets) >= self.max_bullets:
            self.bullets.remove(min(self.bullets, key=lambda b: (b.score, b.step)))
        bullet = Bullet(id=f"r{self.next_id:03d}", text=text, step=step)
        self.next_id += 1
        self.bullets.append(bullet)
        return bullet

    def retrieve(self, question: str, k: int = 7) -> list[Bullet]:
        if len(self.bullets) <= k:
            return list(self.bullets)
        ranked = BM25([b.text for b in self.bullets]).rank(question)
        rest = sorted((i for i in range(len(self.bullets)) if i not in set(ranked)),
                      key=lambda i: -self.bullets[i].score)
        return [self.bullets[i] for i in (ranked + rest)[:k]]

    def record(self, ids: list[str], right: bool) -> None:
        for b in self.bullets:
            if b.id in ids:
                b.shown += 1
                b.right += int(right)

    def to_dict(self) -> dict:
        return {"max_bullets": self.max_bullets, "next_id": self.next_id, "bullets": [asdict(b) for b in self.bullets]}

    @classmethod
    def from_dict(cls, d: dict) -> "Playbook":
        return cls(d["max_bullets"], [Bullet(**b) for b in d["bullets"]], d["next_id"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Playbook":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def markdown(self) -> str:
        return "\n".join(f"- {b.render()} (shown {b.shown}, right {b.right})" for b in self.bullets) or "(empty)"
