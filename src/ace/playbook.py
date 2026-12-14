"""
ace/playbook.py — The ACE playbook: at most N short rules in 5 sections.

Stored as plain text (playbook.md) plus per-bullet metadata
(playbook_meta.json) next to it.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

SECTIONS: dict[str, str] = {
    "ns": "Chiến lược số học (Numerical Strategies)",
    "tr": "Quy tắc đọc bảng và số liệu (Table Reading Rules)",
    "pg": "Lập chương trình (Program Generation)",
    "ce": "Lỗi thường gặp (Common Errors)",
    "ct": "Mẹo đọc bối cảnh (Context Tips)",
}


@dataclass
class Bullet:
    id: str
    section: str
    text: str
    cluster: str = ""
    helpful: int = 0
    harmful: int = 0
    uses: int = 0                     # times retrieved during training
    birth_step: int = 0
    birth_outer_iter: int = 0
    tier: int = 2                     # 1 = proven (lift held), 2 = everything else
    lift_history: list[float] = field(default_factory=list)
    lift_ema: Optional[float] = None
    tier1_outer_iters: list[int] = field(default_factory=list)  # outer iterations it ended in Tier 1
    origin: str = "reflector"         # reflector | demoted | seed
    source_qid: str = ""

    def render(self) -> str:
        return f"[{self.id}] {self.text}"

    @property
    def value(self) -> float:
        tagged = self.helpful + self.harmful
        return 0.5 if tagged == 0 else self.helpful / (tagged + 1)

    @classmethod
    def from_dict(cls, d: dict) -> "Bullet":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


class Playbook:
    def __init__(self, max_bullets: int = 30):
        self.max_bullets = max_bullets
        self.bullets: dict[str, Bullet] = {}
        self.counters: dict[str, int] = {s: 0 for s in SECTIONS}
        self.version = 0

    # ------------------------------------------------------------------
    @classmethod
    def empty(cls, max_bullets: int = 30) -> "Playbook":
        return cls(max_bullets=max_bullets)

    def copy(self) -> "Playbook":
        return copy.deepcopy(self)

    def __len__(self) -> int:
        return len(self.bullets)

    def __iter__(self):
        return iter(self.bullets.values())

    def get(self, bullet_id: str) -> Optional[Bullet]:
        return self.bullets.get(bullet_id)

    def list(self) -> list[Bullet]:
        return list(self.bullets.values())

    def by_section(self, section: str) -> list[Bullet]:
        return [b for b in self.bullets.values() if b.section == section]

    def by_cluster(self, cluster: str) -> list[Bullet]:
        return [b for b in self.bullets.values() if b.cluster == cluster]

    def tier1(self) -> list[Bullet]:
        return [b for b in self.bullets.values() if b.tier == 1]

    # ------------------------------------------------------------------
    def choose_section(self, preferred: str) -> str:
        """ACE: if a section holds more than half of a playbook with >= 8 bullets, use another."""
        preferred = preferred if preferred in SECTIONS else "ce"
        n = len(self.bullets)
        if n >= 8 and len(self.by_section(preferred)) > n / 2:
            others = sorted((s for s in SECTIONS if s != preferred), key=lambda s: len(self.by_section(s)))
            return others[0]
        return preferred

    def add(
        self,
        text: str,
        section: str,
        cluster: str = "",
        step: int = 0,
        outer_iter: int = 0,
        origin: str = "reflector",
        source_qid: str = "",
    ) -> Bullet:
        section = self.choose_section(section)
        self.counters[section] = self.counters.get(section, 0) + 1
        bullet_id = f"{section}-{self.counters[section]:05d}"
        bullet = Bullet(
            id=bullet_id,
            section=section,
            text=text.strip(),
            cluster=cluster,
            birth_step=step,
            birth_outer_iter=outer_iter,
            origin=origin,
            source_qid=source_qid,
        )
        self.bullets[bullet_id] = bullet
        self.version += 1
        return bullet

    def remove(self, bullet_id: str) -> Optional[Bullet]:
        b = self.bullets.pop(bullet_id, None)
        if b is not None:
            self.version += 1
        return b

    def apply_tags(self, tags: Iterable[dict]) -> int:
        """Reflector bullet tags: {"id": ..., "tag": helpful|harmful|neutral}. Returns tags applied."""
        n = 0
        for t in tags or []:
            if not isinstance(t, dict):
                continue
            b = self.bullets.get(str(t.get("id", "")).strip())
            tag = str(t.get("tag", "")).strip().lower()
            if b is None:
                continue
            if tag == "helpful":
                b.helpful += 1
                n += 1
            elif tag == "harmful":
                b.harmful += 1
                n += 1
        return n

    # ------------------------------------------------------------------
    def to_markdown(self) -> str:
        lines = []
        for sec, title in SECTIONS.items():
            lines.append(f"## {title}")
            for b in self.by_section(sec):
                lines.append(f"- {b.render()}")
        return "\n".join(lines) + "\n"

    def to_meta(self) -> dict:
        return {
            "max_bullets": self.max_bullets,
            "version": self.version,
            "counters": dict(self.counters),
            "bullets": [asdict(b) for b in self.bullets.values()],
        }

    @classmethod
    def from_meta(cls, meta: dict) -> "Playbook":
        pb = cls(max_bullets=meta.get("max_bullets", 30))
        pb.version = meta.get("version", 0)
        pb.counters.update(meta.get("counters", {}))
        for d in meta.get("bullets", []):
            b = Bullet.from_dict(d)
            pb.bullets[b.id] = b
        return pb

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "playbook.md").write_text(self.to_markdown(), encoding="utf-8")
        tmp = directory / "playbook_meta.json.tmp"
        tmp.write_text(json.dumps(self.to_meta(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(directory / "playbook_meta.json")
        return directory

    @classmethod
    def load(cls, directory: Path) -> "Playbook":
        meta_path = Path(directory) / "playbook_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No playbook_meta.json in {directory}")
        return cls.from_meta(json.loads(meta_path.read_text(encoding="utf-8")))

    def summary(self) -> dict:
        return {
            "size": len(self.bullets),
            "tier1": len(self.tier1()),
            "by_section": {s: len(self.by_section(s)) for s in SECTIONS},
        }
