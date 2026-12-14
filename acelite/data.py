"""ViNumQA splits as items, with ViNumQA's context layout (Pre-text / Post-text / Bảng)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .dsl import count_ops, gold_value

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Item:
    qid: str
    question: str
    context: str = ""
    table: list = field(default_factory=list)
    program: str = ""                  # gold
    exe_ans: str = ""
    gold_val: Optional[float] = None
    n_steps: int = 0


def _cell(c) -> str:
    return str(c).replace("$", "").replace(",", "").strip()


def format_table(table: list) -> str:
    """Value cells without '$' and thousands commas; row labels verbatim (table_* matches them)."""
    rows = [r for r in (table or []) if isinstance(r, list) and r]
    if not rows:
        return "Không có bảng."
    lines = [" | ".join([str(r[0]).strip()] + [_cell(c) for c in r[1:]]) for r in rows]
    return "\n".join([lines[0], " | ".join(["---"] * len(rows[0]))] + lines[1:])


def build_context(raw: dict) -> str:
    pre = " ".join(raw.get("pre_text") or []).strip()
    post = " ".join(raw.get("post_text") or []).strip()
    return f"Pre-text: {pre}\nPost-text: {post}\nBảng:\n{format_table(raw.get('table') or [])}"


def load_split(split: str, data_dir: Path = DATA_DIR) -> list[Item]:
    rows = json.loads((Path(data_dir) / f"{split}.json").read_text(encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        qa = r.get("qa") or {}
        program = (qa.get("program") or "").strip()
        exe = str(qa.get("exe_ans", "")).strip()
        table = r.get("table") or []
        items.append(Item(
            qid=str(r.get("id", i)), question=(qa.get("question") or "").strip(), context=build_context(r),
            table=table, program=program, exe_ans=exe,
            gold_val=gold_value(exe, program, table) if (program or exe) else None, n_steps=count_ops(program),
        ))
    return items
