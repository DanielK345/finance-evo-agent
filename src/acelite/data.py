"""
ViNumQA splits as items. Each generator prompt has the context layout it was measured with:
ace_vi "plain" (text, Bảng, text) and vinumqa (Pre-text / Post-text / clean table).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .dsl import count_ops, gold_value

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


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


def build_context(raw: dict, prompt: str = "ace_vi") -> str:
    pre = " ".join(raw.get("pre_text") or []).strip()
    post = " ".join(raw.get("post_text") or []).strip()
    if prompt == "vinumqa":
        return f"Pre-text: {pre}\nPost-text: {post}\nBảng:\n{format_table(raw.get('table') or [])}"
    table = "\n".join(" | ".join(str(c) for c in row) for row in raw.get("table") or []).strip()
    return "\n\n".join(p for p in (pre, "Bảng:\n" + table if table else "", post) if p).strip()


def load_split(split: str, data_dir: Path = DATA_DIR, prompt: str = "ace_vi") -> list[Item]:
    rows = json.loads((Path(data_dir) / f"{split}.json").read_text(encoding="utf-8"))
    items = []
    for i, r in enumerate(rows):
        qa = r.get("qa") or {}
        program = (qa.get("program") or "").strip()
        exe = str(qa.get("exe_ans", "")).strip()
        table = r.get("table") or []
        items.append(Item(
            qid=str(r.get("id", i)), question=(qa.get("question") or "").strip(), context=build_context(r, prompt),
            table=table, program=program, exe_ans=exe,
            gold_val=gold_value(exe, program, table) if (program or exe) else None, n_steps=count_ops(program),
        ))
    return items
