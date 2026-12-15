"""
Case memory: one pass of the solver over the TRAIN questions the kNN bank can show.

solved   the case keeps the model's own short analysis, so the example shows the reasoning too;
failed   the model writes one note knowing the gold program. The note is kept only if the
         question is then solved with it: gold and the executor do the reflector's job.

Train only, so it is legitimate on dev and test.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

from .data import Item
from .dsl import ea_match, execute, extract_program
from .generator import Generator
from .prompts import build_messages

MAX_ANALYSIS_CHARS = 700
NOTE_TOKENS = 120
NOTE_ASK = (
    "Chương trình trên SAI. Chương trình đúng là:\nprogram: {gold}\n"
    "Viết MỘT câu lưu ý ngắn (tối đa 30 từ) bằng tiếng Việt, bắt đầu bằng \"Khi\", để giải đúng câu hỏi cùng "
    "dạng: dấu hiệu trong câu hỏi, chọn số theo vai trò nào, dùng phép nào. KHÔNG ghi con số, năm hay tên riêng. "
    "Chỉ trả lời đúng câu đó."
)


def analysis_of(raw: str) -> Optional[str]:
    """The text before the answer block, when it is short enough to be worth its tokens."""
    if "```" not in raw:
        return None
    text = raw.split("```", 1)[0].strip()
    return text if 0 < len(text) <= MAX_ANALYSIS_CHARS else None


def note_of(raw: str, item: Item) -> Optional[str]:
    """First line of the reply, or None if it is the wrong size or copies this case's numbers."""
    line = next((x.strip() for x in raw.splitlines() if x.strip()), "")
    line = re.sub(r"^(lưu ý( khi giải)?\s*:)\s*", "", line.strip("\"*- "), flags=re.I).strip("\"* ")
    if not 20 <= len(line) <= 220:
        return None
    own = set(re.findall(r"\d{3,}", f"{item.question} {item.context} {item.program}")) - {"100", "1000"}
    return None if own & set(re.findall(r"\d{3,}", line)) else line


def build_memory(gen: Generator, limit: int = 0, chunk: int = 256,
                 on_chunk: Optional[Callable[[], None]] = None) -> tuple[dict, dict]:
    """(memory by qid, counts). gen must be a greedy solver with a kNN bank."""
    bank, cfg = gen.bank, gen.cfg
    cases = bank.items[:limit] if limit else bank.items
    memory: dict[str, dict] = {}
    stats = {"cases": len(cases), "solved": 0, "with_analysis": 0, "failed": 0, "notes": 0, "notes_kept": 0}

    def prompts_for(items, note_by_id=None):
        return [build_messages(it.context, it.question, cfg.reasoning, bank.block(it), None, cfg.prompt,
                               note=(note_by_id or {}).get(it.qid, "")) for it in items]

    for start in range(0, len(cases), chunk):
        part = cases[start: start + chunk]
        preds = gen.run(part)
        failed = []
        for it, p in zip(part, preds):
            if not p.ea:
                failed.append((it, p))
                continue
            stats["solved"] += 1
            analysis = None if p.repaired else analysis_of(p.raw)
            if analysis:
                stats["with_analysis"] += 1
                memory[it.qid] = {"analysis": analysis, "program": p.program}
        stats["failed"] += len(failed)

        asks = []
        for (it, p), messages in zip(failed, prompts_for([it for it, _ in failed])):
            said = f"```plaintext\nprogram: {p.program}\n```" if p.program else "(không có chương trình)"
            asks.append(messages + [{"role": "assistant", "content": said},
                                    {"role": "user", "content": NOTE_ASK.format(gold=it.program)}])
        replies = gen._generate([gen.model.prompt(m, False) for m in asks], NOTE_TOKENS) if asks else []
        notes = {it.qid: n for (it, _), (raw, _, _) in zip(failed, replies) if (n := note_of(raw, it))}
        stats["notes"] += len(notes)

        noted = [it for it, _ in failed if it.qid in notes]
        outs = gen._generate([gen.model.prompt(m, False) for m in prompts_for(noted, notes)], cfg.max_tokens) \
            if noted else []
        for it, (raw, _, _) in zip(noted, outs):
            program = extract_program(raw)
            if program and ea_match(execute(program, it.table), it.gold_val):
                stats["notes_kept"] += 1
                memory[it.qid] = {"note": notes[it.qid]}
        if on_chunk:
            on_chunk()
        print(f"memory {min(start + chunk, len(cases))}/{len(cases)} {stats}", flush=True)
    return memory, stats
