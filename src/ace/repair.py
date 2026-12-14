"""
ace/repair.py — One rewrite attempt for a program the executor rejects.

Follows ViNumQA's repair step (vinumqa/prompts.py::PromptKit.step_sua, MIT):
tell the model the concrete reason (a generic "it is wrong" usually gets the
same program back) and ask for a runnable rewrite. Only programs that do not
run are sent; nothing here looks at gold answers, so it is legitimate on dev
and test.
"""

from __future__ import annotations

import re
from typing import Optional

from src.evaluator.metrics import TABLE_OPS, split_steps
from src.executor.prompts import ANSWER_BLOCK

_OP_CALL = re.compile(r"\b(add|subtract|multiply|divide|exp|greater|table_(?:max|min|sum|average))\s*\(", re.I)
_REF = re.compile(r"#(\d+)")

REASONS = {
    "no_program": "Không tìm thấy chương trình trong câu trả lời.",
    "nested": "Có phép toán LỒNG trong tham số. Tách ra viết lần lượt và nối bằng #0, #1.",
    "reference": "#N trỏ tới phép chưa tồn tại. Ở phép thứ i chỉ được dùng #N với N < i.",
    "table": "Nhãn truyền cho table_* KHÔNG khớp hàng nào. Nhãn phải là chuỗi ở Ô ĐẦU TIÊN của một dòng "
             "trong bảng, chép NGUYÊN VĂN, đừng truyền tên cột hay năm.",
    "other": "Chương trình không chạy được (sai cú pháp, sai số tham số, tham số không phải số, hoặc chia cho 0).",
}


def why_rejected(program: Optional[str], table: Optional[list] = None) -> str:
    """Key of REASONS for a program that does not execute."""
    if not program:
        return "no_program"
    steps = split_steps(program)
    for i, (op, args) in enumerate(steps):
        if _OP_CALL.search(args):
            return "nested"
        if any(int(n) >= i for n in _REF.findall(args)):
            return "reference"
    if any(op in TABLE_OPS for op, _ in steps):
        return "table"
    return "other"


def repair_turns(program: Optional[str], table: Optional[list] = None) -> list[dict]:
    """The two turns appended to the original chat: what the model wrote, then why it was rejected."""
    said = f"```plaintext\nprogram: {program}\n```" if program else "(không có chương trình)"
    ask = (
        f"Máy đã chạy thử chương trình trên và TỪ CHỐI. Lý do: {REASONS[why_rejected(program, table)]}\n"
        "Hãy viết lại chương trình cho CHẠY ĐƯỢC, giữ nguyên cách hiểu bài nếu nó vốn đúng. "
        "Chỉ trả lời bằng đúng khối sau, không giải thích dài:\n"
        f"{ANSWER_BLOCK}"
    )
    return [{"role": "assistant", "content": said}, {"role": "user", "content": ask}]
