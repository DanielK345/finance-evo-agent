"""
Chat messages for one question: a fixed system prompt, playbook rules in a recall
turn, the question last (SGLang caches the shared prefix).

ace_vi   the kNN examples open the user message.
vinumqa  the kNN examples replace the two fixed ones inside the system prompt.
"""

from __future__ import annotations

from .ace_vi_prompt import ACE_VI_SHORT_SYSTEM_PROMPT, ACE_VI_SYSTEM_PROMPT, ACE_VI_TAILS, EXAMPLES_HEADER
from .vinumqa_prompt import EXAMPLES_START, QUESTION_START, USER_TAILS, USER_TEMPLATE, VINUMQA_SYSTEM_PROMPT

NOTE_LABEL = "Lưu ý khi giải"
RECALL_QUESTION = "Trước khi vào câu hỏi chính, bạn có nhớ những chiến lược đã học được từ các bài toán trước không?"
RECALL_ANSWER = (
    "Đây là các chiến lược tôi đã rút ra khi giải các bài hỏi đáp tài chính tương tự. "
    "Tôi sẽ dùng chúng như gợi ý phụ, nhưng các quy tắc trong system prompt luôn được ưu tiên.\n\n"
    "{bullets}\n\nTôi đã sẵn sàng cho câu hỏi."
)
ANSWER_BLOCK = "```plaintext\nprogram: <chương trình DSL>\nanswer: <kết quả>\n```"
REPAIR_REASONS = {
    "no_program": "Không tìm thấy chương trình trong câu trả lời.",
    "nested": "Có phép toán LỒNG trong tham số. Tách ra viết lần lượt và nối bằng #0, #1.",
    "reference": "#N trỏ tới phép chưa tồn tại. Ở phép thứ i chỉ được dùng #N với N < i.",
    "table": "Nhãn truyền cho table_* KHÔNG khớp hàng nào. Nhãn phải là chuỗi ở Ô ĐẦU TIÊN của một dòng "
             "trong bảng, chép NGUYÊN VĂN, đừng truyền tên cột hay năm.",
    "other": "Chương trình không chạy được (sai cú pháp, sai số tham số, tham số không phải số, hoặc chia cho 0).",
}


def system_message(examples: str = "") -> str:
    text = VINUMQA_SYSTEM_PROMPT.strip() + "\n"
    if examples.strip():
        i, j = text.index(EXAMPLES_START), text.index(QUESTION_START)
        text = text[:i] + EXAMPLES_START + "\n" + examples.strip() + "\n" + text[j:]
    return text


def user_message(prompt: str, context: str, question: str, reasoning: str, examples: str, note: str = "") -> str:
    if prompt == "vinumqa":
        return USER_TEMPLATE.format(question=question, passage=context, tail=USER_TAILS[reasoning])
    parts = [EXAMPLES_HEADER + "\n" + examples.strip()] if examples.strip() else []
    parts.append(f"Bối cảnh:\n{context}\n\nCâu hỏi: {question}")
    if note:
        parts.append(f"{NOTE_LABEL}: {note}")
    parts.append(ACE_VI_TAILS[reasoning])
    return "\n\n".join(parts)


def build_messages(context: str, question: str, reasoning: str, examples: str = "",
                   bullets: list[str] | None = None, prompt: str = "ace_vi", note: str = "") -> list[dict]:
    if prompt == "vinumqa":
        system = system_message(examples)
    else:
        system = ACE_VI_SHORT_SYSTEM_PROMPT if prompt == "ace_vi_short" else ACE_VI_SYSTEM_PROMPT
    messages = [{"role": "system", "content": system}]
    if bullets:
        messages.append({"role": "user", "content": RECALL_QUESTION})
        messages.append({"role": "assistant", "content": RECALL_ANSWER.format(bullets="\n".join(bullets))})
    messages.append({"role": "user", "content": user_message(prompt, context, question, reasoning, examples, note)})
    return messages


def repair_turns(program: str | None, reason: str) -> list[dict]:
    said = f"```plaintext\nprogram: {program}\n```" if program else "(không có chương trình)"
    ask = (f"Máy đã chạy thử chương trình trên và TỪ CHỐI. Lý do: {REPAIR_REASONS[reason]}\n"
           "Hãy viết lại chương trình cho CHẠY ĐƯỢC, giữ nguyên cách hiểu bài nếu nó vốn đúng. "
           f"Chỉ trả lời bằng đúng khối sau, không giải thích dài:\n{ANSWER_BLOCK}")
    return [{"role": "assistant", "content": said}, {"role": "user", "content": ask}]
