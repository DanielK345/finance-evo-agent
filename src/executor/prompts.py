from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.strategy.models import FewShotExample, Strategy

_SYSTEM_MESSAGE = (
    "Bạn là một trợ lý AI chuyên phân tích tài chính tiếng Việt. "
    "Nhiệm vụ của bạn là viết chương trình dạng các hàm toán học để trả lời câu hỏi dựa trên văn bản và bảng số liệu được cung cấp."
)

_DSL_BLOCK = """QUY TẮC VIẾT CHƯƠNG TRÌNH:
1. ƯU TIÊN HÀNG ĐẦU: Trước khi viết chương trình, hãy xác định và liệt kê tất cả các số liệu liên quan đến câu hỏi cùng với ngữ cảnh của chúng (ví dụ: năm, đơn vị, đối tượng). Chỉ sau khi chắc chắn đã có đủ dữ liệu đúng thì mới xây dựng chương trình.
2. ĐỌC KỸ CÂU HỎI để xác định các số liệu cần thiết. Chú ý kỹ đến ngữ cảnh (năm, đơn vị, đối tượng) của từng con số trong văn bản/bảng để trích xuất cho chính xác.
3. Sau khi đã có đủ số liệu, chọn phép toán phù hợp và xây dựng chương trình DSL.
4. Mỗi bước là một hàm riêng biệt, phân cách bằng dấu phẩy.
5. KHÔNG lồng hàm vào nhau (không dùng divide(table_average(...), ...)).
6. Dùng #0, #1, #2... để tham chiếu kết quả của bước trước (bắt đầu từ #0).
7. Tên cột/hàng trong table_xxx KHÔNG dùng dấu ngoặc kép.
8. table_xxx chỉ nhận đúng 2 tham số: (tên_hàng, none).
9. Số âm viết trực tiếp: add(-167.4, -53.3) — không dùng ngoặc thêm.
10. CỰC KỲ QUAN TRỌNG VỀ TỶ LỆ PHẦN TRĂM: Kết quả đầu ra của chương trình PHẢI luôn ở dạng tỷ lệ thập phân (ví dụ: 0.05 thay vì 5%, hay 0.03124 thay vì 3.124%). Tuyệt đối KHÔNG nhân thêm 100 ở bước cuối cùng của chương trình (KHÔNG dùng multiply(#X, 100) cho các câu hỏi tính phần trăm).
11. CỰC KỲ QUAN TRỌNG KHI TÍNH TĂNG TRƯỞNG/TỶ LỆ: Khi tính toán tốc độ tăng trưởng hoặc tỷ lệ thay đổi (ví dụ: (mới - cũ) / cũ), phép chia (divide) PHẢI LUÔN LUÔN sử dụng giá trị GỐC (số liệu của kỳ trước/cũ hơn) làm mẫu số.
12. CỰC KỲ QUAN TRỌNG: Nếu cần một giá trị cụ thể từ bảng (ví dụ: doanh thu năm 2022), KHÔNG dùng hàm table_xxx. Hãy tự đọc bảng và viết TRỰC TIẾP con số đó vào hàm toán học.
13. CỰC KỲ QUAN TRỌNG: Nếu câu hỏi yêu cầu tính chênh lệch hoặc so sánh đơn thuần mà không có từ 'phần trăm' hoặc '%', chỉ sử dụng duy nhất phép trừ (subtract) — KHÔNG tự động thêm bước chia (divide) để tính tỷ lệ.

Ví dụ đúng:
  subtract(108.50, 100), divide(#0, 100) (Trích xuất trực tiếp số 108.50 và 100 từ văn bản/bảng)
  table_max(Lãi ròng, none), table_min(Lãi ròng, none), subtract(#0, #1) (Tính max/min trên toàn bộ hàng)
  divide(115.18, 100), divide(113.68, 100), subtract(#0, 1), subtract(#1, 1), add(#2, #3), divide(#4, 2)
"""


def build_few_shot_block(examples: list["FewShotExample"]) -> str:
    """Format a list of few-shot examples into a single string block."""
    if not examples:
        return ""

    parts = ["Dưới đây là một số ví dụ mẫu:\n"]
    for idx, ex in enumerate(examples, start=1):
        is_full_cot = ex.reasoning and "</think>" in ex.reasoning
        if is_full_cot:
            parts.append(
                f"Ví dụ {idx}:\n"
                f"Đoạn văn: {ex.passage}\n"
                f"Câu hỏi: {ex.question}\n"
                f"Câu trả lời:\n{ex.reasoning}\n"
            )
        else:
            reasoning_part = f"\nGiải thích: {ex.reasoning}" if ex.reasoning else ""
            parts.append(
                f"Ví dụ {idx}:\n"
                f"Đoạn văn: {ex.passage}\n"
                f"Câu hỏi: {ex.question}\n"
                f"Chương trình: {ex.answer}{reasoning_part}\n"
            )
    parts.append("---\nBây giờ hãy giải câu hỏi dưới đây:\n")
    return "\n".join(parts)


def output_rule(cot_format, allow_invalid: bool = True) -> str:
    """
    Output-format instruction appended to the question (CoT JSON or one PROGRAM: line).
    allow_invalid=False (EvoACE) drops the "PROGRAM: invalid" escape: in the smoke run the
    model used it on answerable questions, and a guess can still score while "invalid" never can.
    """
    if cot_format != "none":
        return (
            "Quy tắc đầu ra cho mô hình lập luận (CoT):\n"
            "1. Hãy trình bày quá trình lập luận và suy nghĩ thật ngắn gọn bên trong cặp thẻ <think>...</think> (tập trung hoàn toàn vào công thức toán học và các bước tính toán, KHÔNG viết dông dài hay lặp lại câu hỏi).\n"
            "2. Ngay sau thẻ đóng </think>, hãy trả về một khối JSON duy nhất chứa câu trả lời với cấu trúc và 3 khóa chính xác như sau (KHÔNG thêm bất kỳ văn bản nào bên ngoài khối JSON này):\n"
            "{\n"
            '  "Reasoning": "Giải thích ngắn gọn bằng tiếng Việt (tối đa 2-3 câu) về cách tính toán",\n'
            '  "Program syntax": "Chương trình toán học dạng phẳng viết theo DSL (ví dụ: subtract(7.758, 7.523), divide(#0, 7.523))",\n'
            '  "Numerical result": "Kết quả số học tính toán cuối cùng ở dạng số hoặc tỷ lệ thập phân (ví dụ: 0.03124)"\n'
            "}\n"
            '3. Trường "Program syntax" phải chứa đúng chương trình DSL, KHÔNG dùng markdown, dấu ngoặc kép, hoặc giải thích bổ sung.\n'
            "Chú ý: KHÔNG đặt khối JSON bên trong bất kỳ thẻ block code markdown nào khác, chỉ trả về khối JSON trần ngay sau </think>."
        )
    if not allow_invalid:
        return (
            "Chỉ trả về một dòng duy nhất bắt đầu bằng PROGRAM: theo đúng cú pháp DSL. "
            "KHÔNG thêm giải thích, bình luận, thẻ code markdown, hay bất kỳ văn bản nào khác. "
            "Luôn viết chương trình hợp lý nhất từ các số trong bối cảnh, kể cả khi không chắc chắn. "
            "Tên hàng trong table_xxx viết y như trong bảng, KHÔNG đặt trong dấu nháy.\n"
            "Ví dụ: PROGRAM: subtract(108.50, 100), divide(#0, 100)"
        )
    return (
        "Chỉ trả về một dòng duy nhất bắt đầu bằng PROGRAM: theo đúng cú pháp DSL. "
        "KHÔNG thêm giải thích, bình luận, thẻ code markdown, hay bất kỳ văn bản nào khác. "
        "Nếu bạn không thể tạo ra chương trình DSL hợp lệ, hãy trả về EXACTLY: PROGRAM: invalid\n"
        "Ví dụ: PROGRAM: subtract(108.50, 100), divide(#0, 100)"
    )


REASONING_MODES = ("none", "brief", "think")

# The answer block every reasoning mode ends with (ViNumQA's format; extract_program reads it).
ANSWER_BLOCK = "```plaintext\nprogram: <chương trình DSL>\nanswer: <kết quả>\n```"


def reasoning_rule(reasoning: str) -> str:
    """
    Output instruction of the EvoACE layout for one reasoning mode.

    none   one PROGRAM: line, no reasoning (cheapest; the smoke runs used it).
    brief  thinking off; a short analysis in Vietnamese, then the answer block.
           The ACE-FinQA thesis generator works like this (50-700 tokens).
    think  the model's thinking mode is on (the chat template opens <think>);
           after it, the answer block. ViNumQA's measured setting.
    """
    if reasoning == "none":
        return output_rule("none", allow_invalid=False)
    if reasoning == "brief":
        return (
            "Phân tích ngắn gọn bằng tiếng Việt (vài dòng): chỉ ra các số liệu cần dùng (năm, đơn vị, hàng) "
            "và phép toán phù hợp với câu hỏi. Sau đó viết câu trả lời cuối cùng trong đúng một khối:\n"
            f"{ANSWER_BLOCK}\n"
            "Luôn viết chương trình hợp lý nhất, kể cả khi không chắc chắn. Dừng ngay sau khối này."
        )
    if reasoning == "think":
        return (
            "Phân tích bằng tiếng Việt, rồi viết câu trả lời cuối cùng trong đúng một khối:\n"
            f"{ANSWER_BLOCK}\n"
            "Luôn viết chương trình hợp lý nhất, kể cả khi không chắc chắn. Dừng trả lời sau khối này."
        )
    raise ValueError(f"reasoning must be one of {REASONING_MODES}, not {reasoning!r}")


def build_prompt(strategy: "Strategy", passage: str, question: str) -> str:
    """Construct the user-facing prompt for one example."""
    few_shot_block = build_few_shot_block(strategy.few_shot_examples)

    parts = [strategy.prompt_template.strip(), _DSL_BLOCK]
    if few_shot_block:
        parts.append(few_shot_block)

    parts.append(f"Bối cảnh:\n{passage}\n\nCâu hỏi: {question}")
    user_message = "\n\n".join(parts)
    user_message += "\n\n" + output_rule(strategy.cot_format)
    return user_message


# ---------------------------------------------------------------------------
# EvoACE prompt layout (docs/innovations/EVOAGENT_ACE_COMBINED.md, 4.3)
# ---------------------------------------------------------------------------
# Everything fixed for a scaffold goes in the system message so SGLang's radix
# cache shares it across every question; the playbook bullets (which vary per
# question) come in a recall turn after it; the question comes last.

RECALL_QUESTION = (
    "Trước khi vào câu hỏi chính, bạn có nhớ những chiến lược đã học được "
    "từ các bài toán trước không?"
)
RECALL_ANSWER = (
    "Đây là các chiến lược tôi đã rút ra khi giải các bài hỏi đáp tài chính tương tự. "
    "Tôi sẽ dùng chúng như gợi ý phụ, nhưng các quy tắc trong system prompt luôn được ưu tiên.\n\n"
    "{bullets}\n\nTôi đã sẵn sàng cho câu hỏi."
)
PROMOTED_HEADER = "QUY TẮC ĐÃ ĐƯỢC KIỂM CHỨNG (áp dụng cho mọi câu hỏi):"
TRAIN_EXAMPLES_HEADER = "Các câu hỏi tương tự đã có lời giải đúng (tham khảo cách lập chương trình):"


def scaffold_layout(strategy: "Strategy") -> str:
    """'vinumqa' when the scaffold's template is a whole system prompt (ViNumQA's), else 'evoace'."""
    return (getattr(strategy.metadata, "extra", None) or {}).get("layout", "evoace")


def _promoted_block(strategy: "Strategy") -> str:
    promoted = [r.strip() for r in getattr(strategy, "promoted_rules", []) or [] if r.strip()]
    return PROMOTED_HEADER + "\n" + "\n".join(f"- {r}" for r in promoted) if promoted else ""


def replace_examples(template: str, examples_block: str) -> "str | None":
    """
    ViNumQA's thay_vi_du: the text between EXAMPLES_START and QUESTION_START becomes
    `examples_block`; everything else stays character for character. None if the
    template has no such block (a proposed scaffold, say).
    """
    from src.executor.prompt_vinumqa import EXAMPLES_START, QUESTION_START

    i, j = template.find(EXAMPLES_START), template.find(QUESTION_START)
    if i == -1 or j == -1 or j <= i:
        return None
    return template[:i] + EXAMPLES_START + "\n" + examples_block.strip() + "\n" + template[j:]


def _vinumqa_system_message(strategy: "Strategy", examples_block: str = "") -> str:
    """
    The scaffold's template is the whole system prompt; retrieved examples replace
    its two fixed ones; promoted rules go just before the examples.
    """
    from src.executor.prompt_vinumqa import EXAMPLES_START

    text = strategy.prompt_template.strip() + "\n"
    if examples_block.strip():
        text = replace_examples(text, examples_block) or text
    promoted = _promoted_block(strategy)
    if promoted:
        i = text.find(EXAMPLES_START)
        text = (text[:i] + promoted + "\n" + text[i:]) if i != -1 else (text + "\n" + promoted + "\n")
    return text


def build_system_message(strategy: "Strategy", examples_block: str = "") -> str:
    """
    System message for the EvoACE layout: role, DSL rules, scaffold instruction, promoted rules, few-shot.
    `examples_block` is used only by the vinumqa layout (it replaces the template's fixed examples).
    """
    if scaffold_layout(strategy) == "vinumqa":
        return _vinumqa_system_message(strategy, examples_block)
    parts = [_SYSTEM_MESSAGE, _DSL_BLOCK.strip()]
    instruction = strategy.prompt_template.strip()
    if instruction:
        parts.append(instruction)
    promoted = [r.strip() for r in getattr(strategy, "promoted_rules", []) or [] if r.strip()]
    if promoted:
        parts.append(PROMOTED_HEADER + "\n" + "\n".join(f"- {r}" for r in promoted))
    few_shot_block = build_few_shot_block(strategy.few_shot_examples)
    if few_shot_block:
        parts.append(few_shot_block.replace("\n---\nBây giờ hãy giải câu hỏi dưới đây:\n", "").strip())
    return "\n\n".join(parts)


def build_messages(
    strategy: "Strategy",
    passage: str,
    question: str,
    bullets: "list[str] | None" = None,
    train_examples: "list[tuple[str, str]] | None" = None,
    reasoning: str = "none",
    examples_block: str = "",
) -> list[dict]:
    """
    Chat messages for one question in the EvoACE layout.

    bullets: rendered playbook bullets, e.g. "[pg-00001] Khi ..., dùng ...".
    train_examples: (question, gold_program) pairs; training-only few-shot for
        multi-step questions. Never pass these for dev or test.
    reasoning: none | brief | think (see reasoning_rule). A scaffold whose
        cot_format is not "none" keeps its own CoT JSON output rule.
    examples_block: retrieved TRAIN examples (ace/examples.py), legitimate for
        dev and test. The vinumqa layout puts them in place of its two fixed
        examples; otherwise they open the user message.
    """
    in_system = bool(examples_block.strip()) and scaffold_layout(strategy) == "vinumqa" \
        and replace_examples(strategy.prompt_template, examples_block) is not None
    messages = [{"role": "system", "content": build_system_message(strategy, examples_block if in_system else "")}]
    if bullets:
        messages.append({"role": "user", "content": RECALL_QUESTION})
        messages.append(
            {"role": "assistant", "content": RECALL_ANSWER.format(bullets="\n".join(bullets))}
        )
    parts = []
    if examples_block.strip() and not in_system:
        parts.append(TRAIN_EXAMPLES_HEADER + "\n" + examples_block.strip())
    if train_examples:
        lines = [TRAIN_EXAMPLES_HEADER]
        for q, prog in train_examples:
            lines.append(f"- Câu hỏi: {q}\n  Chương trình: {prog}")
        parts.append("\n".join(lines))
    if scaffold_layout(strategy) == "vinumqa" and strategy.cot_format == "none":
        from src.executor.prompt_vinumqa import USER_TAILS, USER_TEMPLATE

        if reasoning not in USER_TAILS:
            raise ValueError(f"reasoning must be one of {REASONING_MODES}, not {reasoning!r}")
        parts.append(USER_TEMPLATE.format(question=question, passage=passage, tail=USER_TAILS[reasoning]))
        messages.append({"role": "user", "content": "\n\n".join(parts)})
        return messages
    parts.append(f"Bối cảnh:\n{passage}\n\nCâu hỏi: {question}")
    if strategy.cot_format != "none":
        parts.append(output_rule(strategy.cot_format, allow_invalid=False))
    else:
        parts.append(reasoning_rule(reasoning))
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


__all__ = [
    "ANSWER_BLOCK",
    "PROMOTED_HEADER",
    "REASONING_MODES",
    "RECALL_ANSWER",
    "RECALL_QUESTION",
    "_DSL_BLOCK",
    "_SYSTEM_MESSAGE",
    "build_few_shot_block",
    "build_messages",
    "build_prompt",
    "build_system_message",
    "output_rule",
    "reasoning_rule",
    "replace_examples",
    "scaffold_layout",
]
