"""
proposer/helpers.py - Helper functions for the proposer module.
"""
from __future__ import annotations
import logging
from typing import Optional

from src.model.helpers import extract_answer
from src.strategy.main import StrategyHistory
from src.strategy.models import CoTFormat, FewShotExample

logger = logging.getLogger(__name__)


def is_valid_dsl_program(program: str) -> bool:
    """
    Validate that the program syntax matches the FinQA DSL constraints.
    - Must not contain '=', '+', '*', or '/' (which indicate raw arithmetic equations, not DSL functions).
    - Can contain minus sign '-' if it represents a negative number (e.g., add(-167.4, -53.3)).
    - Must contain at least one valid DSL operator or a step reference (e.g. #0).
    """
    
    # Reject empty strings or non-strings
    if not program or not isinstance(program, str):
        return False
    
    program = program.strip()
    if not program:
        return False
    
    # List of valid DSL operations
    valid_ops = {
        "add", "subtract", "multiply", "divide", 
        "table_max", "table_min", "table_sum", "table_average",
        "exp", "greater", "abs"
    }
    
    # Reject if contains equals sign (raw equation indicator)
    if "=" in program:
        return False
    
    # Check if at least one valid operation exists by looking for "op(" pattern
    has_valid_op = any(f"{op}(" in program for op in valid_ops)
    has_step_ref = "#" in program
    
    if not (has_valid_op or has_step_ref):
        return False
    
    # Check for nesting: parenthesis depth should never exceed 1
    # Nested calls like divide(table_average(...), ...) would reach depth 2
    max_depth = 0
    current_depth = 0
    
    for char in program:
        if char == '(':
            current_depth += 1
            max_depth = max(max_depth, current_depth)
        elif char == ')':
            current_depth -= 1
    
    # Nesting detected if max_depth > 1
    if max_depth > 1:
        return False
    
    # Check for raw arithmetic operators (+, *, /) at top level (outside all parens)
    # These indicate raw equations, not DSL
    depth = 0
    for char in program:
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
        elif char in ('+', '*', '/') and depth == 0:
            # Raw operator at top level is invalid
            return False
    
    return True


def _build_propose_message(history: StrategyHistory, parent_strategy_id: Optional[str] = None) -> str:
    lines = ["=== Lịch sử chiến lược ==="]
    for s, r in zip(history.strategies, history.reflections):
        acc = f"{s.metadata.dev_accuracy:.3f}" if s.metadata.dev_accuracy is not None else "chưa đánh giá"
        lines.append(
            f"\nIteration {s.metadata.iteration} | ID: {s.id[:8]} | dev_accuracy={acc} | cot={s.cot_format.value}"
        )
        lines.append(f"  Template: {s.prompt_template[:300]!r}")
        if r is not None:
            lines.append(f"  Loại câu hỏi yếu nhất: {min(r.accuracy_by_type, key=r.accuracy_by_type.get) if r.accuracy_by_type else 'unknown'}")
            lines.append(f"  Giả thuyết: {r.hypothesis}")

    # Find parent strategy
    parent_strategy = None
    parent_reflection = None
    if parent_strategy_id is not None:
        for s, r in zip(history.strategies, history.reflections):
            if s.id == parent_strategy_id:
                parent_strategy = s
                parent_reflection = r
                break
    if parent_strategy is None:
        parent_strategy = history.latest_strategy()
        parent_reflection = history.latest_reflection()

    if parent_strategy is not None:
        lines.append("\n=== Chiến lược gốc cần tối ưu (Parent Strategy) ===")
        lines.append(f"ID: {parent_strategy.id[:8]}")
        lines.append(f"CoT: {parent_strategy.cot_format.value}")
        lines.append(f"Template:\n{parent_strategy.prompt_template}")
        if parent_reflection is not None:
            lines.append(f"Giả thuyết từ chiến lược gốc: {parent_reflection.hypothesis}")
            lines.append(f"Tóm tắt hiệu suất: {parent_reflection.summary}")

            # Add a special note if table_op is the weakest category
            if parent_reflection.accuracy_by_type:
                weakest_category = min(parent_reflection.accuracy_by_type, key=parent_reflection.accuracy_by_type.get)
                if weakest_category == 'table_op':
                    lines.append(
                        "\nCHÚ Ý ĐẶC BIỆT: Loại câu hỏi yếu nhất là `table_op`. Tập trung giả thuyết và chiến lược mới vào việc sửa lỗi đọc bảng và sử dụng hàm `table_*`."
                    )
                elif weakest_category == 'division':
                    lines.append(
                        "\nCHÚ Ý ĐẶC BIỆT: Loại câu hỏi yếu nhất là `division`. Các lỗi này thường liên quan đến tính toán tỷ lệ/phần trăm. Hãy đảm bảo giả thuyết và chiến lược mới tập trung vào quy tắc xuất kết quả dưới dạng số thập phân (ví dụ: 0.85) và tuyệt đối không nhân với 100."
                    )

    next_iter = len(history.strategies)
    lines.append(f"\n=== Nhiệm vụ ===")
    lines.append(
        f"Hãy đề xuất một chiến lược mới bằng cách thay đổi/tối ưu trực tiếp từ chiến lược gốc (Parent Strategy: {parent_strategy.id[:8] if parent_strategy else 'None'}). "
        f"Nếu chiến lược gốc đang cho kết quả tốt hơn chiến lược gần nhất, hãy giữ nguyên phần tốt và chỉ thay đổi một hoặc hai hướng dẫn nhỏ. "
        f"Giữ trọng tâm vào việc trích xuất số chính xác, chọn phép toán đúng, và trả về DUY NHẤT một PROGRAM DSL hợp lệ. "
        f"Trong giả thuyết mới, hãy đặc biệt xem xét cách làm cho khối `<think>` trở nên tập trung và hiệu quả hơn, cải thiện luồng logic của các bước suy luận. "
        f"Đề xuất cho iteration {next_iter}."
    )
    return "\n".join(lines)


def _normalize_program_instruction(instruction: str, cot_format: CoTFormat) -> str:
    instruction = instruction.strip()
    if cot_format == CoTFormat.NONE:
        anchor = (
            "Bạn là trợ lý AI chuyên giải toán tài chính tiếng Việt. "
            "Khi trả lời, chỉ trả về một dòng duy nhất bắt đầu bằng PROGRAM: theo đúng cú pháp DSL. "
            "KHÔNG thêm giải thích, bình luận, hay văn bản nào khác. "
            "Nếu bạn không thể tạo ra chương trình DSL hợp lệ, hãy trả về EXACTLY: PROGRAM: invalid."
        )
    else:
        anchor = (
            "Bạn là trợ lý AI chuyên giải toán tài chính tiếng Việt. "
            "Hãy suy nghĩ ngắn gọn bên trong thẻ <think>...</think>, rồi ngay sau đó trả về một khối JSON duy nhất với trường \"Program syntax\" chứa chương trình DSL. "
            "KHÔNG thêm văn bản nào khác ngoài khối JSON này."
        )
    if not instruction:
        return anchor
    if anchor not in instruction:
        return f"{anchor}\n\n{instruction}"
    return instruction


def generate_few_shot_reasoning(
    passage: str,
    question: str,
    program: str,
    category: str,
    model,  # QwenInference
    max_attempts: int = 3,
) -> str:
    """
    Generate a full CoT-style response for a programmatic few-shot example.
    """
    from src.executor.helpers import normalize_program as _norm

    gold_norm = _norm(program)

    system_message = (
        "Bạn là trợ lý AI chuyên phân tích tài chính tiếng Việt. "
        "Nhiệm vụ của bạn là tạo ra một câu trả lời mẫu (few-shot demonstration) "
        "cho bài toán tài chính, theo đúng định dạng đầu ra mà mô hình phải tạo ra.\n\n"
        "Định dạng bắt buộc:\n"
        "1. Một khối <think>...</think> ngắn gọn (tối đa 100 từ), tập trung vào "
        "công thức toán học và các giá trị cần trích xuất. KHÔNG viết dài dòng.\n"
        "2. Ngay sau </think>, một khối JSON với đúng 3 khóa:\n"
        "{\n"
        "  \"Reasoning\": \"Giải thích 2 câu tiếng Việt: câu 1 nêu giá trị trích xuất, câu 2 giải thích phép tính\",\n"
        "  \"Program syntax\": \"<phải khớp CHÍNH XÁC với chương trình đã cho>\",\n"
        "  \"Numerical result\": <kết quả số cuối cùng>\n"
        "}\n\n"
        "QUAN TRỌNG: Trường 'Program syntax' phải chứa ĐÚNG chương trình đã được cung cấp, không thay đổi."
    )

    for attempt in range(max_attempts):
        user_message = (
            f"Ngữ cảnh:\n{passage}\n\n"
            f"Câu hỏi: {question}\n\n"
            f"Chương trình đúng: {program}\n\n"
            f"Hãy tạo câu trả lời mẫu hoàn chỉnh theo định dạng <think>...</think>{{JSON}} "
            f"với 'Program syntax' phải là CHÍNH XÁC: {program}"
        )
        prompt = model.format_prompt(
            system_message=system_message,
            user_message=user_message,
            enable_thinking=True,
        )
        try:
            raw_output = model.generate_text(prompt, max_new_tokens=512, temperature=0.0)
            extracted = extract_answer(raw_output)
            if extracted and _norm(extracted) == gold_norm:
                logger.debug(
                    "Few-shot CoT verified on attempt %d (gold=%s extracted=%s)",
                    attempt + 1, program, extracted,
                )
                return raw_output.strip()
            else:
                logger.warning(
                    "Few-shot CoT attempt %d/%d: program mismatch "
                    "(gold_norm=%r, extracted_norm=%r) — retrying",
                    attempt + 1, max_attempts,
                    gold_norm, _norm(extracted) if extracted else None,
                )
        except Exception as e:
            logger.warning("Few-shot CoT generation attempt %d failed: %s", attempt + 1, e)

    logger.warning(
        "All %d attempts failed for program %r — using static fallback reasoning",
        max_attempts, program,
    )
    return f"Bài toán thuộc nhóm {category}. Thực hiện phép tính theo chương trình DSL."
