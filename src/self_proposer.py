"""
self_proposer.py — Self-optimization proposer: uses Qwen itself as the meta-agent.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Optional, List
from pydantic import BaseModel, Field
from datasets import Dataset

from src.model import extract_answer
from src.executor import normalize_program, classify_question_type
from src.strategy import (
    CoTFormat,
    FewShotExample,
    RetrievalConfig,
    Strategy,
    StrategyHistory,
    StrategyMetadata,
)

class FewShotExampleSchema(BaseModel):
    passage: str
    question: str
    answer: str
    reasoning: Optional[str] = None

class ProposerSchema(BaseModel):
    hypothesis: str = Field(..., description="A short one-sentence hypothesis")
    instruction_phrasing: str = Field(..., description="General instructions / role / phrasing prefix for the model, without any placeholders")
    cot_format: str = Field(..., description="Must be 'none', 'stepbystep', or 'chain'")
    few_shot_examples: List[FewShotExampleSchema]
    reasoning: str = Field(..., description="A short one-sentence reasoning")

logger = logging.getLogger(__name__)

_VALID_COT = {f.value for f in CoTFormat}

_SYSTEM_PROPOSE = """\
Bạn là trợ lý nghiên cứu NLP đang thiết kế một chiến lược prompting \
để giúp một mô hình ngôn ngữ giải bài tập toán tài chính tiếng Việt (cộng, trừ, nhân, chia, đọc bảng).

Nhiệm vụ của bạn là đưa ra một chiến lược prompting mới dựa trên lịch sử các chiến lược đã thử và kết quả phản ánh gần nhất.

LƯU Ý QUAN TRỌNG VỀ CÚ PHÁP CHƯƠNG TRÌNH (BẮT BUỘC TUÂN THỦ TRONG FEW-SHOT EXAMPLES):
1. Mỗi bước là một hàm riêng biệt, phân cách bằng dấu phẩy
2. KHÔNG lồng hàm vào nhau (không dùng divide(table_average(...), ...))
3. Dùng #0, #1, #2... để tham chiếu kết quả của bước trước (bắt đầu từ #0)
4. Tên cột/hàng trong table_xxx KHÔNG dùng dấu ngoặc kép
5. table_xxx chỉ nhận đúng 2 tham số: (tên_hàng, none)
6. Số âm viết trực tiếp: add(-167.4, -53.3) — không dùng ngoặc thêm
7. CỰC KỲ QUAN TRỌNG VỀ TỶ LỆ PHẦN TRĂM: Kết quả đầu ra của chương trình PHẢI luôn ở dạng tỷ lệ thập phân (ví dụ: 0.05 thay vì 5%, hay 0.03124 thay vì 3.124%). Tuyệt đối KHÔNG nhân thêm 100 ở bước cuối cùng của chương trình (KHÔNG dùng multiply(#X, 100) cho các câu hỏi tính phần trăm).
8. CỰC KỲ QUAN TRỌNG: Nếu cần một giá trị cụ thể từ bảng (ví dụ: doanh thu năm 2022), KHÔNG dùng hàm table_xxx. Hãy tự đọc bảng và viết TRỰC TIẾP con số đó vào hàm toán học.
9. CỰC KỲ QUAN TRỌNG: Nếu câu hỏi yêu cầu tính chênh lệch hoặc so sánh đơn thuần mà không có từ 'phần trăm' hoặc '%', chỉ sử dụng duy nhất phép trừ (subtract) — KHÔNG tự động thêm bước chia (divide) để tính tỷ lệ.

Ví dụ đúng:
  subtract(7.758, 7.523), divide(#0, 7.523) (Tính tỷ lệ tăng trưởng phần trăm dưới dạng tỷ lệ thập phân, không nhân 100)
  divide(99782, 2626154) (Tính phần trăm dưới dạng thập phân, không nhân 100)
  multiply(11228, 1.03) (Nhân trực tiếp giá trị tăng trưởng 3% dự phóng)
  table_max(Lãi ròng, none), table_min(Lãi ròng, none), subtract(#0, #1) (Tính max/min trên toàn bộ hàng)

LƯU Ý QUAN TRỌNG VỀ ĐỊNH DẠNG CHIẾN LƯỢC:
- Định dạng suy luận (cot_format) có thể chọn từ: "none" (không suy nghĩ trước khi trả lời, direct program), "stepbystep" (suy nghĩ từng bước ngắn gọn), hoặc "chain" (lập luận đầy đủ).
- Trích xuất 1-2 ví dụ few-shot từ Failure Logs (giữ ngắn gọn). Các ví dụ few-shot phải viết theo đúng Cú Pháp Chương Trình ở trên.
- instruction_phrasing là phần hướng dẫn/phong cách/vai trò chung viết bằng tiếng Việt. KHÔNG chứa các chuỗi giữ chỗ như {passage}, {question}, {few_shot_block} vì hệ thống tự động chèn.

YÊU CẦU ĐỘ DÀI VÀ CẤU TRÚC (BẮT BUỘC):
- Viết ngắn gọn và súc tích. Tổng độ dài toàn bộ câu trả lời KHÔNG ĐƯỢC vượt quá 500 từ.
- KHÔNG lặp từ, không giải thích dông dài, không tự tạo ra văn bản rác hoặc ký tự lặp vô nghĩa.
"""


def _is_valid_dsl_program(program: str) -> bool:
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
    from src.executor import normalize_program as _norm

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


def propose_self(
    history: StrategyHistory,
    model,  # QwenInference
    max_retries: int = 5,
    parent_strategy_id: Optional[str] = None,
    train_dataset: Optional[Dataset] = None,
) -> tuple[Strategy, int]:
    """
    Use the Qwen inference model itself to propose a new strategy.

    TODO: Implement strategy proposal and dynamic few-shot selection.
    Steps:
      1. Build propose message.
      2. Call model to generate a free-form proposal.
      3. Clean thinking tags.
      4. Coerce into a JSON ProposerSchema dictionary.
      5. Identify weakest category from reflection.
      6. Select up to 2 matching training examples and generate CoT reasoning for them.
      7. Validate generated/extracted few-shot programs using _is_valid_dsl_program().
      8. Return a new Strategy object and meta token usage.
    """
    
    # Step 1: Build propose message
    propose_message = _build_propose_message(history, parent_strategy_id=parent_strategy_id)
    
    # Get parent strategy and reflection for later use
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
    
    total_meta_tokens = 0
    
    # Step 2: Call model to generate a free-form proposal with thinking enabled
    logger.debug("Calling propose first-pass generation...")
    prompt = model.format_prompt(
        system_message=_SYSTEM_PROPOSE,
        user_message=propose_message,
        enable_thinking=True
    )
    first_pass_response = model.generate_text(prompt, max_new_tokens=512, temperature=0.0)
    
    # Estimate token usage for first pass
    total_meta_tokens += model.count_tokens(_SYSTEM_PROPOSE)
    total_meta_tokens += model.count_tokens(propose_message)
    total_meta_tokens += model.count_tokens(first_pass_response)
    
    # Step 3: Clean thinking tags
    cleaned_response = re.sub(r'<think>.*?</think>', '', first_pass_response, flags=re.DOTALL).strip()
    
    # Step 4: Coerce into JSON ProposerSchema (with retries)
    json_coercion_prompt_content = (
        f"Dựa trên phân tích trên, hãy cấu trúc lại đề xuất thành định dạng JSON có cấu trúc. "
        f"Phải có đầy đủ các trường: hypothesis, instruction_phrasing, cot_format, few_shot_examples, reasoning.\n\n"
        f"Phân tích trước: {cleaned_response}"
    )
    
    parsed_schema = None
    
    for attempt in range(max_retries):
        try:
            logger.debug(f"Coercion attempt {attempt + 1}/{max_retries}...")
            json_prompt = model.format_prompt(
                system_message=_SYSTEM_PROPOSE,
                user_message=json_coercion_prompt_content,
                enable_thinking=False
            )
            json_response = model.generate_text(json_prompt, max_new_tokens=512, temperature=0.0, guided_json=ProposerSchema.model_json_schema())
            
            # Estimate token usage for coercion pass
            total_meta_tokens += model.count_tokens(json_coercion_prompt_content)
            total_meta_tokens += model.count_tokens(json_response)
            
            # Parse JSON
            schema_dict = json.loads(json_response)
            parsed_schema = ProposerSchema(**schema_dict)
            
            logger.debug(f"Successfully parsed proposal on attempt {attempt + 1}")
            break
            
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.debug(f"JSON parsing failed on attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                logger.warning(f"All {max_retries} coercion attempts failed. Using fallback.")
    
    # If coercion failed, use fallback
    if parsed_schema is None:
        logger.warning("Proposal parsing failed. Using conservative parent mutation.")
        new_strategy = Strategy(
            id=str(uuid.uuid4()),
            prompt_template=parent_strategy.prompt_template if parent_strategy else "Conservative fallback template",
            cot_format=parent_strategy.cot_format if parent_strategy else CoTFormat.NONE,
            few_shot_examples=parent_strategy.few_shot_examples if parent_strategy else [],
            retrieval_config=RetrievalConfig(enabled=False),
            metadata=StrategyMetadata(
                iteration=len(history.strategies),
                parent_id=parent_strategy.id if parent_strategy else None
            )
        )
        return new_strategy, 0
    
    # Step 5 & 6: Dynamically select and replace few-shot examples to avoid context bloat.
    # The goal is a small, targeted set of examples: one stable anchor for a known
    # weak point (addition) and one dynamic example for the current weakest category.

    # Inherit CoT format from parent to prevent unstable format switching.
    cot_format = parent_strategy.cot_format if parent_strategy else CoTFormat.NONE

    new_few_shot_examples = []
    weakest_category = None

    # Get seed examples for stability anchors.
    seed_strategy = history.strategies[0]
    add_example = next((ex for ex in seed_strategy.few_shot_examples if "add(" in ex.answer), None)
    table_op_example = next((ex for ex in seed_strategy.few_shot_examples if "table_" in ex.answer), None)

    # Always include 'addition' and 'table_op' examples as stable anchors.
    if add_example:
        new_few_shot_examples.append(add_example)
    if table_op_example:
        new_few_shot_examples.append(table_op_example)

    if parent_reflection and parent_reflection.accuracy_by_type:
        valid_types = {k: v for k, v in parent_reflection.accuracy_by_type.items() if k != "other"}
        if valid_types:
            weakest_category = min(valid_types, key=valid_types.get)
            logger.debug(f"Identified weakest category: {weakest_category}")

    # Select one new example from train_dataset matching weakest category, if not one of the anchors.
    new_example_added = False
    anchor_types = {"addition", "table_op"}
    if train_dataset and weakest_category and weakest_category not in anchor_types:
        candidates = [
            row for row in train_dataset
            if classify_question_type(row.get("answer", "")) == weakest_category
        ]
        
        if candidates:
            # Prefer shorter examples for conciseness.
            candidates.sort(key=lambda r: len(r.get("context", "") + r.get("question", "")))
            
            for example_row in candidates:
                program = example_row.get("answer", "")
                if not _is_valid_dsl_program(program):
                    continue
                
                passage = example_row.get("context", "")
                question = example_row.get("question", "")
                
                # Generate full CoT reasoning only if the proposed strategy uses it.
                reasoning = (
                    generate_few_shot_reasoning(
                        passage=passage, question=question, program=program,
                        category=weakest_category, model=model
                    )
                    if cot_format != CoTFormat.NONE
                    else f"PROGRAM: {program}"
                )
                
                few_shot_ex = FewShotExample(
                    passage=passage, question=question, answer=program, reasoning=reasoning
                )
                new_few_shot_examples.append(few_shot_ex)
                new_example_added = True
                logger.info("Dynamically added new few-shot example for category: %s", weakest_category)
                break  # Add only one new example.

    # If no dynamic example was added and we have space, add another anchor for stability.

    # Step 8: Build new Strategy from parsed schema
    prompt_template = _normalize_program_instruction(parsed_schema.instruction_phrasing, cot_format)
    new_strategy = Strategy(
        id=str(uuid.uuid4()),
        prompt_template=prompt_template,
        cot_format=cot_format,
        few_shot_examples=new_few_shot_examples,
        retrieval_config=RetrievalConfig(enabled=False),
        metadata=StrategyMetadata(
            iteration=len(history.strategies),
            parent_id=parent_strategy.id if parent_strategy else None
        )
    )
    
    return new_strategy, total_meta_tokens
