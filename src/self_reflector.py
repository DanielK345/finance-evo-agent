"""
self_reflector.py — Self-optimization reflector: uses Qwen itself as the meta-agent.

Qwen analyses its own failure cases and generates a hypothesis for improvement.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from src.executor import EvalResult
from src.strategy import Reflection, Strategy, CoTFormat
from pydantic import BaseModel, Field

class ReflectionSchema(BaseModel):
    accuracy_by_type: dict[str, float] = Field(..., description="Mapping from question category to accuracy (0.0 to 1.0)")
    failure_patterns: list[str] = Field(..., description="List of observed error patterns")
    hypothesis: str = Field(..., description="A concrete, testable hypothesis for why the strategy failed")
    summary: str = Field(..., description="One-paragraph prose summary of the reflection")

logger = logging.getLogger(__name__)

_SYSTEM_REFLECT = """\
Bạn là trợ lý nghiên cứu NLP đang phân tích hiệu suất của một chiến lược prompting \
trên bài toán giải toán tài chính tiếng Việt bằng cách lập chương trình (hàm toán học).

Dựa trên kết quả đánh giá và các lỗi sai, hãy:
1. Nhóm các lỗi sai thành các mẫu lỗi (failure patterns) thay vì chỉ nhìn vào loại phép toán. Các mẫu phổ biến:
   - Lỗi đơn vị/tỷ lệ (vd: kết quả cần tỷ lệ nhưng lại nhân 100 thành phần trăm)
   - Sai logic công thức (vd: câu hỏi hỏi tỷ trọng nhưng dùng phép trừ rồi chia, hoặc ngược lại)
   - Vi phạm cú pháp lồng hàm (vd: divide(table_average(...), x))
   - Trích xuất sai số (vd: lấy số lớn nhất/nổi bật nhất thay vì số đúng ngữ cảnh)
2. Phân tích nguyên nhân sâu xa vì sao prompt hiện tại gây ra các lỗi trên.
3. Đề xuất giả thuyết cải thiện có thể kiểm chứng được cho template prompt.

YÊU CẦU ĐỘ DÀI VÀ CẤU TRÚC (BẮT BUỘC):
- Viết ngắn gọn và súc tích. Tổng độ dài toàn bộ bài phân tích/suy nghĩ KHÔNG ĐƯỢC vượt quá 500 từ.
- KHÔNG lặp từ, không viết dông dài, không tự tạo ra văn bản rác hoặc ký tự lặp vô nghĩa.
- Giả thuyết: tối đa 2 câu.
- Tóm tắt (summary): tối đa 1 đoạn văn ngắn (3-4 câu)."""


def _build_reflect_message(strategy: Strategy, eval_result: EvalResult, progressive: bool = True) -> str:
    lines = [
        f"=== Chiến lược ===",
        f"CoT: {strategy.cot_format.value}",
        f"Template: {strategy.prompt_template[:300]!r}",
        f"\n=== Kết quả đánh giá ===",
        f"Độ chính xác tổng: {eval_result.accuracy:.3f} ({eval_result.num_correct}/{eval_result.num_examples})",
        "\nĐộ chính xác theo loại câu hỏi:",
    ]
    for q_type, acc in sorted(eval_result.accuracy_by_type.items(), key=lambda x: x[1]):
        count = eval_result.count_by_type.get(q_type, 0)
        lines.append(f"  {q_type}: {acc:.3f} ({count} ví dụ)")

    # Check for token budget collapse/truncation
    avg_out_tokens = 0
    if eval_result.per_question:
        avg_out_tokens = sum(r.output_tokens for r in eval_result.per_question) / len(eval_result.per_question)
    
    limit = 1024 if strategy.cot_format != CoTFormat.NONE else 256
    if avg_out_tokens >= 0.9 * limit:
        lines.append(
            "\n[CẢNH BÁO CỰC KỲ QUAN TRỌNG: SỰ CỐ GIỚI HẠN TOKEN / LẶP VÔ HẠN]\n"
            f"Số lượng token đầu ra trung bình mỗi câu hỏi ({avg_out_tokens:.1f}) đã đạt sát giới hạn tối đa ({limit}).\n"
            "Mô hình đã viết quá nhiều giải thích/suy nghĩ dông dài hoặc bị lặp vô hạn và BỊ CẮT GIỮA CHỪNG trước khi kịp trả về chương trình!\n"
            "Để khắc phục, bạn PHẢI tắt Chain-of-Thought (chuyển cot_format thành 'none') HOẶC giới hạn nghiêm ngặt độ dài suy nghĩ (tối đa 2 câu) "
            "và yêu cầu trả về trực tiếp định dạng PROGRAM:.\n"
        )

    # ----------------------------------------------------------------
    # Progressive Context Management
    # ----------------------------------------------------------------
    # TODO: Implement progressive decay for top_k failures based on iteration.
    # - If progressive is True:
    #   - For iteration <= 1: select top_k = 5 failures
    #   - For iteration == 2: select top_k = 3 failures
    #   - For iteration >= 3: select top_k = 1 failure
    # - Else:
    #   - select top_k = 5 failures
    # ----------------------------------------------------------------
    iteration = strategy.metadata.iteration
    
    if progressive:
        if iteration <= 1:
            top_k = 5
        elif iteration == 2:
            top_k = 3
        else:  # iteration >= 3
            top_k = 1
    else:
        top_k = 5

    logger.info("Self-Reflector Progressive Context: iteration=%d, selected top_k=%d failures.", iteration, top_k)
    failures = eval_result.failures(top_k=top_k)
    lines.append("\n=== Các lỗi sai tiêu biểu ===")
    for i, f in enumerate(failures, 1):
        if progressive and iteration >= 3:
            passage_text = f.passage[:200] + "..." if len(f.passage) > 200 else f.passage
            output_text = f.raw_output[:100] + "..." if len(f.raw_output) > 100 else f.raw_output
            lines.append(
                f"\nLỗi {i}:\n"
                f"  Ngữ cảnh (Đoạn văn rút gọn): {passage_text}\n"
                f"  Câu hỏi: {f.question}\n"
                f"  Đúng: {f.gold_answer} (Giá trị: {f.gold_val}) | Dự đoán: {f.predicted_answer} (Giá trị: {f.predicted_val})\n"
                f"  Output: {output_text}"
            )
        else:
            lines.append(
                f"\nLỗi {i}:\n"
                f"  Ngữ cảnh (Đoạn văn/Bảng): {f.passage[:1000]}...\n"
                f"  Câu hỏi: {f.question}\n"
                f"  Đúng: {f.gold_answer} (Giá trị: {f.gold_val}) | Dự đoán: {f.predicted_answer} (Giá trị: {f.predicted_val})\n"
                f"  Output: {f.raw_output[:150]}"
            )

    return "\n".join(lines)


def reflect_self(
    strategy: Strategy,
    eval_result: EvalResult,
    model,  # QwenInference
    max_retries: int = 5,
    progressive: bool = True,
) -> tuple[Reflection, int]:
    """
    Use the Qwen inference model itself to reflect on evaluation results.

    Implement the reflection loop with Pydantic schema validation.
    Steps:
      1. Build reflect message.
      2. Call model.generate_text to perform a first-pass free-form analysis.
      3. Clean thinking tags from the output.
      4. Perform a second-pass coercion request using model.generate_text(..., guided_json=ReflectionSchema.model_json_schema()).
      5. Validate and parse the returned JSON into the Reflection class.
      6. Return Reflection object and estimated token usage.
    """
    
    # Step 1: Build the reflection message
    reflect_message = _build_reflect_message(strategy, eval_result, progressive=progressive)
    
    total_meta_tokens = 0
    
    # Step 2: First-pass free-form analysis with thinking enabled
    logger.debug("Calling reflect first-pass analysis...")
    first_pass_prompt = model.format_prompt(
        system_message=_SYSTEM_REFLECT,
        user_message=reflect_message,
        enable_thinking=True,
    )
    first_pass_response = model.generate_text(first_pass_prompt, max_new_tokens=512, temperature=0.0)
    
    # Estimate token usage for first pass
    total_meta_tokens += model.count_tokens(_SYSTEM_REFLECT)
    total_meta_tokens += model.count_tokens(reflect_message)
    total_meta_tokens += model.count_tokens(first_pass_response)
    
    # Step 3: Clean thinking tags from the output
    cleaned_response = re.sub(r'<think>.*?</think>', '', first_pass_response, flags=re.DOTALL).strip()
    
    # Step 4-5: Second-pass coercion with guided JSON (with retries)
    json_coercion_prompt = (
        f"Dựa trên phân tích trên, hãy cấu trúc lại kết luận thành định dạng JSON có cấu trúc. "
        f"Phải có đầy đủ các trường: accuracy_by_type, failure_patterns, hypothesis, summary.\n\n"
        f"Phân tích trước: {cleaned_response}"
    )
    
    parsed_reflection = None
    
    for attempt in range(max_retries):
        try:
            logger.debug(f"Coercion attempt {attempt + 1}/{max_retries}...")
            coercion_prompt = model.format_prompt(
                system_message=_SYSTEM_REFLECT,
                user_message=json_coercion_prompt,
                enable_thinking=False,
            )
            json_response = model.generate_text(
                coercion_prompt,
                max_new_tokens=512,
                temperature=0.0,
                guided_json=ReflectionSchema.model_json_schema(),
            )
            
            # Estimate token usage for coercion pass
            total_meta_tokens += model.count_tokens(json_coercion_prompt)
            total_meta_tokens += model.count_tokens(json_response)
            
            # Parse JSON
            schema_dict = json.loads(json_response)
            schema = ReflectionSchema(**schema_dict)
            
            # Create Reflection object from schema
            parsed_reflection = Reflection(
                strategy_id=strategy.id,
                accuracy_by_type=schema.accuracy_by_type,
                top_failures=[],  # Not directly in schema, can be empty
                hypothesis=schema.hypothesis,
                summary=schema.summary,
                raw_response=first_pass_response
            )
            
            logger.debug(f"Successfully parsed reflection on attempt {attempt + 1}")
            break
            
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.debug(f"JSON parsing failed on attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                logger.warning(f"All {max_retries} coercion attempts failed. Falling back to default reflection.")
    
    # Fallback if all parsing attempts failed
    if parsed_reflection is None:
        logger.warning(f"Reflection parsing failed after {max_retries} retries. Using fallback.")
        parsed_reflection = Reflection(
            strategy_id=strategy.id,
            accuracy_by_type=eval_result.accuracy_by_type,
            top_failures=[],
            hypothesis="Chiến lược hiện tại yếu nhất ở các loại câu hỏi có độ chính xác thấp nhất. Cần cải thiện định dạng output hoặc hướng dẫn.",
            summary="Fallback reflection: Không thể phân tích chi tiết. Hãy xem xét thay đổi hướng dẫn prompt hoặc định dạng output.",
            raw_response=first_pass_response
        )
        # Don't count tokens for fallback path
        return parsed_reflection, 0
    
    return parsed_reflection, total_meta_tokens
