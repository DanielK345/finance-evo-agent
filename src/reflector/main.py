"""
reflector/main.py - Reflect on evaluation results.
"""
from __future__ import annotations
import json
import logging
import re

from src.executor.models import EvalResult
from src.strategy.models import Reflection, Strategy

from .models import ReflectionSchema
from .prompts import SYSTEM_REFLECT
from .helpers import _build_reflect_message

logger = logging.getLogger(__name__)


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
        system_message=SYSTEM_REFLECT,
        user_message=reflect_message,
        enable_thinking=True,
    )
    first_pass_response = model.generate_text(first_pass_prompt, max_new_tokens=512, temperature=0.0)
    
    # Estimate token usage for first pass
    total_meta_tokens += model.count_tokens(SYSTEM_REFLECT)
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
                system_message=SYSTEM_REFLECT,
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
