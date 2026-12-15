"""
proposer/main.py - Propose new strategies.
"""
from __future__ import annotations
import json
import logging
import re
import uuid
from typing import Optional
from datasets import Dataset

from src.executor.helpers import classify_question_type
from src.strategy.main import StrategyHistory
from src.strategy.models import (
    CoTFormat,
    FewShotExample,
    RetrievalConfig,
    SolverConfig,
    Strategy,
    StrategyMetadata,
)

from .models import ProposerSchema
from .prompts import SYSTEM_PROPOSE
from .helpers import (
    is_valid_dsl_program,
    _build_propose_message,
    _normalize_program_instruction,
    generate_few_shot_reasoning,
)

logger = logging.getLogger(__name__)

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
      7. Validate generated/extracted few-shot programs using is_valid_dsl_program().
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
        system_message=SYSTEM_PROPOSE,
        user_message=propose_message,
        enable_thinking=True
    )
    first_pass_response = model.generate_text(prompt, max_new_tokens=512, temperature=0.0)
    
    # Estimate token usage for first pass
    total_meta_tokens += model.count_tokens(SYSTEM_PROPOSE)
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
                system_message=SYSTEM_PROPOSE,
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
            retrieval_config=parent_strategy.retrieval_config if parent_strategy else RetrievalConfig(enabled=False),
            metadata=StrategyMetadata(
                iteration=len(history.strategies),
                parent_id=parent_strategy.id if parent_strategy else None
            ),
            solver=parent_strategy.solver if parent_strategy else SolverConfig(),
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
                if not is_valid_dsl_program(program):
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
    solver = parent_strategy.solver if parent_strategy else SolverConfig()
    if solver.kind == "rsc":
        # The solver owns the output format and the examples: only the instruction itself evolves.
        prompt_template = parsed_schema.instruction_phrasing.strip()
        new_few_shot_examples = []
    else:
        prompt_template = _normalize_program_instruction(parsed_schema.instruction_phrasing, cot_format)
    new_strategy = Strategy(
        id=str(uuid.uuid4()),
        prompt_template=prompt_template,
        cot_format=cot_format,
        few_shot_examples=new_few_shot_examples,
        retrieval_config=parent_strategy.retrieval_config if parent_strategy else RetrievalConfig(enabled=False),
        metadata=StrategyMetadata(
            iteration=len(history.strategies),
            parent_id=parent_strategy.id if parent_strategy else None
        ),
        solver=solver,
    )
    
    return new_strategy, total_meta_tokens
