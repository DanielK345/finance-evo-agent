"""
executor/main.py - Evaluate strategies.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from datasets import Dataset
from tqdm import tqdm

from src.model.main import QwenInference
from src.evaluator.metrics import extract_program, outcome, pa_match, plan_family
from src.model.helpers import extract_answer
from src.proposer.helpers import is_valid_dsl_program
from src.strategy.models import CoTFormat, Strategy

from .models import EvalResult, QuestionResult
from .helpers import PredictionCache, _parse_row, normalize_program
from .prompts import _SYSTEM_MESSAGE, build_prompt

logger = logging.getLogger(__name__)


def evaluate(
    strategy: Strategy,
    split: str,
    dataset: Dataset,
    model: QwenInference,
    cache: PredictionCache | None = None,
) -> EvalResult:
    """
    Evaluate a strategy on a HuggingFace Dataset split.

    Steps:
      1. Parse each row in dataset (using _parse_row) to get context/questions.
      2. Call build_prompt() to build prompts, and format them using model.format_prompt().
      3. Run batched inference using model.generate_batch(prompts, cot_format=...).
      4. Compare each prediction to gold program:
         - Evaluate parsed program using evaluate_program(predicted_ans, table).
         - Floating-point accuracy: compare program execution values (abs diff <= 1e-4).
         - Fallback: check normalized exact program string matches.
      5. Aggregate counts: total_correct, total input/output tokens, accuracy, 
         accuracy by question type, count by type.
      6. Return EvalResult.
    """
    from src.evaluator.main import evaluate_program

    logger.info("Evaluating strategy %s on %s split.", strategy.id[:8], split)
    start_time = time.time()

    eval_items: list[tuple[str, str, str, str, str, list[list[str]], str]] = []
    prompts: list[str] = []
    enable_thinking = strategy.cot_format != CoTFormat.NONE

    # Parse rows and build prompts (we keep eval_items in order so results
    # can be rehydrated from cache in the original order).
    for idx, row in enumerate(tqdm(dataset, desc=f"Building {split} prompts")):
        question_id = str(row.get("id", idx))
        for passage, question, gold, q_type, table, exe_ans in _parse_row(row, idx):
            user_message = build_prompt(strategy, passage, question)
            prompt = model.format_prompt(
                system_message=_SYSTEM_MESSAGE,
                user_message=user_message,
                enable_thinking=enable_thinking,
            )
            prompts.append(prompt)
            eval_items.append((question_id, passage, question, gold, q_type, table, exe_ans))

    # Run batched inference for all prompts (we will merge with cache entries below).
    generations = model.generate_batch(prompts, cot_format=enable_thinking) if prompts else []

    per_question: list[QuestionResult] = []
    total_correct = 0
    total_input_tokens = 0
    total_output_tokens = 0
    correct_by_type: dict[str, int] = {}
    count_by_type: dict[str, int] = {}

    # Build cache lookup for this strategy
    cached_map: dict[str, dict] = {}
    if cache is not None:
        for item in eval_items:
            qid = item[0]
            cached = cache.get(strategy.id, qid)
            if cached is not None:
                cached_map[qid] = cached

    gen_iter = iter(generations)
    for i, item in enumerate(eval_items):
        question_id, passage, question, gold, q_type, table, exe_ans = item

        if question_id in cached_map:
            c = cached_map[question_id]
            total_input_tokens += c.get("input_tokens", 0)
            total_output_tokens += c.get("output_tokens", 0)
            count_by_type[q_type] = count_by_type.get(q_type, 0) + 1
            if c.get("is_correct"):
                total_correct += 1
                correct_by_type[q_type] = correct_by_type.get(q_type, 0) + 1

            per_question.append(
                QuestionResult(
                    question_id=c.get("question_id", question_id),
                    passage=c.get("passage", passage),
                    question=c.get("question", question),
                    gold_answer=c.get("gold_answer", gold),
                    predicted_answer=c.get("predicted_answer"),
                    is_correct=c.get("is_correct", False),
                    raw_output=c.get("raw_output", ""),
                    question_type=q_type,
                    input_tokens=c.get("input_tokens", 0),
                    output_tokens=c.get("output_tokens", 0),
                    gold_val=c.get("gold_val"),
                    predicted_val=c.get("predicted_val"),
                    ea=c.get("ea"),
                    pa=c.get("pa"),
                    outcome=c.get("outcome"),
                    plan_family=plan_family(gold),
                )
            )
            continue

        # Not cached: consume a generation and evaluate it
        generation = next(gen_iter)
        predicted = (
            generation.predicted_answer
            or extract_answer(generation.raw_output)
            or extract_program(generation.raw_output)
        )

        # Only invalid programs need the (LLM-backed) repair pass; valid ones
        # would be returned unchanged anyway.
        if predicted and not is_valid_dsl_program(predicted):
            predicted = model.repair_program(predicted)

        total_input_tokens += generation.input_tokens
        total_output_tokens += generation.output_tokens
        count_by_type[q_type] = count_by_type.get(q_type, 0) + 1

        gold_val: Optional[float] = None
        predicted_val: Optional[float] = None

        if exe_ans not in (None, ""):
            try:
                gold_val = float(str(exe_ans).replace(",", ""))
            except (TypeError, ValueError):
                gold_val = None

        if gold_val is None:
            try:
                gold_val = evaluate_program(gold, table)
            except Exception:
                gold_val = None

        if predicted:
            try:
                predicted_val = evaluate_program(predicted, table)
            except Exception:
                predicted_val = None

        is_correct = False
        if predicted_val is not None and gold_val is not None:
            is_correct = abs(predicted_val - gold_val) <= 1e-4

        ea = is_correct
        pa = bool(predicted) and pa_match(predicted, gold)
        if not is_correct and predicted:
            is_correct = normalize_program(predicted) == normalize_program(gold)

        if is_correct:
            total_correct += 1
            correct_by_type[q_type] = correct_by_type.get(q_type, 0) + 1

        qr = QuestionResult(
            question_id=question_id,
            passage=passage,
            question=question,
            gold_answer=gold,
            predicted_answer=predicted,
            is_correct=is_correct,
            raw_output=generation.raw_output,
            question_type=q_type,
            input_tokens=generation.input_tokens,
            output_tokens=generation.output_tokens,
            gold_val=gold_val,
            predicted_val=predicted_val,
            ea=ea,
            pa=pa,
            outcome=outcome(ea, pa),
            plan_family=plan_family(gold),
        )

        per_question.append(qr)

        if cache is not None:
            cache.set(strategy.id, question_id, {
                "question_id": qr.question_id,
                "passage": qr.passage,
                "question": qr.question,
                "gold_answer": qr.gold_answer,
                "predicted_answer": qr.predicted_answer,
                "is_correct": qr.is_correct,
                "raw_output": qr.raw_output,
                "input_tokens": qr.input_tokens,
                "output_tokens": qr.output_tokens,
                "gold_val": qr.gold_val,
                "predicted_val": qr.predicted_val,
                "ea": qr.ea,
                "pa": qr.pa,
                "outcome": qr.outcome,
            })

        if (i + 1) % 20 == 0 and (i + 1) < len(eval_items):
            running_accuracy = total_correct / (i + 1)
            logger.info(
                f"  ... interim accuracy on {split} after {i+1}/{len(eval_items)}: {running_accuracy:.3f}"
            )

    accuracy_by_type = {
        q_type: correct_by_type.get(q_type, 0) / count
        for q_type, count in count_by_type.items()
        if count
    }
    accuracy = total_correct / len(eval_items) if eval_items else 0.0

    return EvalResult(
        strategy_id=strategy.id,
        split=split,
        num_examples=len(eval_items),
        num_correct=total_correct,
        accuracy=accuracy,
        accuracy_by_type=accuracy_by_type,
        count_by_type=count_by_type,
        per_question=per_question,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        elapsed_seconds=time.time() - start_time,
    )
