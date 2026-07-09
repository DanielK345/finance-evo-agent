"""
harness.py — Full EvoAgent training loop.

Orchestrates T iterations of:
  1. Propose a new strategy (or use the seed for iteration 0).
  2. Evaluate on the train subset.
  3. Evaluate on the dev split.
  4. Reflect on the results.
  5. Save state to disk.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from datasets import Dataset
from tqdm import tqdm

from src.executor import EvalResult, evaluate, classify_question_type, TokenBudget
from src.model import QwenInference
from src.self_proposer import propose_self
from src.self_reflector import reflect_self
from src.strategy import Strategy, StrategyHistory, StrategyMetadata, make_seed_strategy

logger = logging.getLogger(__name__)


def select_parent_strategy(
    history: StrategyHistory,
    afo_mode: str,
    afo_prob_best: float = 0.4,
    afo_prob_original: float = 0.3,
    afo_prob_latest: float = 0.3,
) -> Optional[Strategy]:
    """
    Select the parent strategy to mutate based on the Always-From-Original (AFO) mode.

    TODO: Implement the Always-From-Original (AFO) parent selection policy.
    Modes:
    - 'none': Always mutate from the latest strategy in history.
    - 'best': Always mutate from the best strategy (highest dev accuracy) found so far.
    - 'original': Always mutate from the original seed strategy (iteration 0).
    - 'probabilistic': Select from Best, Original, and Latest based on the provided probabilities.
    """
    if not history.strategies:
        return None
    
    if afo_mode == "none":
        return history.strategies[-1]
    
    elif afo_mode == "best":
        best_strategy = history.strategies[0]
        best_dev_acc = -1.0
        for s in history.strategies:
            if s.metadata and s.metadata.dev_accuracy is not None:
                if s.metadata.dev_accuracy > best_dev_acc:
                    best_dev_acc = s.metadata.dev_accuracy
                    best_strategy = s
        return best_strategy
    
    elif afo_mode == "original":
        return history.strategies[0]
    
    elif afo_mode == "probabilistic":
        import numpy as np
        
        # Find best strategy
        best_strategy = history.strategies[0]
        best_dev_acc = -1.0
        for s in history.strategies:
            if s.metadata and s.metadata.dev_accuracy is not None:
                if s.metadata.dev_accuracy > best_dev_acc:
                    best_dev_acc = s.metadata.dev_accuracy
                    best_strategy = s
        
        original_strategy = history.strategies[0]
        latest_strategy = history.strategies[-1]
        
        candidates = [best_strategy, original_strategy, latest_strategy]
        probabilities = [afo_prob_best, afo_prob_original, afo_prob_latest]
        
        # Normalize probabilities
        total = sum(probabilities)
        probabilities = [p / total for p in probabilities]
        
        selected = np.random.choice(candidates, p=probabilities)
        return selected
    
    else:
        # Default to latest
        return history.strategies[-1]


def select_curriculum_dataset(train_dataset: Dataset, iteration: int, train_size: int) -> Dataset:
    """
    Selects the train_subset dynamically based on a progressive curriculum.
    - Iterations 0-1: Easiest questions (1-step programs, excluding table/division).
    - Iterations 2-3: Medium questions (multi-step or division/table_op).
    - Iterations 4+: Full random mix from the training set.
    """
    if iteration >= 4:
        # After warm-up, use the standard random subset, but shuffled for variety.
        logger.info(f"Curriculum iter {iteration}: Using standard random {train_size} questions.")
        return train_dataset.shuffle(seed=iteration).select(range(min(train_size, len(train_dataset))))

    rows = list(train_dataset)
    easy_questions = []
    hard_questions = []

    for r in rows:
        gold_program = r.get("answer") or ""
        q_type = classify_question_type(gold_program)
        is_hard = q_type in ["table_op", "division"] or ("," in gold_program)
        
        if is_hard:
            hard_questions.append(r)
        else:
            easy_questions.append(r)
    
    # Sort each list by passage length for consistency and determinism
    easy_questions.sort(key=lambda r: len(r.get("context", "")))
    hard_questions.sort(key=lambda r: len(r.get("context", "")))

    if iteration <= 1:
        # Stage 1: Easiest questions only
        logger.info(f"Curriculum iter {iteration}: Using Easiest {train_size} questions.")
        selected_rows = easy_questions[:train_size]
    else:  # iteration 2-3
        # Stage 2: Mix of easy and hard, prioritizing hard
        logger.info(f"Curriculum iter {iteration}: Using Harder mix of {train_size} questions.")
        num_hard = int(train_size * 0.7)  # 70% hard
        num_easy = train_size - num_hard
        selected_rows = hard_questions[:num_hard] + easy_questions[:num_easy]
    
    if not selected_rows:
        logger.warning("Curriculum selection resulted in empty dataset; falling back to standard slice.")
        return train_dataset.select(range(min(train_size, len(train_dataset))))

    return Dataset.from_list(selected_rows)


def run_smoke_test(
    strategy: Strategy,
    train_dataset: Dataset,
    model: QwenInference,
) -> bool:
    """
    Run the strategy on up to 5 examples to verify structural validity.
    Returns True if it passes, False if it fails.

    TODO: Implement the pre-flight smoke test.
    Steps:
      1. Select up to 5 examples from train_dataset.
      2. Temporarily set model.max_new_tokens based on strategy.cot_format (4096 if CoT, 256 if direct).
      3. Evaluate the strategy on this subset using evaluate().
      4. Check that at least one predicted answer is not None (i.e. program extraction succeeded).
      5. Check that average output tokens generated per question does not exceed 90% of the token limit 
         (to prevent infinite looping/truncation).
      6. Return True if valid, False otherwise. Make sure to restore model.max_new_tokens at the end.
    """
    try:
        # 1. Select up to 5 examples
        smoke_dataset = Dataset.from_list(list(train_dataset)[:5])
        
        # 2. Set max_new_tokens based on CoT format
        original_max_tokens = model.max_new_tokens
        if strategy.cot_format.value == "cot":
            model.max_new_tokens = 4096
        else:
            model.max_new_tokens = 256
        
        try:
            # 3. Evaluate on smoke test subset
            eval_result = evaluate(strategy, "smoke", smoke_dataset, model)
            
            # 4. Check that at least one prediction succeeded
            has_predictions = any(r.predicted_answer is not None for r in eval_result.per_question)
            if not has_predictions:
                return False
            
            # 5. Check average output tokens doesn't exceed 90% of limit
            if eval_result.per_question:
                avg_output_tokens = eval_result.total_output_tokens / len(eval_result.per_question)
                token_limit_90pct = model.max_new_tokens * 0.9
                if avg_output_tokens > token_limit_90pct:
                    return False
            
            return True
        finally:
            # 6. Restore original max_new_tokens
            model.max_new_tokens = original_max_tokens
    except Exception as e:
        logger.warning("Smoke test failed with exception: %s", e)
        return False


def run_evoagent(
    T: int,
    train_dataset: Dataset,
    dev_dataset: Dataset,
    model: QwenInference,
    output_dir: Path,
    train_size: int = 100,
    resume_from: Optional[Path] = None,
    early_stop_accuracy: float = 1.0,
    afo_mode: str = "probabilistic",
    afo_prob_best: float = 0.4,
    afo_prob_original: float = 0.3,
    afo_prob_latest: float = 0.3,
    progressive_reflections: bool = True,
    use_curriculum: bool = True,
) -> StrategyHistory:
    """
    Run the EvoAgent loop for up to T iterations.

    TODO: Implement the EvoAgent optimization loop.
    For each iteration (from start_iteration up to T-1):
      1. Propose strategy:
         - Iteration 0: Use make_seed_strategy()
         - Iterations > 0: Mutate from a parent selected via select_parent_strategy().
           Try proposing up to 3 times, validating each using run_smoke_test().
      2. Set model.max_new_tokens dynamically (4096 if CoT, 256 if direct).
      3. Evaluate on train subset (curriculum or slice) and dev split.
      4. Accumulate token usage in TokenBudget.
      5. Reflect on errors (except on the last iteration T-1).
      6. Append/save strategies, evaluations, and reflections to the history file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "history.jsonl"
    history = StrategyHistory(history_path)

    if resume_from is not None:
        history.path = Path(resume_from)
        history.load()
        logger.info("Resumed from %s — %d strategies in history.", resume_from, len(history))
    elif history_path.exists():
        history.load()
        logger.info("Auto-resumed from %s — %d strategies in history.", history_path, len(history))

    budget = TokenBudget()
    start_iteration = len(history.strategies)

    if start_iteration >= T:
        logger.info("History already has %d strategies (T=%d). Nothing to do.", start_iteration, T)
        return history

    logger.info("Starting EvoAgent loop. Iterations %d–%d (T=%d).", start_iteration, T - 1, T)

    for iteration in range(start_iteration, T):
        logger.info("\n" + "=" * 70)
        logger.info("ITERATION %d / %d", iteration, T - 1)
        logger.info("=" * 70)
        
        # 1. Propose strategy
        if iteration == 0:
            strategy = make_seed_strategy()
            logger.info("Iteration 0: Using seed strategy.")
        else:
            parent = select_parent_strategy(
                history,
                afo_mode,
                afo_prob_best,
                afo_prob_original,
                afo_prob_latest,
            )
            strategy = None
            for attempt in range(3):
                proposed, _ = propose_self(
                    history,
                    model,
                    parent_strategy_id=parent.id,
                    train_dataset=train_dataset,
                )
                if run_smoke_test(proposed, train_dataset, model):
                    strategy = proposed
                    logger.info("Proposed strategy passed smoke test (attempt %d/3).", attempt + 1)
                    break
            
            if strategy is None:
                fallback_parent = history.best_strategy() or parent
                logger.warning(
                    "All 3 proposals failed smoke test. Falling back to best-known strategy %s.",
                    fallback_parent.id[:8],
                )
                strategy = fallback_parent
        
        # 2. Set model.max_new_tokens dynamically
        if strategy.cot_format.value == "cot":
            model.max_new_tokens = 4096
        else:
            model.max_new_tokens = 256
        
        # 3. Evaluate on train subset and dev split
        if use_curriculum:
            train_subset = select_curriculum_dataset(train_dataset, iteration, train_size)
        else:
            train_rows = list(train_dataset)[:train_size]
            train_subset = Dataset.from_list(train_rows)
        
        logger.info("Evaluating on %d train examples...", len(train_subset))
        train_result = evaluate(strategy, "train", train_subset, model)
        logger.info("Train accuracy: %.3f", train_result.accuracy)
        
        logger.info("Evaluating on %d dev examples...", len(dev_dataset))
        dev_result = evaluate(strategy, "dev", dev_dataset, model)
        logger.info("Dev accuracy: %.3f", dev_result.accuracy)
        
        # 4. Accumulate token usage
        budget.add_eval(train_result)
        budget.add_eval(dev_result)
        
        # Update strategy metadata
        strategy.metadata = StrategyMetadata(
            iteration=iteration,
            train_accuracy=train_result.accuracy,
            dev_accuracy=dev_result.accuracy,
            token_cost_claude=0,
            token_cost_qwen=train_result.total_input_tokens + train_result.total_output_tokens +
                           dev_result.total_input_tokens + dev_result.total_output_tokens,
        )
        
        history.strategies.append(strategy)
        history.reflections.append(None)  # Reserve slot for reflection
        
        # Write strategy record to history.jsonl
        record_data = {
            "record_type": "strategy",
            "data": strategy.to_dict()
        }
        history.path.parent.mkdir(parents=True, exist_ok=True)
        with history.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record_data, ensure_ascii=False) + "\n")
        
        _save_strategy_json(strategy, output_dir, iteration)
        _save_eval_result(train_result, output_dir, iteration, "train")
        _save_eval_result(dev_result, output_dir, iteration, "dev")
        
        # 5. Reflect on errors (except last iteration)
        if iteration < T - 1:
            logger.info("Reflecting on errors...")
            reflection, _ = reflect_self(strategy, dev_result, model, progressive_reflections)
            history.reflections[-1] = reflection  # Update the last slot
            
            # Write reflection record to history.jsonl
            record_data = {
                "record_type": "reflection",
                "data": reflection.to_dict()
            }
            with history.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record_data, ensure_ascii=False) + "\n")
            
            _save_reflection_json(reflection, output_dir, iteration)
        
        _print_leaderboard(history)
        
        # Early stopping
        if dev_result.accuracy >= early_stop_accuracy:
            logger.info("Reached early stopping accuracy (%.3f >= %.3f). Stopping.", 
                       dev_result.accuracy, early_stop_accuracy)
            break
    
    logger.info("\n" + "=" * 70)
    logger.info("EvoAgent loop completed.")
    logger.info("=" * 70)
    _print_leaderboard(history)
    
    return history


# ------------------------------------------------------------------
# Internal Helpers for saving results
# ------------------------------------------------------------------

def _save_strategy_json(strategy: Strategy, output_dir: Path, iteration: int) -> None:
    path = output_dir / f"iter_{iteration:03d}_strategy.json"
    path.write_text(strategy.to_json(), encoding="utf-8")


def _save_eval_result(
    result: EvalResult,
    output_dir: Path,
    iteration: int,
    tag: str,
) -> None:
    import json
    path = output_dir / f"iter_{iteration:03d}_eval_{tag}.json"
    data = result.to_dict()
    data["per_question"] = [
        {
            "question_id": r.question_id,
            "question": r.question,
            "gold_answer": r.gold_answer,
            "gold_val": r.gold_val,
            "predicted_answer": r.predicted_answer,
            "predicted_val": r.predicted_val,
            "is_correct": r.is_correct,
            "question_type": r.question_type,
            "raw_output": r.raw_output,
        }
        for r in result.per_question
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_reflection_json(reflection, output_dir: Path, iteration: int) -> None:
    import json
    path = output_dir / f"iter_{iteration:03d}_reflection.json"
    path.write_text(
        json.dumps(reflection.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _print_leaderboard(history: StrategyHistory) -> None:
    rows = history.summary_table()
    if not rows:
        return
    header = f"{'Iter':>4}  {'ID':>8}  {'CoT':>10}  {'Dev Acc':>8}  {'Train Acc':>9}  {'Meta tok':>10}  {'Qwen tok':>8}"
    logger.info("Leaderboard:\n%s", header)
    for r in rows:
        dev = f"{r['dev_accuracy']:.3f}" if r["dev_accuracy"] is not None else "  —  "
        train = f"{r['train_accuracy']:.3f}" if r["train_accuracy"] is not None else "  —  "
        logger.info(
            "  %4d  %8s  %10s  %8s  %9s  %10d  %8d",
            r["iteration"],
            r["id"],
            r["cot_format"],
            dev,
            train,
            r["meta_tokens"],
            r["qwen_tokens"],
        )
