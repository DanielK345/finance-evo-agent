"""
harness/main.py - Main EvoAgent optimization loop.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from datasets import Dataset

from src.executor.main import evaluate
from src.executor.models import TokenBudget
from src.model.main import QwenInference
from src.proposer.main import propose_self
from src.reflector.main import reflect_self
from src.strategy.helpers import make_seed_strategy
from src.strategy.main import StrategyHistory
from src.strategy.models import CoTFormat, Strategy

from .helpers import (
    _print_leaderboard,
    _save_eval_result,
    _save_reflection_json,
    _save_strategy_json,
    select_curriculum_dataset,
    select_parent_strategy,
)

logger = logging.getLogger(__name__)


def run_smoke_test(
    strategy: Strategy,
    train_dataset: Dataset,
    model: QwenInference,
) -> bool:
    """
    Run the strategy on up to 5 examples to verify structural validity.
    Run the strategy on up to 5 examples to verify structural validity.
    Returns True if it passes, False if it fails.
    """
    original_max_tokens = model.max_new_tokens
    try:
        smoke_dataset = train_dataset.select(range(min(5, len(train_dataset))))

        if strategy.cot_format != CoTFormat.NONE:
            model.max_new_tokens = 4096
        else:
            model.max_new_tokens = 256
        # The most one question may spend: rsc writes an analysis and can draw several answers.
        limit = (strategy.solver.max_new_tokens * max(1, strategy.solver.samples)
                 if strategy.solver.kind == "rsc" else model.max_new_tokens)

        eval_result = evaluate(strategy, "smoke", smoke_dataset, model)

        # 4. Check that at least one predicted program was extracted.
        if not any(r.predicted_answer for r in eval_result.per_question):
            logger.warning("Smoke test failed: no programs extracted.")
            return False

        # 5. Check for token truncation.
        avg_output = eval_result.total_output_tokens / len(eval_result.per_question)
        if avg_output >= limit * 0.9:
            logger.warning(
                "Smoke test failed: average output tokens (%.1f) too close to limit (%d).",
                avg_output,
                limit,
            )
            return False

        logger.info("Smoke test passed.")
        return True

    except Exception as e:
        logger.warning("Smoke test failed with exception: %s", e)
        return False
    finally:
        model.max_new_tokens = original_max_tokens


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
    seed_strategy: Optional[Strategy] = None,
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
      5. Reflect on train-split errors (except on the last iteration T-1);
         dev is reserved for parent selection.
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
            strategy = seed_strategy or make_seed_strategy()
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
        if strategy.cot_format != CoTFormat.NONE:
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
        
        # Update strategy metadata and append to history
        strategy.metadata.iteration = iteration
        strategy.metadata.train_accuracy = train_result.accuracy
        strategy.metadata.dev_accuracy = dev_result.accuracy
        strategy.metadata.token_cost_qwen = (
            train_result.total_input_tokens + train_result.total_output_tokens +
            dev_result.total_input_tokens + dev_result.total_output_tokens
        )
        history.append_strategy(strategy)
        
        _save_strategy_json(strategy, output_dir, iteration)
        _save_eval_result(train_result, output_dir, iteration, "train")
        _save_eval_result(dev_result, output_dir, iteration, "dev")
        
        # 5. Reflect on errors (except last iteration).
        # Reflect on TRAIN failures only: dev is the selection set (best-parent / AFO),
        # so feeding dev failures into the proposer would bias dev accuracy upward.
        if iteration < T - 1:
            logger.info("Reflecting on train errors...")
            reflection, meta_tokens = reflect_self(
                strategy, train_result, model, progressive=progressive_reflections
            )
            budget.add_meta(meta_tokens)
            history.append_reflection(reflection)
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
