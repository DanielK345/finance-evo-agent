"""
harness/helpers.py - Helper functions for the harness module.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from datasets import Dataset

from src.executor.helpers import classify_question_type
from src.executor.models import EvalResult
from src.strategy.main import StrategyHistory
from src.strategy.models import Reflection, Strategy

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

    Select the parent strategy to mutate based on the Always-From-Original (AFO) mode.
    """
    if not history.strategies:
        return None

    if afo_mode == "none":
        return history.latest_strategy()

    if afo_mode == "best":
        return history.best_strategy() or history.latest_strategy()

    if afo_mode == "original":
        return history.strategies[0]

    if afo_mode == "probabilistic":
        import numpy as np

        candidates = []
        probs = []
        
        best = history.best_strategy()
        if best:
            candidates.append(best)
            probs.append(afo_prob_best)

        original = history.strategies[0]
        candidates.append(original)
        probs.append(afo_prob_original)

        latest = history.latest_strategy()
        # Avoid duplicating if latest is also best or original
        if latest and latest not in candidates:
            candidates.append(latest)
            probs.append(afo_prob_latest)

        # Normalize probabilities
        total = sum(probs)
        norm_probs = [p / total for p in probs]
        
        return np.random.choice(candidates, p=norm_probs)

    # Default to latest if mode is unknown
    return history.latest_strategy()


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
        # Stage 1: Easiest questions only, balanced across types
        logger.info(f"Curriculum iter {iteration}: Using balanced Easiest {train_size} questions.")
        
        easy_by_type: dict[str, list] = {}
        for r in easy_questions:
            q_type = classify_question_type(r.get("answer", ""))
            if q_type not in easy_by_type:
                easy_by_type[q_type] = []
            easy_by_type[q_type].append(r)

        # Sort each category internally by length
        for q_type in easy_by_type:
            easy_by_type[q_type].sort(key=lambda r: len(r.get("context", "")))

        selected_rows = []
        indices = {q_type: 0 for q_type in easy_by_type}
        types_in_rotation = sorted(list(easy_by_type.keys()))  # Sort for determinism
        
        # Round-robin selection to ensure balance
        while len(selected_rows) < train_size and any(indices[t] < len(easy_by_type[t]) for t in types_in_rotation):
            for q_type in types_in_rotation:
                if indices[q_type] < len(easy_by_type[q_type]):
                    selected_rows.append(easy_by_type[q_type][indices[q_type]])
                    indices[q_type] += 1
                    if len(selected_rows) >= train_size:
                        break
            if len(selected_rows) >= train_size:
                break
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
            "ea": r.ea,
            "pa": r.pa,
            "outcome": r.outcome,
            "plan_family": r.plan_family,
            "question_type": r.question_type,
            "raw_output": r.raw_output,
        }
        for r in result.per_question
    ]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _save_reflection_json(reflection: Reflection, output_dir: Path, iteration: int) -> None:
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
