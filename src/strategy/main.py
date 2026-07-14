"""
strategy/main.py - StrategyHistory for EvoAgent.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from .models import Reflection, Strategy

logger = logging.getLogger(__name__)


class StrategyHistory:
    """
    Ordered list of (Strategy, optional Reflection) pairs.

    Persists to a JSONL file so every iteration is appended atomically.
    This means an interrupted run can be resumed from the last complete
    iteration without re-running earlier strategies.

    File format: one JSON object per line, alternating strategy / reflection
    records tagged with a "record_type" field.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        # Parallel lists: strategies[i] and reflections[i] are matched.
        self.strategies: list[Strategy] = []
        self.reflections: list[Optional[Reflection]] = []

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load all records from disk. Safe to call on a new (empty) file."""
        if not self.path.exists():
            logger.info("No history file found at %s — starting fresh.", self.path)
            return

        logger.info("Loading strategy history from %s", self.path)
        pending_strategy: Optional[Strategy] = None

        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed line %d: %s", lineno, exc)
                    continue

                record_type = record.get("record_type")
                if record_type == "strategy":
                    # If there's a pending strategy without a reflection, flush it.
                    if pending_strategy is not None:
                        self.strategies.append(pending_strategy)
                        self.reflections.append(None)
                    pending_strategy = Strategy.from_dict(record["data"])

                elif record_type == "reflection":
                    if pending_strategy is None:
                        logger.warning("Reflection at line %d has no preceding strategy — skipping.", lineno)
                        continue
                    self.strategies.append(pending_strategy)
                    self.reflections.append(Reflection.from_dict(record["data"]))
                    pending_strategy = None

                else:
                    logger.warning("Unknown record_type '%s' at line %d — skipping.", record_type, lineno)

        # Flush any trailing strategy without a reflection (run was interrupted
        # before reflection completed).
        if pending_strategy is not None:
            self.strategies.append(pending_strategy)
            self.reflections.append(None)

        logger.info("Loaded %d strategies from history.", len(self.strategies))

    def append_strategy(self, strategy: Strategy) -> None:
        """Append a strategy record. Does not pair with a reflection yet."""
        self.strategies.append(strategy)
        self.reflections.append(None)
        self._write_record("strategy", strategy.to_dict())
        logger.debug("Appended strategy %s to history.", strategy.id)

    def append_reflection(self, reflection: Reflection) -> None:
        """
        Pair the most recently appended strategy with its reflection.
        Raises ValueError if the last strategy already has a reflection.
        """
        if not self.strategies:
            raise ValueError("No strategies in history to attach a reflection to.")
        last_idx = len(self.strategies) - 1
        if self.reflections[last_idx] is not None:
            raise ValueError(
                f"Strategy {self.strategies[last_idx].id} already has a reflection."
            )
        self.reflections[last_idx] = reflection
        self._write_record("reflection", reflection.to_dict())
        logger.debug("Appended reflection for strategy %s.", reflection.strategy_id)

    def update_strategy_metadata(self, strategy_id: str, metadata) -> None:
        """
        Update the metadata for a strategy already in memory.
        Rewrites the entire history file to persist the change.
        """
        for i, s in enumerate(self.strategies):
            if s.id == strategy_id:
                self.strategies[i].metadata = metadata
                break
        else:
            raise ValueError(f"Strategy {strategy_id} not found in history.")
        self._rewrite()

    def _write_record(self, record_type: str, data: dict) -> None:
        """Atomically append a single JSONL record to the history file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = json.dumps({"record_type": record_type, "data": data}, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(record + "\n")

    def _rewrite(self) -> None:
        """Rewrite the entire file from in-memory state (used after metadata updates)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as fh:
            for strategy, reflection in zip(self.strategies, self.reflections):
                record = json.dumps(
                    {"record_type": "strategy", "data": strategy.to_dict()},
                    ensure_ascii=False,
                )
                fh.write(record + "\n")
                if reflection is not None:
                    record = json.dumps(
                        {"record_type": "reflection", "data": reflection.to_dict()},
                        ensure_ascii=False,
                    )
                    fh.write(record + "\n")

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.strategies)

    def latest_strategy(self) -> Optional[Strategy]:
        """Return the most recently appended strategy, or None."""
        return self.strategies[-1] if self.strategies else None

    def latest_reflection(self) -> Optional[Reflection]:
        """Return the most recently stored reflection, or None."""
        for r in reversed(self.reflections):
            if r is not None:
                return r
        return None

    def best_strategy(self) -> Optional[Strategy]:
        """Return the strategy with the highest dev_accuracy, or None."""
        scored = [s for s in self.strategies if s.metadata.dev_accuracy is not None]
        if not scored:
            return None
        return max(scored, key=lambda s: s.metadata.dev_accuracy)

    def summary_table(self) -> list[dict]:
        """Return a list of dicts suitable for printing or logging."""
        rows = []
        for s, r in zip(self.strategies, self.reflections):
            rows.append(
                {
                    "id": s.id[:8],
                    "iteration": s.metadata.iteration,
                    "cot_format": s.cot_format.value,
                    "dev_accuracy": s.metadata.dev_accuracy,
                    "train_accuracy": s.metadata.train_accuracy,
                    "meta_tokens": s.metadata.token_cost_claude,
                    "qwen_tokens": s.metadata.token_cost_qwen,
                    "has_reflection": r is not None,
                }
            )
        return rows
