"""
analysis/helpers.py - Helper functions for analysis.
"""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def _load_eval_accuracy_by_type(output_dir: Path, iteration: int, split: str) -> dict[str, float]:
    """Load per-type accuracy from iter_XXX_eval_train/dev.json when available."""
    path = output_dir / f"iter_{iteration:03d}_eval_{split}.json"
    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return {}

    accuracy_by_type = data.get("accuracy_by_type") or {}
    return {
        str(q_type): float(acc)
        for q_type, acc in accuracy_by_type.items()
        if acc is not None
    }
"""
analysis/helpers.py - Helper functions for analysis.
"""
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def _load_eval_accuracy_by_type(output_dir: Path, iteration: int, split: str) -> dict[str, float]:
    """Load per-type accuracy from iter_XXX_eval_train/dev.json when available."""
    path = output_dir / f"iter_{iteration:03d}_eval_{split}.json"
    if not path.exists():
        return {}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return {}

    accuracy_by_type = data.get("accuracy_by_type") or {}
    return {
        str(q_type): float(acc)
        for q_type, acc in accuracy_by_type.items()
        if acc is not None
    }
