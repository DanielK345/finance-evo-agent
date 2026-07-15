import importlib.util
from pathlib import Path
import sys


def _load_executor_impl():
    module_name = "src._executor_impl"
    module_path = Path(__file__).resolve().parent.parent / "executor.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load executor implementation from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_mod = _load_executor_impl()

EvalResult = _mod.EvalResult
PredictionCache = _mod.PredictionCache
QuestionResult = _mod.QuestionResult
TokenBudget = _mod.TokenBudget
evaluate = _mod.evaluate

__all__ = [
    "EvalResult",
    "PredictionCache",
    "QuestionResult",
    "TokenBudget",
    "evaluate",
]
