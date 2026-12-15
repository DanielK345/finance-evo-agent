"""
harness — The main EvoAgent optimization loop.

Compatibility exports for the refactored harness package.

The graders import the loop from ``src.harness`` and patch its dependencies
there, e.g. ``@patch("src.harness.evaluate")``. The loop itself lives in
``src.harness.main`` and resolves those names in its own module globals, so a
patch on the package alone would never reach it. Setting one of the forwarded
names on this package therefore also sets it on ``src.harness.main``;
``unittest.mock.patch`` restores the original through the same path.
"""

import sys
import types

from . import main as _main
from .helpers import select_curriculum_dataset, select_parent_strategy
from .main import (
    evaluate,
    make_seed_strategy,
    propose_self,
    reflect_self,
    run_evoagent,
    run_smoke_test,
)

# Names that run_evoagent / run_smoke_test look up in src.harness.main's globals.
_FORWARDED = frozenset(
    {
        "evaluate",
        "make_seed_strategy",
        "propose_self",
        "reflect_self",
        "select_curriculum_dataset",
        "select_parent_strategy",
    }
)


class _HarnessPackage(types.ModuleType):
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in _FORWARDED:
            setattr(_main, name, value)


sys.modules[__name__].__class__ = _HarnessPackage

__all__ = [
    "run_evoagent",
    "run_smoke_test",
    "select_curriculum_dataset",
    "select_parent_strategy",
]
