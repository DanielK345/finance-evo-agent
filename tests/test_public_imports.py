import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_public_model_exports_are_available():
    import src
    import src.analysis.main
    import src.harness.main
    import src.model.main
    import src.proposer.main
    import src.reflector.main
    import src.strategy.main
    import src.evaluator.main

    from src.model import QwenInference, extract_answer

    assert src is not None
    assert QwenInference is not None
    assert callable(extract_answer)

if __name__ == "__main__":
    test_public_model_exports_are_available()
