import importlib


def test_public_model_exports_are_available():
    import src
    import src.analysis.main
    import src.harness.main
    import src.model.main
    import src.proposer.main
    import src.reflector.main
    import src.strategy.main

    from src.model import QwenInference, extract_answer

    assert src is not None
    assert QwenInference is not None
    assert callable(extract_answer)
