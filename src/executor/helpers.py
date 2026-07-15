import importlib


def classify_question_type(*args, **kwargs):
    return importlib.import_module("src.executor").classify_question_type(*args, **kwargs)

__all__ = ["classify_question_type"]
