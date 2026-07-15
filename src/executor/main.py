import importlib


def evaluate(*args, **kwargs):
    return importlib.import_module("src.executor").evaluate(*args, **kwargs)


__all__ = ["evaluate"]
