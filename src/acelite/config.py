"""All ACE-lite settings, from YAML. Unknown keys raise."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional

REASONING = ("none", "brief", "think")
PROMPTS = ("ace_vi", "ace_vi_short", "vinumqa")


@dataclass
class ModelCfg:
    name: str = "QuantTrio/Qwen3.5-4B-AWQ"
    backend: str = "sglang"            # sglang | fake (offline tests)
    gpu_memory_utilization: float = 0.7
    max_model_len: int = 16384


@dataclass
class GeneratorCfg:
    prompt: str = "ace_vi"             # ace_vi | ace_vi_short (compact system prompt) | vinumqa (its own layout)
    reasoning: str = "brief"           # none | brief (short analysis) | think (thinking mode)
    temperature: float = 0.0           # Qwen advises > 0 (ViNumQA: 0.1) in think mode
    max_tokens: int = 1024             # per answer; think mode uses max_tokens_think
    max_tokens_think: int = 4096
    examples: int = 3                  # k nearest TRAIN questions shown to every question (0 = off)
    repair: bool = True                # rewrite once every program the executor rejects
    samples: int = 1                   # self-consistency: greedy answer + (samples - 1) sampled ones, majority vote
    sample_temperature: float = 0.7
    early_stop: int = 0                # adaptive vote: stop once this many samples all equal greedy (0 = draw all)
    memory: str = ""                   # case memory JSON added to the kNN examples; relative = in the run folder


@dataclass
class ReflectorCfg:
    backend: str = "deepseek"          # deepseek | fake
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com"
    key_env: str = "DEEPSEEK_API_KEY"
    max_tokens: int = 400
    workers: int = 8
    # USD per 1M tokens (peak): cache hit, cache miss, output
    price_hit: float = 0.006
    price_in: float = 0.30
    price_out: float = 1.20


@dataclass
class TrainCfg:
    questions: int = 600               # train questions to learn from
    batch_size: int = 16
    rounds: int = 2                    # rule proposals per failure
    neighbours: int = 5                # nearest train questions a rule must not break
    max_bullets: int = 30
    bullets_per_question: int = 7
    duplicate_jaccard: float = 0.7
    gate_every: int = 100              # dev gate cadence (processed questions)
    gate_size: int = 200
    pa_guard: float = 0.005            # a playbook may lose at most this much PA against the empty one
    max_minutes: float = 180.0         # no new batch after this; the final evaluation still runs


@dataclass
class Config:
    seed: int = 42
    data_dir: str = ""                 # folder with train/dev/test.json; "" = data/ (ViNumQA). finqa = English FinQA
    model: ModelCfg = field(default_factory=ModelCfg)
    generator: GeneratorCfg = field(default_factory=GeneratorCfg)
    reflector: ReflectorCfg = field(default_factory=ReflectorCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(obj: Any, data: dict, path: str = "") -> None:
    names = {f.name for f in fields(obj)}
    for key, value in (data or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key: {path}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            _merge(current, value, f"{path}{key}.")
        else:
            setattr(obj, key, copy.deepcopy(value))


def parse_overrides(items: list[str]) -> dict:
    """['train.questions=32', 'generator.reasoning=think'] -> nested dict (values parsed as YAML)."""
    import yaml

    out: dict = {}
    for item in items:
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        cur = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(raw)
    return out


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> Config:
    import yaml

    cfg = Config()
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    if overrides:
        _merge(cfg, overrides)
    if cfg.generator.reasoning not in REASONING:
        raise ValueError(f"generator.reasoning must be one of {REASONING}, not {cfg.generator.reasoning!r}")
    if cfg.generator.prompt not in PROMPTS:
        raise ValueError(f"generator.prompt must be one of {PROMPTS}, not {cfg.generator.prompt!r}")
    return cfg
