"""
ace/config.py — Every EvoACE setting in one place, loaded from YAML.

Defaults follow ACE's configuration table, adapted to this repo (see
docs/innovations/EVOAGENT_ACE_COMBINED.md). Unknown keys raise, so a typo in
a config file fails loudly instead of silently using a default.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class RunCfg:
    variant: str = "B"            # A: full EvoACE | B: frozen scaffold + ACE | control: empty-playbook eval only
    seed: int = 42
    name: str = "evoace"


@dataclass
class ModelCfg:
    name: str = "QuantTrio/Qwen3.5-4B-AWQ"
    backend: str = "sglang"       # sglang | fake (offline tests only)
    gpu_memory_utilization: float = 0.7
    max_model_len: int = 16384
    max_new_tokens_cot: int = 4096


@dataclass
class GenerationCfg:
    # none: one PROGRAM: line | brief: thinking off, short analysis, then a ```plaintext program/answer
    # block | think: the model's thinking mode, then the same block (ViNumQA's setting).
    reasoning: str = "none"
    max_new_tokens: int = 256     # reasoning "none"; CoT scaffolds and "think" use model.max_new_tokens_cot
    max_new_tokens_brief: int = 1024
    # 0 = greedy. Qwen advises against greedy decoding in thinking mode (it can loop until the
    # token cap); ViNumQA used 0.1 there. Applies to every generator call of the run.
    temperature: float = 0.0
    repetition_penalty: float = 1.0
    # k nearest TRAIN questions (BM25, ace/examples.py) shown to the generator for EVERY question,
    # dev and test included (ViNumQA: +4.63 EA with 3). 0 = off. When on, it replaces train_fewshot.
    # Rewrite once every program the executor rejects, telling the model why (ace/repair.py).
    repair: bool = False
    examples: int = 0
    examples_filter_noisy: bool = True
    train_fewshot: bool = True    # training-only examples for multi-step questions
    train_fewshot_min_steps: int = 3


@dataclass
class ScaffoldCfg:
    source: str = "ace_vi"        # ace_vi | vinumqa_vi | seed | path:<strategy.json>
    cot_format: Optional[str] = None  # override the scaffold's cot_format (none | stepbystep | chain)


@dataclass
class DataCfg:
    train_slice: int = 600
    strata: dict = field(default_factory=lambda: {"1": 220, "2": 200, "3": 100, "4": 40, "5+": 40})
    dev_size: Optional[int] = None  # None = all 584
    holdout_size: int = 100       # train questions held out (never in the slice) for lift and A/B fallback
    skip_gold_mismatch: bool = True
    context_style: str = "plain"  # plain (repo format) | vinumqa (Pre-text/Post-text/Bảng, clean table; src/data.py)


@dataclass
class RetrievalCfg:
    max_bullets: int = 7
    tier1_max: int = 5
    tier1_included: int = 4
    tier2_included: int = 3
    tier2_per_section: int = 2
    w_semantic: float = 0.35
    w_bm25: float = 0.25
    w_value: float = 0.20
    w_fresh: float = 0.20
    embedder: str = "sentence-transformers:paraphrase-multilingual-MiniLM-L12-v2"
    embedder_device: str = "cpu"


@dataclass
class ReflectorCfg:
    # deepseek (DeepSeek API) | openai (any OpenAI-compatible API) | qwen (the generator's SGLang engine) | fake
    backend: str = "deepseek"
    # Empty = the provider's default (src/ace/reflector.py::API_PROVIDERS):
    # deepseek -> deepseek-flash at https://api.deepseek.com, key $DEEPSEEK_API_KEY.
    api_model: str = ""
    api_base: str = ""
    api_key_env: str = ""
    thinking: str = "disabled"    # deepseek only: disabled | enabled (enabled ignores temperature, costs more tokens)
    reasoning_effort: str = ""    # deepseek thinking mode: low | high | max ("" = API default)
    temperature: float = 0.0
    max_tokens: int = 600
    max_rule_chars: int = 180
    context_chars: int = 600
    workers: int = 8
    counterfactual_min_processed: int = 30
    max_counterfactuals: int = 3
    # Cost accounting of API backends, USD per 1M tokens. None = the provider's table for api_model.
    price_cache_hit_per_mtok: Optional[float] = None
    price_in_per_mtok: Optional[float] = None
    price_out_per_mtok: Optional[float] = None


@dataclass
class VerifyCfg:
    rounds: int = 3
    paraphrase_jaccard: float = 0.90
    require_pa: bool = True


@dataclass
class GateCfg:
    min_chars: int = 30
    max_chars: int = 220
    min_words: int = 5
    duplicate_overlap: float = 0.80
    synthetic_tolerance: float = 0.05


@dataclass
class ABCfg:
    enabled: bool = True
    questions: int = 40
    min_processed: int = 20
    min_candidates: int = 8
    pa_harm_tolerance: int = 3
    w_ea: float = 0.4
    w_pa: float = 0.6
    min_gain_common: float = 0.005
    min_gain_rare: float = 0.0
    rare_share: float = 0.05      # an error type below this share of failures is "rare"


@dataclass
class DedupCfg:
    trigger_overlap: float = 0.75
    trigger_jaccard: float = 0.55


@dataclass
class PlaybookCfg:
    max_bullets: int = 30
    per_cluster: int = 2
    per_cluster_fallback: int = 4
    quarantine_steps: int = 200


@dataclass
class ScheduleCfg:
    batch_size: int = 16          # B = 1 reproduces ACE's sequential semantics
    eval_every: int = 60          # maintenance cadence, in processed questions
    patience: int = 8             # maintenance rounds without improvement before early stop
    epochs: int = 1
    checkpoint_every_batches: int = 1
    commit_every_batches: int = 4  # Modal volume commits


@dataclass
class MaintenanceCfg:
    dev_eval: bool = True
    dev_size: Optional[int] = None    # None = full dev split
    lift_size: int = 100
    lift_split: str = "holdout"       # holdout (train questions outside the slice) | dev
    lift_ema_alpha: float = 0.4
    tier1_min_age: int = 200
    tier1_min_measurements: int = 2
    tier1_min_lift: float = 0.01
    tier1_relax_after: int = 350
    tier1_relax_below: int = 3
    ablate_min_uses: int = 10
    ablate_max_lift: float = -0.02
    ablate_min_playbook: int = 10
    evict_min_age: int = 80
    final_prune: bool = True
    final_prune_size: int = 200
    final_prune_lift: float = -0.01


@dataclass
class SelectionCfg:
    w_ea: float = 0.6
    w_pa: float = 0.4
    pa_guard: float = 0.02
    # composite | ea | pa | last: the playbook an inner pass hands back. Every checkpoint starts
    # as the EMPTY playbook with the control's dev score, so a playbook is only handed back if it
    # beats the control. "ea" = best EA with PA >= control PA - pa_guard (Kaggle scores values).
    final_checkpoint: str = "ea"


@dataclass
class OuterCfg:
    T: int = 3
    afo_mode: str = "best"
    propose_attempts: int = 3
    promote_min_iters: int = 2
    promote_min_retrieval_share: float = 0.3
    demotion: bool = True
    demotion_min_delta: float = 0.05
    reflect_with_model: bool = True


@dataclass
class CacheCfg:
    enabled: bool = True


@dataclass
class EvoACEConfig:
    run: RunCfg = field(default_factory=RunCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    generation: GenerationCfg = field(default_factory=GenerationCfg)
    scaffold: ScaffoldCfg = field(default_factory=ScaffoldCfg)
    data: DataCfg = field(default_factory=DataCfg)
    retrieval: RetrievalCfg = field(default_factory=RetrievalCfg)
    reflector: ReflectorCfg = field(default_factory=ReflectorCfg)
    verify: VerifyCfg = field(default_factory=VerifyCfg)
    gate: GateCfg = field(default_factory=GateCfg)
    ab: ABCfg = field(default_factory=ABCfg)
    dedup: DedupCfg = field(default_factory=DedupCfg)
    playbook: PlaybookCfg = field(default_factory=PlaybookCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    maintenance: MaintenanceCfg = field(default_factory=MaintenanceCfg)
    selection: SelectionCfg = field(default_factory=SelectionCfg)
    outer: OuterCfg = field(default_factory=OuterCfg)
    cache: CacheCfg = field(default_factory=CacheCfg)

    def to_dict(self) -> dict:
        return asdict(self)


def _merge(obj: Any, data: dict, path: str = "") -> None:
    names = {f.name: f for f in fields(obj)}
    for key, value in (data or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key: {path}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"Config section {path}{key} must be a mapping.")
            _merge(current, value, f"{path}{key}.")
        else:
            setattr(obj, key, copy.deepcopy(value))


def set_dotted(data: dict, dotted: str, value: Any) -> None:
    """set_dotted(d, "schedule.batch_size", 8) -> d["schedule"]["batch_size"] = 8."""
    parts = dotted.split(".")
    cur = data
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def load_config(path: Optional[str | Path] = None, overrides: Optional[dict] = None) -> EvoACEConfig:
    cfg = EvoACEConfig()
    if path:
        import yaml

        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        _merge(cfg, data)
    if overrides:
        _merge(cfg, overrides)
    if cfg.run.variant not in ("A", "B", "control"):
        raise ValueError(f"run.variant must be A, B or control, not {cfg.run.variant!r}")
    if cfg.generation.reasoning not in ("none", "brief", "think"):
        raise ValueError(f"generation.reasoning must be none, brief or think, not {cfg.generation.reasoning!r}")
    return cfg


def parse_override(text: str) -> tuple[str, Any]:
    """'schedule.batch_size=8' -> ('schedule.batch_size', 8). Values are parsed as YAML."""
    import yaml

    if "=" not in text:
        raise ValueError(f"Override must look like key.path=value, got {text!r}")
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)
