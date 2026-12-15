"""
strategy/models.py — Dataclasses for EvoAgent strategies.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class CoTFormat(str, Enum):
    """How the model is instructed to reason before answering."""

    NONE = "none"
    STEPBYSTEP = "stepbystep"
    CHAIN = "chain"


@dataclass
class RetrievalConfig:
    """
    Configuration for optional retrieval-augmented prompting.

    enabled: whether to retrieve similar examples at inference time.
    top_k: number of retrieved examples to include.
    similarity_threshold: minimum cosine similarity to include an example.
    """

    enabled: bool = False
    top_k: int = 3
    similarity_threshold: float = 0.75

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RetrievalConfig":
        return cls(**d)


@dataclass
class SolverConfig:
    """
    How the executor answers one question.

    kind: "direct" is EvoAgent's original single generation from prompt_template;
        "rsc" is Retrieve-Solve-Check (src/executor/rsc.py): a fixed measured prompt,
        where prompt_template only adds an instruction to it.
    repair: rewrite once a program that does not run.
    samples: 1 = greedy only; n = greedy plus n-1 sampled answers, majority vote.
    early_stop: draw this many samples first and the rest only on disagreement (0 = all at once).
    """

    kind: str = "direct"
    repair: bool = True
    samples: int = 1
    early_stop: int = 1
    sample_temperature: float = 0.7
    max_new_tokens: int = 1024

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SolverConfig":
        return cls(**d)


@dataclass
class StrategyMetadata:
    """
    Runtime metadata for a strategy: performance scores, lineage, and cost.

    dev_accuracy: accuracy on the dev split after evaluation.
    train_accuracy: accuracy on the training subset used for evaluation.
    parent_id: id of the strategy this was proposed from (None for seed).
    iteration: which EvoAgent iteration produced this strategy.
    token_cost_claude: total meta-agent tokens consumed proposing + reflecting.
        Field name is kept for compatibility with existing histories.
    token_cost_qwen: total Qwen tokens consumed evaluating this strategy.
    extra: arbitrary key-value pairs for extensibility.
    """

    dev_accuracy: Optional[float] = None
    train_accuracy: Optional[float] = None
    parent_id: Optional[str] = None
    iteration: int = 0
    token_cost_claude: int = 0
    token_cost_qwen: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StrategyMetadata":
        return cls(**d)


@dataclass
class FewShotExample:
    """A single few-shot example packed into a strategy."""

    passage: str
    question: str
    answer: str              # "A", "B", "C", or "D" (or program)
    reasoning: Optional[str] = None  # Optional chain-of-thought for the example

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FewShotExample":
        # Drop legacy "choices" field if present from old history files
        if "choices" in d:
            del d["choices"]
        return cls(**d)


@dataclass
class Strategy:
    """
    A complete prompting strategy for the Financial QA task.

    id: unique identifier (UUID4 string).
    prompt_template: a Python format string with placeholders:
        {passage}, {question}, {few_shot_block}, {cot_instruction}.
    cot_format: how to elicit chain-of-thought reasoning.
    few_shot_examples: in-context examples prepended to the prompt.
    retrieval_config: optional retrieval-augmented generation settings.
    metadata: performance scores, lineage, and token costs.
    """

    id: str
    prompt_template: str
    cot_format: CoTFormat
    few_shot_examples: list[FewShotExample]
    retrieval_config: RetrievalConfig
    metadata: StrategyMetadata
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self) -> None:
        """Automatically escape any invalid formatting curly braces."""
        # Normalize spacing inside valid placeholders
        template = self.prompt_template
        template = re.sub(
            r"\{\s*(passage|question|few_shot_block|cot_instruction)\s*\}",
            lambda m: f"{{{m.group(1)}}}",
            template,
        )
        
        # 1. Replace double braces with placeholders to protect them
        temp_double_open = "__TEMP_DOUBLE_OPEN_BRACE_PLACEHOLDER__"
        temp_double_close = "__TEMP_DOUBLE_CLOSE_BRACE_PLACEHOLDER__"
        cleaned = template.replace("{{", temp_double_open).replace("}}", temp_double_close)
        
        # 2. Replace valid placeholders with temporary tokens
        valid_placeholders = {
            "{passage}": "__VALID_PASSAGE_PLACEHOLDER__",
            "{question}": "__VALID_QUESTION_PLACEHOLDER__",
            "{few_shot_block}": "__VALID_FEW_SHOT_PLACEHOLDER__",
            "{cot_instruction}": "__VALID_COT_PLACEHOLDER__"
        }
        
        for ph, token in valid_placeholders.items():
            cleaned = cleaned.replace(ph, token)
            
        # 3. Escape all remaining single curly braces
        cleaned = cleaned.replace("{", "{{").replace("}", "}}")
        
        # 4. Restore valid placeholders
        for ph, token in valid_placeholders.items():
            cleaned = cleaned.replace(token, ph)
            
        # 5. Restore original double braces
        cleaned = cleaned.replace(temp_double_open, "{{").replace(temp_double_close, "}}")
        
        self.prompt_template = cleaned

    def to_dict(self) -> dict:
        """Serialize the strategy to a JSON-compatible dictionary."""
        import json
        return {
            "id": self.id,
            "prompt_template": self.prompt_template,
            "cot_format": self.cot_format.value,
            "few_shot_examples": [ex.to_dict() for ex in self.few_shot_examples],
            "retrieval_config": self.retrieval_config.to_dict(),
            "metadata": self.metadata.to_dict(),
            "solver": self.solver.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Strategy":
        """Deserialize a strategy from a dictionary."""
        return cls(
            id=d["id"],
            prompt_template=d["prompt_template"],
            cot_format=CoTFormat(d["cot_format"]),
            few_shot_examples=[FewShotExample.from_dict(ex) for ex in d["few_shot_examples"]],
            retrieval_config=RetrievalConfig.from_dict(d["retrieval_config"]),
            metadata=StrategyMetadata.from_dict(d["metadata"]),
            solver=SolverConfig.from_dict(d.get("solver", {})),
        )

    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "Strategy":
        import json
        return cls.from_dict(json.loads(s))


@dataclass
class Reflection:
    """
    Structured analysis of a strategy's performance produced by the reflector.

    strategy_id: which strategy this reflects on.
    accuracy_by_type: mapping from question category to accuracy (0-1).
    top_failures: list of dicts describing the worst failure cases.
    hypothesis: a concrete, testable hypothesis for why the strategy failed
        in certain categories and what the next strategy should try.
    summary: one-paragraph prose summary of the reflection.
    raw_response: the full meta-agent response, kept for debugging.
    """

    strategy_id: str
    accuracy_by_type: dict[str, float]
    top_failures: list[dict[str, Any]]
    hypothesis: str
    summary: str
    raw_response: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Reflection":
        return cls(**d)
