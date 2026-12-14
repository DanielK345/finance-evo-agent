"""The generator engine: SGLang on the GPU, or a deterministic fake for offline tests."""

from __future__ import annotations

import hashlib
import json

from .config import Config


class SGLangModel:
    def __init__(self, name: str, gpu_memory_utilization: float = 0.7, max_model_len: int = 16384,
                 loras: dict[str, str] | None = None, max_lora_rank: int = 16):
        """loras: {name: local adapter folder}; pass lora=name to generate() to use one."""
        import sglang as sgl
        from transformers import AutoTokenizer

        self.name = name
        self.max_model_len = max_model_len
        print(f"Loading SGLang engine: {name}" + (f" with LoRA {sorted(loras)}" if loras else ""))
        extra = ({"enable_lora": True, "lora_paths": [f"{k}={v}" for k, v in loras.items()],
                  "max_lora_rank": max_lora_rank} if loras else {})
        self.engine = sgl.Engine(model_path=name, mem_fraction_static=gpu_memory_utilization,
                                 context_length=max_model_len, trust_remote_code=True, dtype="bfloat16", **extra)
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)

    def prompt(self, messages: list[dict], thinking: bool) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=thinking)

    def generate(self, prompts: list[str], max_tokens: int, temperature: float,
                 lora: str | None = None) -> list[tuple[str, int, int]]:
        params = {"max_new_tokens": max_tokens, "temperature": temperature,
                  "top_p": 1.0 if temperature == 0 else 0.95, "top_k": -1 if temperature == 0 else 20,
                  "min_p": 0.0, "presence_penalty": 0.0,
                  "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]}
        limit = self.max_model_len - max_tokens
        clipped = []
        for p in prompts:
            ids = self.tokenizer.encode(p, add_special_tokens=False)
            clipped.append(self.tokenizer.decode(ids[:limit]) if len(ids) > limit else p)
        return [(o["text"].strip(), o["meta_info"]["prompt_tokens"], o["meta_info"]["completion_tokens"])
                for o in self.engine.generate(clipped, params, lora_path=[lora] * len(clipped) if lora else None)]


class FakeModel:
    """
    Answers from the gold program with a fixed per-question probability, higher
    when a recall-turn rule shares words with the question. NOT a model: it only
    checks the wiring offline.
    """

    name = "fake-model"

    def __init__(self, gold_by_question: dict[str, str], skill: float = 0.5, boost: float = 0.4):
        self.gold, self.skill, self.boost = gold_by_question, skill, boost
        self.calls = 0

    def prompt(self, messages: list[dict], thinking: bool) -> str:
        return json.dumps(messages, ensure_ascii=False)

    def generate(self, prompts: list[str], max_tokens: int, temperature: float) -> list[tuple[str, int, int]]:
        self.calls += 1
        out = []
        for p in prompts:
            messages = json.loads(p)
            user = next(m["content"] for m in reversed(messages)
                        if m["role"] == "user" and "Câu hỏi: " in m["content"])
            question = user.rsplit("Câu hỏi: ", 1)[1].split("\n", 1)[0]
            gold = self.gold.get(question, "add(1, 1)")
            hints = " ".join(m["content"] for m in messages if m["role"] == "assistant")
            helped = any(w in hints for w in question.lower().split() if len(w) > 3)
            h = int(hashlib.md5(question.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            program = gold if h < self.skill + (self.boost if helped else 0) else "subtract(1, 2)"
            text = f"Phân tích.\n```plaintext\nprogram: {program}\nanswer: 0\n```"
            out.append((text, len(p) // 4, len(text) // 4))
        return out


def build_model(cfg: Config, items):
    if cfg.model.backend == "fake":
        return FakeModel({it.question: it.program for it in items if it.program})
    if cfg.model.backend != "sglang":
        raise ValueError(f"Unknown model backend {cfg.model.backend!r}")
    return SGLangModel(cfg.model.name, cfg.model.gpu_memory_utilization, cfg.model.max_model_len)
