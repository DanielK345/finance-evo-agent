"""
model/main.py — QwenInference: SGLang-based inference wrapper for Qwen3.5-4B-AWQ.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from .helpers import extract_answer

logger = logging.getLogger(__name__)

@dataclass
class GenerationResult:
    """Holds the raw text output and token counts for a single example."""

    raw_output: str
    predicted_answer: Optional[str]  # "A", "B", "C", "D", or None
    input_tokens: int
    output_tokens: int


class QwenInference:
    """
    SGLang-backed inference wrapper for Qwen3.5-Instruct models.

    Parameters
    ----------
    model_name_or_path:
        HuggingFace model ID or local path. For A10G GPUs use the AWQ variant:
        "QuantTrio/Qwen3.5-4B-AWQ"

    max_new_tokens:
        Maximum tokens generated per example.
    temperature:
        Sampling temperature. 0.0 = greedy decoding.
    use_4bit:
        If True and the model name doesn't already indicate quantization,
        logs a warning. For A10G, pass an AWQ/GPTQ model name instead.
    gpu_memory_utilization:
        Fraction of GPU memory SGLang may use for weights + KV cache (0–1).
    max_model_len:
        Maximum sequence length (prompt + completion). Longer sequences are
        truncated. 2048 is sufficient for typical QA passages.
    """

    def __init__(
        self,
        model_name_or_path: str = "QuantTrio/Qwen3.5-4B-AWQ",

        max_new_tokens: int = 256,
        temperature: float = 0.0,
        use_4bit: bool = True,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 8192,
    ):
        self.model_name_or_path = model_name_or_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.use_4bit = use_4bit
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_model_len = max_model_len

        self._llm = None
        self._tokenizer = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the model via SGLang. Call once before inference."""
        import sglang as sgl
        from transformers import AutoTokenizer

        name = self.model_name_or_path

        logger.info(
            "Loading SGLang engine: model=%s gpu_mem=%.0f%%",
            name,
            self.gpu_memory_utilization * 100,
        )

        print(
            f"Loading SGLang engine: model={name} gpu_mem={self.gpu_memory_utilization * 100:.0f}% max_model_len={self.max_model_len}"
        )
        self._llm = sgl.Engine(
            model_path=name,
            mem_fraction_static=self.gpu_memory_utilization,
            context_length=self.max_model_len,
            trust_remote_code=True,
            dtype="bfloat16",
        )

        # Load tokenizer separately for apply_chat_template / count_tokens.
        self._tokenizer = AutoTokenizer.from_pretrained(
            name,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        logger.info("Model loaded successfully via SGLang.")
        print("Model loaded successfully via SGLang.")

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def generate_batch(
        self,
        prompts: list[str],
        cot_format: bool = False,
        max_new_tokens: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        temperature: Optional[float] = None,
    ) -> list[GenerationResult]:
        """
        Run generation for a list of already-formatted prompt strings.

        SGLang handles batching and scheduling internally — pass all prompts
        at once for maximum throughput.

        max_new_tokens / repetition_penalty / temperature override the instance
        settings for this call only (the EvoACE inner loop uses direct output with
        a small cap while the outer scaffold may use CoT). An explicit temperature
        > 0 samples with top_p 0.95, top_k 20 and no presence penalty.
        """
        if self._llm is None:
            raise RuntimeError("Call load() before generate_batch().")

        # Choose deterministic, lower-cost decoding settings for direct (non-CoT)
        # generation to improve extraction reliability and reduce truncation.
        if temperature is not None:
            temp = float(temperature)
            t_p, t_k, m_p, p_p = (0.95, 20, 0.0, 0.0) if temp > 0.0 else (1.0, -1, 0.0, 0.0)
        elif self.temperature > 0.0:
            if cot_format:
                # Thinking mode for precise coding tasks (e.g. CoT Program Generation)
                temp = 0.6 if self.temperature == 1.0 or self.temperature == 0.7 else self.temperature
                t_p = 0.95
                t_k = 20
                m_p = 0.0
                p_p = 0.0
            else:
                # Instruct (or non-thinking) mode for reasoning tasks
                temp = self.temperature
                t_p = 0.95
                t_k = 20
                m_p = 0.0
                p_p = 1.5
        else:
            temp = 0.0
            t_p = 1.0
            t_k = -1
            m_p = 0.0
            p_p = 0.0

        # Enforce conservative token cap for direct strategies (non-CoT).
        # Keep larger budgets when CoT is enabled.
        if max_new_tokens is not None:
            call_max_new_tokens = max_new_tokens
        elif cot_format:
            call_max_new_tokens = self.max_new_tokens
        else:
            call_max_new_tokens = min(self.max_new_tokens, 256)

        sampling_params = {
            "max_new_tokens": call_max_new_tokens,
            "temperature": temp,
            "top_p": t_p,
            "top_k": t_k,
            "min_p": m_p,
            "presence_penalty": p_p,
            "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"],
        }
        if repetition_penalty is not None and repetition_penalty != 1.0:
            sampling_params["repetition_penalty"] = repetition_penalty

        # Truncate prompts that exceed the context budget.
        max_input = self.max_model_len - max(self.max_new_tokens, call_max_new_tokens)
        if max_input <= 0:
            raise ValueError(
                f"max_model_len ({self.max_model_len}) must be strictly greater than "
                f"max_new_tokens ({self.max_new_tokens}) to leave room for the prompt."
            )
        truncated = []
        for p in prompts:
            ids = self._tokenizer.encode(p, add_special_tokens=False)
            if len(ids) > max_input:
                ids = ids[:max_input]
                p = self._tokenizer.decode(ids, skip_special_tokens=True)
            truncated.append(p)

        outputs = self._llm.generate(truncated, sampling_params)

        results: list[GenerationResult] = []
        for out in outputs:
            raw_text = out["text"].strip()
            predicted = extract_answer(raw_text)
            input_tokens = out["meta_info"]["prompt_tokens"]
            output_tokens = out["meta_info"]["completion_tokens"]
            results.append(
                GenerationResult(
                    raw_output=raw_text,
                    predicted_answer=predicted,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                )
            )

        return results

    def repair_program(self, program: str) -> str:
        """
        Validate and optionally repair a generated DSL program if it's invalid.
        """
        from src.proposer.helpers import is_valid_dsl_program

        if not program or is_valid_dsl_program(program):
            return program

        logger.debug("Attempting to repair invalid program: %s", program)
        repair_rules = (
            "1. Each step is a separate function call, separated by commas.\n"
            "2. DO NOT nest function calls (e.g., `divide(table_average(...), ...)` is invalid).\n"
            "3. Use `#0`, `#1`, ... to reference results of previous steps.\n"
            "4. For percentage questions, the final result must be a decimal ratio (e.g., 0.05), not multiplied by 100.\n"
            "5. Use only these functions: add, subtract, multiply, divide, table_max, table_min, table_sum, table_average."
        )
        system_message = (
            "You are an expert DSL syntax corrector. Your task is to repair a given program to make it valid. "
            "Only output the corrected program, prefixed with `PROGRAM:`."
        )
        user_message = (
            f"The following program is invalid: `{program}`.\n\n"
            f"Rewrite it to be a valid, flat-step DSL program.\n\n"
            f"Rules:\n{repair_rules}\n\n"
            f"Valid program:"
        )
        prompt = self.format_prompt(
            system_message=system_message,
            user_message=user_message,
            enable_thinking=False,
        )
        raw_repaired = self.generate_text(prompt, max_new_tokens=128, temperature=0.0)
        repaired_program = extract_answer(raw_repaired)

        if repaired_program and is_valid_dsl_program(repaired_program):
            logger.debug("Successfully repaired program to: %s", repaired_program)
            return repaired_program
        else:
            logger.warning(
                "Failed to repair program. Repaired (raw): %r, Extracted: %r. Returning original.",
                raw_repaired,
                repaired_program,
            )
            return program

    def format_prompt(
        self,
        system_message: Optional[str] = None,
        user_message: Optional[str] = None,
        enable_thinking: bool = False,
        messages: Optional[list[dict]] = None,
    ) -> str:
        """
        Build a ChatML-formatted string for Qwen-Instruct using the
        tokenizer's apply_chat_template().

        For Qwen3 models, enable_thinking=False (default) injects the /no_think
        control token which disables the verbose reasoning block and produces
        direct answers — critical for eval throughput and token budget.
        Set enable_thinking=True only for meta-agent tasks (reflection/proposing)
        where reasoning quality matters more than brevity.

        Pass ``messages`` (a full chat, e.g. system + recall turn + question)
        instead of system_message / user_message for multi-turn prompts.
        """
        if self._tokenizer is None:
            raise RuntimeError("Call load() before format_prompt().")
        if messages is None:
            if system_message is None or user_message is None:
                raise ValueError("format_prompt needs messages, or system_message and user_message.")
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ]
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # Older tokenizers (Qwen2.5) don't support enable_thinking — fall back
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 8192,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        presence_penalty: float = 1.5,
        repetition_penalty: float = 1.0,
        guided_json: Optional[dict | str] = None,
    ) -> str:
        """
        Single unconstrained text generation — used by self_proposer / self_reflector.

        Unlike generate_batch() which is optimised for high-throughput MC inference,
        this is for low-volume, long-form generation (strategy proposals, reflections).
        Returns the raw generated text string.
        """
        if self._llm is None:
            raise RuntimeError("Call load() before generate_text().")

        # For guided JSON, enforce deterministic decoding
        if guided_json is not None:
            temp = 0.0
            t_p = 1.0
            t_k = -1
            m_p = 0.0
            p_p = 0.0
        else:
            temp = temperature
            t_p = top_p
            t_k = top_k
            m_p = min_p
            p_p = presence_penalty

        sampling_params = {
            "max_new_tokens": max_new_tokens,
            "temperature": temp,
            "top_p": t_p,
            "top_k": t_k,
            "min_p": m_p,
            "presence_penalty": p_p,
            "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"],
        }
        # Forward repetition_penalty (it used to be accepted and dropped).
        if repetition_penalty is not None and repetition_penalty != 1.0:
            sampling_params["repetition_penalty"] = repetition_penalty

        if guided_json is not None:
            if isinstance(guided_json, dict):
                import json
                sampling_params["json_schema"] = json.dumps(guided_json)
            else:
                sampling_params["json_schema"] = guided_json

        max_input = self.max_model_len - max_new_tokens
        ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > max_input:
            ids = ids[:max_input]
            prompt = self._tokenizer.decode(ids, skip_special_tokens=True)

        output = self._llm.generate(prompt, sampling_params)
        return output["text"].strip()

    def generate_texts(
        self,
        prompts: list[str],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        repetition_penalty: float = 1.0,
        guided_json: Optional[dict | str] = None,
    ) -> list[tuple[str, int, int]]:
        """
        Batched text generation (one SGLang call) for meta tasks such as the
        EvoACE inner reflector. Returns (text, prompt_tokens, completion_tokens)
        per prompt, in order.
        """
        if self._llm is None:
            raise RuntimeError("Call load() before generate_texts().")
        if not prompts:
            return []
        sampling_params = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 1.0 if temperature == 0.0 else 0.95,
            "top_k": -1 if temperature == 0.0 else 20,
            "min_p": 0.0,
            "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"],
        }
        if repetition_penalty is not None and repetition_penalty != 1.0:
            sampling_params["repetition_penalty"] = repetition_penalty
        if guided_json is not None:
            import json
            sampling_params["json_schema"] = (
                json.dumps(guided_json) if isinstance(guided_json, dict) else guided_json
            )
        max_input = self.max_model_len - max_new_tokens
        truncated = []
        for p in prompts:
            ids = self._tokenizer.encode(p, add_special_tokens=False)
            if len(ids) > max_input:
                p = self._tokenizer.decode(ids[:max_input], skip_special_tokens=True)
            truncated.append(p)
        outputs = self._llm.generate(truncated, sampling_params)
        return [
            (
                out["text"].strip(),
                out["meta_info"].get("prompt_tokens", 0),
                out["meta_info"].get("completion_tokens", 0),
            )
            for out in outputs
        ]

    def count_tokens(self, text: str) -> int:
        if self._tokenizer is None:
            raise RuntimeError("Call load() before count_tokens().")
        return len(self._tokenizer.encode(text, add_special_tokens=False))

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None
