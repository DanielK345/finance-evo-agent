"""
ace/fake.py — A deterministic stand-in for QwenInference (offline tests only).

It lets the whole EvoACE pipeline (inner loop, curator, outer loop, reports,
Modal-free CLI) run on a laptop without a GPU, so wiring bugs show up before a
paid Modal run. It is NOT a model: it answers from the gold program with a
fixed per-question probability, a little higher when a retrieved bullet or a
promoted rule shares words with the question, and writes rules from the
cluster pattern the reflector prompt shows it.

Select it with `model.backend: fake` and `reflector.backend: fake`.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Optional

from src.evaluator.metrics import op_sequence, plan_family, split_steps, step_args
from src.model.main import GenerationResult

from .text import rule_ops, word_set


def _u(text: str, salt: str = "") -> float:
    h = hashlib.md5((salt + text).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def corrupt(program: str) -> str:
    """A plausible wrong program for the same question."""
    steps = split_steps(program)
    if not steps:
        return "add(1, 1)"
    fam = plan_family(program)
    rendered = []
    for i, (op, args) in enumerate(steps):
        a = step_args(op, args)
        rendered.append((op, a))
    if fam == "PCT_CHANGE" and rendered[0][0] == "subtract":
        new = rendered[0][1][0]
        return f"subtract({rendered[0][1][0]}, {rendered[0][1][1]}), divide(#0, {new})"
    if fam == "TABLE_AGG":
        op, a = rendered[0]
        swapped = "table_min" if op != "table_min" else "table_max"
        return f"{swapped}({a[0]}, none)"
    if len(rendered) > 1:
        return ", ".join(f"{op}({', '.join(a)})" for op, a in rendered[:-1])
    op, a = rendered[0]
    if len(a) == 2:
        return f"{op}({a[1]}, {a[0]})"
    return program


class FakeModel:
    model_name_or_path = "fake-model"

    def __init__(self, gold_by_question: dict[str, str], base_skill: float = 0.5, bullet_boost: float = 0.3):
        self.gold = gold_by_question
        self.base_skill = base_skill
        self.bullet_boost = bullet_boost
        self.max_new_tokens = 256
        self.temperature = 0.0
        self.calls = {"generate_batch": 0, "generate_texts": 0, "generate_text": 0}

    # -- QwenInference API ----------------------------------------------------
    def load(self) -> None:
        return None

    @property
    def is_loaded(self) -> bool:
        return True

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def format_prompt(self, system_message=None, user_message=None, enable_thinking=False, messages=None) -> str:
        if messages is None:
            messages = [
                {"role": "system", "content": system_message or ""},
                {"role": "user", "content": user_message or ""},
            ]
        return json.dumps({"messages": messages, "thinking": bool(enable_thinking)}, ensure_ascii=False)

    def generate_batch(self, prompts, cot_format=False, max_new_tokens=None, repetition_penalty=None, temperature=None):
        self.calls["generate_batch"] += 1
        out = []
        for p in prompts:
            text = self._answer(p, cot_format)
            out.append(GenerationResult(raw_output=text, predicted_answer=None,
                                        input_tokens=self.count_tokens(p), output_tokens=self.count_tokens(text)))
        return out

    def generate_texts(self, prompts, max_new_tokens=512, temperature=0.0, repetition_penalty=1.0, guided_json=None):
        self.calls["generate_texts"] += 1
        res = []
        for p in prompts:
            text = self._meta(p, guided_json)
            res.append((text, self.count_tokens(p), self.count_tokens(text)))
        return res

    def generate_text(self, prompt, max_new_tokens=512, temperature=0.0, top_p=0.95, top_k=20,
                      min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0, guided_json=None) -> str:
        self.calls["generate_text"] += 1
        if guided_json is not None:
            return self._meta(prompt, guided_json)
        return "<think>Phân tích ngắn.</think>Các lỗi chủ yếu do chọn sai mẫu số và sai số liệu."

    def repair_program(self, program: str) -> str:
        return program

    # -- behaviour ----------------------------------------------------------------
    @staticmethod
    def _messages(prompt: str) -> tuple[list[dict], bool]:
        try:
            d = json.loads(prompt)
            return d["messages"], d.get("thinking", False)
        except (json.JSONDecodeError, KeyError, TypeError):
            return [{"role": "user", "content": prompt}], False

    def _answer(self, prompt: str, cot_format: bool) -> str:
        messages, thinking = self._messages(prompt)
        user = messages[-1]["content"]
        question = user.rsplit("Câu hỏi: ", 1)[-1].split("\n", 1)[0].strip()
        gold = self.gold.get(question)
        if gold is None:
            return "PROGRAM: invalid"
        q_words = word_set(question)
        helped = False
        hints = [m["content"] for m in messages if m["role"] == "assistant"]
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
        if "QUY TẮC ĐÃ ĐƯỢC KIỂM CHỨNG" in system:
            hints.append(system.split("QUY TẮC ĐÃ ĐƯỢC KIỂM CHỨNG", 1)[1][:2000])
        gold_ops = op_sequence(gold)
        for h in hints:
            for line in h.splitlines():
                # A hint helps when it states the right formula for this question,
                # or shares many words with it.
                if [op for op, _ in rule_ops(line)] == gold_ops:
                    helped = True
                w = word_set(line)
                if w and len(q_words & w) / max(1, min(len(q_words), len(w))) >= 0.34:
                    helped = True
        p = self.base_skill + (self.bullet_boost if helped else 0.0)
        program = gold if _u(question) < p else corrupt(gold)
        if "```plaintext" in user:  # reasoning brief / think: analysis, then ViNumQA's answer block
            head = "<think>Xác định số liệu.</think>\n" if thinking else ""
            return f"{head}Phân tích: lấy số liệu từ bảng rồi tính.\n```plaintext\nprogram: {program}\nanswer: 0\n```"
        if cot_format or thinking:
            payload = {"Reasoning": "Trích xuất số liệu rồi tính.", "Program syntax": program, "Numerical result": "0"}
            return "<think>Xác định số liệu.</think>\n" + json.dumps(payload, ensure_ascii=False)
        return f"PROGRAM: {program}"

    def _meta(self, prompt: str, schema) -> str:
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except json.JSONDecodeError:
                schema = {}
        props = (schema or {}).get("properties", {})
        messages, _ = self._messages(prompt)
        text = "\n".join(m["content"] for m in messages)
        if "new_strategy" in props:
            return json.dumps(self._rule(text), ensure_ascii=False)
        if "instruction_phrasing" in props:
            return json.dumps({
                "hypothesis": "Nhấn mạnh mẫu số là giá trị kỳ gốc.",
                "instruction_phrasing": "Đọc kỹ câu hỏi, xác định đúng kỳ gốc và kỳ mới trước khi viết chương trình.",
                "cot_format": "none",
                "few_shot_examples": [],
                "reasoning": "Lỗi chủ yếu ở mẫu số.",
            }, ensure_ascii=False)
        if "hypothesis" in props:
            return json.dumps({
                "accuracy_by_type": {},
                "failure_patterns": ["sai mẫu số", "sai số liệu"],
                "hypothesis": "Scaffold cần quy tắc rõ hơn về mẫu số khi tính tăng trưởng.",
                "summary": "Lỗi tập trung ở tăng trưởng và đọc bảng.",
            }, ensure_ascii=False)
        return "{}"

    def _rule(self, text: str) -> dict:
        pattern = re.search(r"Mẫu đúng của cụm: `([^`]*)`", text)
        lesson = re.search(r"Mô tả cụm: (.*)", text)
        retry = "Lần thử trước bị loại" in text
        pat = pattern.group(1).strip() if pattern else ""
        if len(re.findall(r"\w+\(", pat)) < 2:
            pat = "subtract(giá_trị_mới, giá_trị_cũ), divide(#0, giá_trị_cũ)"
        topic = (lesson.group(1) if lesson else "câu hỏi tài chính").split(":")[0].split(";")[0].strip().lower()
        topic = " ".join(topic.split()[:7])
        lead = "Nếu" if retry else "Khi"
        rule = f"{lead} gặp {topic}, dùng {pat}."
        if len(rule) > 180:
            rule = f"{lead} gặp {' '.join(topic.split()[:4])}, dùng {pat}."
        ids = re.findall(r"\[([a-z]{2}-\d{5})\]", text)
        return {
            "error_type": "wrong_formula",
            "root_cause": "Chọn sai công thức cho dạng câu hỏi này.",
            "new_strategy": rule,
            "bullet_tags": [{"id": i, "tag": "helpful" if k == 0 else "neutral"} for k, i in enumerate(ids[:3])],
        }
