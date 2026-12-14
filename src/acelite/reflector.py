"""
One failed training question -> one general rule (DeepSeek, JSON mode), or a
deterministic fake for offline tests. The API key comes from the environment
(.env at the repo root) and is never logged.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .config import ReflectorCfg
from .data import Item

logger = logging.getLogger(__name__)

SYSTEM = (
    "Bạn phân tích vì sao một mô hình hỏi đáp tài chính tiếng Việt viết sai chương trình DSL, "
    "rồi viết MỘT quy tắc tổng quát giúp các bài tương tự. Chỉ trả về json."
)
TEMPLATE = """=== DSL ===
Phẳng: op1(a, b), op2(#0, c). Phép: add, subtract, multiply, divide, table_max, table_min, table_sum, table_average
(table_xxx nhận (nhãn_hàng, none)). Phần trăm là số thập phân (0.41), không nhân 100.

=== CA SAI ===
Câu hỏi: {question}
Bối cảnh:\n{context}
Chương trình đúng: {gold}  ->  {gold_val}
Chương trình của mô hình: {pred}  ->  {pred_val}
Quy tắc đã có trong playbook (không lặp lại):
{playbook}
{feedback}
=== YÊU CẦU ===
Trả về json {{"rule": "..."}}: một câu tiếng Việt tối đa 200 ký tự, bắt đầu bằng "Khi", nêu điều kiện nhận ra
dạng câu hỏi và cách chọn số hoặc lập chương trình (toán hạng gọi theo vai trò như giá_trị_mới, không ghi con số,
năm, tên công ty hay tên hàng cụ thể của bài này)."""


# The table often starts thousands of characters in, so the whole context goes (p90 of train: 5k characters).
MAX_CONTEXT_CHARS = 8000


def build_prompt(item: Item, pred, playbook_lines: str, feedback: str = "") -> str:
    ctx = item.context if len(item.context) <= MAX_CONTEXT_CHARS else item.context[:MAX_CONTEXT_CHARS] + " ..."
    return TEMPLATE.format(
        question=item.question, context=ctx, gold=item.program, gold_val=item.gold_val,
        pred=pred.program or "(không có)", pred_val=pred.value, playbook=playbook_lines,
        feedback=f"Lần thử trước bị loại vì: {feedback}. Hãy đề xuất quy tắc khác.\n" if feedback else "",
    )


def parse_rule(text: str) -> Optional[str]:
    m = re.search(r"\{.*\}", text or "", flags=re.S)
    if not m:
        return None
    try:
        rule = json.loads(m.group(0)).get("rule")
    except (json.JSONDecodeError, AttributeError):
        return None
    return " ".join(rule.split()) if isinstance(rule, str) and rule.strip() else None


class DeepSeekReflector:
    def __init__(self, cfg: ReflectorCfg):
        self.cfg = cfg
        if not os.environ.get(cfg.key_env):
            raise RuntimeError(f"The reflector needs ${cfg.key_env}: put it in .env at the repo root or export it.")
        self.calls = 0
        self.cost_usd = 0.0

    def propose(self, cases: list[tuple[Item, object, str]], prompts: list[str]) -> list[Optional[str]]:
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as pool:
            replies = list(pool.map(self._call, prompts))
        self.calls += len(prompts)
        self.cost_usd += sum(cost for _, cost in replies)
        return [parse_rule(text) for text, _ in replies]

    def _call(self, prompt: str) -> tuple[str, float]:
        c = self.cfg
        body = json.dumps({
            "model": c.model, "temperature": 0.0, "max_tokens": c.max_tokens, "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ[c.key_env]}"}
        delay = 2.0
        for attempt in range(5):
            try:
                req = urllib.request.Request(c.base_url + "/chat/completions", data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usage") or {}
                tin = usage.get("prompt_tokens", 0)
                hit = min(usage.get("prompt_cache_hit_tokens", 0), tin)
                cost = (hit * c.price_hit + (tin - hit) * c.price_in
                        + usage.get("completion_tokens", 0) * c.price_out) / 1e6
                text = data["choices"][0]["message"].get("content") or ""
                if text.strip() or attempt == 4:      # JSON mode can return blank content: retry
                    return text, cost
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
                status = getattr(exc, "code", None)
                logger.warning("Reflector call failed (attempt %d/5, status=%s): %s", attempt + 1, status,
                               type(exc).__name__)
                if status in (400, 401, 402, 403, 404, 422):
                    break                              # bad request, key or balance: retrying will not help
            time.sleep(delay)
            delay *= 2
        return "", 0.0


class FakeReflector:
    """A rule that names the question's own words, so the fake generator 'benefits' from it."""

    def __init__(self, cfg: ReflectorCfg):
        self.calls, self.cost_usd = 0, 0.0

    def propose(self, cases, prompts):
        self.calls += len(prompts)
        return [f"Khi hỏi dạng {' '.join(item.question.split()[:8])}, lập chương trình đúng thứ tự số liệu."
                for item, _, _ in cases]


def build_reflector(cfg: ReflectorCfg):
    if cfg.backend == "fake":
        return FakeReflector(cfg)
    if cfg.backend != "deepseek":
        raise ValueError(f"Unknown reflector backend {cfg.backend!r}")
    return DeepSeekReflector(cfg)
