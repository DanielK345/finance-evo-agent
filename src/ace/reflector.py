"""
ace/reflector.py — The inner reflector: one failed training question -> one general rule.

Prompt: ACE's Appendix C rewritten in Vietnamese for this dataset (literal
constants, no greater/exp, decimal ratios), with cluster hints, diagnosis
blocks, counterfactual solved cases and Verify-Iterate feedback.

Backends:
    qwen    the same SGLang engine as the generator; all prompts of a
            mini-batch go out in ONE batched call (model.generate_texts)
    openai  any OpenAI-compatible Chat Completions endpoint, called
            concurrently from a thread pool with retries; the key comes from
            an environment variable and is never logged
    fake    the offline FakeModel (tests)

Every call is logged to reflector_calls.jsonl with tokens, latency and cost.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from src.evaluator.metrics import count_ops, op_sequence

from .clusters import ClusterSet
from .playbook import Playbook
from .runner import Item, Prediction

logger = logging.getLogger(__name__)


class BulletTag(BaseModel):
    id: str
    tag: str


class InnerReflectionSchema(BaseModel):
    error_type: str = Field(..., description="Loại lỗi")
    root_cause: str = Field(..., description="Một câu nêu nguyên nhân")
    new_strategy: str = Field(..., description="Một quy tắc tổng quát, tối đa 180 ký tự, bắt đầu bằng 'Khi'")
    bullet_tags: list[BulletTag] = Field(default_factory=list)


SYSTEM_INNER_REFLECT = (
    "Bạn đang phân tích vì sao một mô hình hỏi đáp tài chính tiếng Việt viết sai chương trình DSL. "
    "Mục tiêu: viết một QUY TẮC TỔNG QUÁT giúp các bài tương tự, KHÔNG phải lời giải cho bài này. "
    "Chỉ trả về JSON đúng schema."
)

_DSL_RULES = """=== QUY TẮC DSL CỦA BỘ DỮ LIỆU ===
- Phẳng: op1(a, b), op2(#0, c). Không lồng hàm.
- Phép toán: add, subtract, multiply, divide, table_max, table_min, table_sum, table_average (table_xxx nhận (nhãn_hàng, none)).
- Kết quả phần trăm là số thập phân (0.41, không phải 41). Không bao giờ nhân 100.
- subtract(a, b) = a - b. Thay đổi: subtract(mới, cũ), kể cả khi âm.
- Hằng số viết trực tiếp: 1, 2, 3, 100, 1000. KHÔNG dùng const_ và KHÔNG bịa hằng số.
- Toán hạng trong quy tắc là TÊN VAI TRÒ (giá_trị_mới, giá_trị_cũ, phần, tổng, v1, v2...), không phải con số cụ thể.

=== BẪY CÔNG THỨC CẦN TRÁNH ===
- Trung bình N giá trị: cộng dồn rồi divide(#k, N); KHÔNG add(tổng, N).
- Khoảng biến động: table_max(h, none), table_min(h, none), subtract(#0, #1).
- Tăng trưởng: mẫu số là giá trị CŨ: divide(#0, giá_trị_cũ)."""

_TASK = """=== NHIỆM VỤ ===
Trả về DUY NHẤT một JSON:
{{"error_type": "wrong_number | wrong_operation | unit_mismatch | wrong_row_col | missing_step | wrong_formula | no_program | exec_mismatch | wrong_value | magnitude_error | sign_error | missed_step | extra_step | wrong_aggregate | wrong_direct_value",
 "root_cause": "Một câu nêu loại sai lầm.",
 "new_strategy": "Một quy tắc tổng quát (xem yêu cầu).",
 "bullet_tags": [{{"id": "xx-00001", "tag": "helpful|harmful|neutral"}}]}}

=== YÊU CẦU CHO new_strategy ===
1. Là MẪU TỔNG QUÁT cho nhiều câu hỏi trong cụm {cluster_id}, không phải lời giải bài này.
2. KHÔNG chứa con số cụ thể, năm, tên công ty, mã cổ phiếu, tên hàng/cột của bài này.
3. Có ÍT NHẤT HAI phép toán DSL viết kèm ngoặc, ví dụ subtract(giá_trị_mới, giá_trị_cũ), divide(#0, giá_trị_cũ).
4. Nêu rõ MỌI toán hạng; với divide() luôn nêu rõ mẫu số.
5. Tối đa {max_chars} ký tự, một câu, viết bằng tiếng Việt.
6. BẮT ĐẦU bằng "Khi <từ khóa của dạng câu hỏi>," để hệ thống truy xuất đúng.
7. #N ở bước i chỉ được tham chiếu bước trước đó (N < i).
8. Không trùng các mẫu đã có trong playbook (liệt kê ở trên).
9. Gắn thẻ helpful / harmful / neutral cho các quy tắc đã được truy xuất (nếu có)."""

_DIAG_BLOCKS = {
    "magnitude_error": "Lỗi độ lớn (lệch 10^k): quy tắc phải nói rõ cách xử lý đơn vị (triệu, tỷ, phần trăm dạng thập phân).",
    "missed_step": "Thiếu bước: chương trình đúng có {gold_steps} bước, mô hình viết {pred_steps}. Quy tắc phải nêu đủ các bước với toán hạng có tên.",
    "extra_step": "Thừa bước: phép toán đầu của lời giải đúng là {gold_first}, của mô hình là {pred_first}. Quy tắc phải gắn từ khóa câu hỏi với phép toán đúng.",
    "wrong_direct_value": "Đúng dạng phép toán nhưng sai số liệu: quy tắc nên chỉ cách chọn đúng số (kỳ, đơn vị, hàng) cho dạng câu hỏi này.",
    "wrong_operation": "Sai phép toán: phép đầu của lời giải đúng là {gold_first}, của mô hình là {pred_first}. Quy tắc phải gắn từ khóa câu hỏi với phép toán đúng.",
    "sign_error": "Sai dấu: các toán hạng của subtract bị đảo. Quy tắc phải nói rõ subtract(mới, cũ).",
    "wrong_aggregate": "Dùng sai hàm bảng (table_xxx) hoặc thiếu hàm bảng: quy tắc phải nói khi nào dùng table_xxx cho cả hàng và khi nào chép từng ô.",
    "no_program": "Mô hình không tạo được chương trình hợp lệ: quy tắc phải nêu mẫu chương trình phẳng cho dạng câu hỏi này.",
    "exec_fail": "Chương trình không chạy được (sai cú pháp, chia cho 0, nhãn hàng không khớp): quy tắc phải nêu cú pháp đúng.",
}


@dataclass
class ReflectCase:
    item: Item
    pred: Prediction
    diagnosis: str
    retrieved: list[str] = field(default_factory=list)     # rendered bullets shown to the generator
    counterfactuals: list[tuple[str, str]] = field(default_factory=list)  # (question, gold program)
    feedback: Optional[dict] = None                         # {"reason": ..., "previous": ...}
    round_idx: int = 0
    step: int = 0


def existing_patterns(playbook: Playbook, limit: int = 30) -> str:
    if not len(playbook):
        return "(chưa có)"
    return "\n".join(f"- {b.render()}" for b in playbook.list()[:limit])


def build_reflect_prompt(case: ReflectCase, playbook: Playbook, clusters: ClusterSet, cfg) -> str:
    c = clusters.get(case.item.cluster)
    ctx = case.item.context
    if len(ctx) > cfg.context_chars:
        ctx = ctx[: cfg.context_chars] + " ..."
    wrong = "\n".join(f"  - {w}" for w in c.top_wrong_patterns) or "  (không có)"
    lines = [
        _DSL_RULES,
        "",
        "=== PHÂN TÍCH CỤM ===",
        f"Cụm (cluster): {c.id}",
        f"Mô tả cụm: {c.lesson}",
        f"Mẫu đúng của cụm: `{c.canonical_pattern}`",
        "Các mẫu sai thường gặp trong cụm:",
        wrong,
        "Quy tắc của bạn sẽ được truy xuất chủ yếu cho câu hỏi thuộc cụm này, nên phần điều kiện phải khớp chủ đề cụm.",
        "",
        "=== CA NÀY ===",
        f"Câu hỏi: {case.item.question}",
        f"Bối cảnh (rút gọn): {ctx}",
        f"Chương trình đúng: {case.item.gold_program}  ->  Đáp án: {case.item.gold_val}",
        f"Chương trình của mô hình: {case.pred.program}  ->  Kết quả: {case.pred.value}",
        f"Loại lỗi (chẩn đoán): {case.diagnosis}",
        "Các quy tắc đã được truy xuất cho câu này:",
        "\n".join(case.retrieved) if case.retrieved else "(không có)",
        "",
        "=== CÁC MẪU ĐÃ CÓ TRONG PLAYBOOK (KHÔNG LẶP LẠI) ===",
        existing_patterns(playbook),
    ]
    extra = []
    block = _DIAG_BLOCKS.get(case.diagnosis)
    if block:
        gold_ops, pred_ops = op_sequence(case.item.gold_program), op_sequence(case.pred.program)
        extra.append(block.format(
            gold_steps=count_ops(case.item.gold_program), pred_steps=count_ops(case.pred.program),
            gold_first=gold_ops[0] if gold_ops else "-", pred_first=pred_ops[0] if pred_ops else "-",
        ))
    if case.item.n_steps >= 3:
        extra.append("Bài có từ 3 bước trở lên: nêu từng bước với toán hạng có tên; #N chỉ tham chiếu bước trước.")
    if len(case.counterfactuals) >= 2:
        extra.append("Các bài tương tự mà mô hình đã giải ĐÚNG (tìm điều kiện phân biệt bài bị sai):")
        extra += [f"  - {q} -> {p}" for q, p in case.counterfactuals]
    if case.feedback:
        extra.append(
            f"Lần thử trước bị loại: {case.feedback.get('reason')}. Quy tắc bị loại: \"{case.feedback.get('previous')}\". "
            "KHÔNG viết lại quy tắc đó bằng lời khác; hãy đưa ra một quy tắc khác về bản chất."
        )
    if extra:
        lines += ["", "=== LƯU Ý ==="] + extra
    lines += ["", _TASK.format(cluster_id=c.id, max_chars=cfg.max_rule_chars)]
    return "\n".join(lines)


def build_demotion_prompt(hypothesis: str, cluster_id: str, clusters: ClusterSet, playbook: Playbook, cfg) -> str:
    """Turn an outer-loop scaffold change that helped one cluster into a candidate local rule."""
    c = clusters.get(cluster_id)
    return "\n".join([
        _DSL_RULES,
        "",
        "=== BỐI CẢNH ===",
        "Một thay đổi toàn cục của prompt đã giúp cụm câu hỏi dưới đây nhưng làm hại các cụm khác.",
        f"Thay đổi (giả thuyết): {hypothesis}",
        f"Cụm (cluster): {c.id}",
        f"Mô tả cụm: {c.lesson}",
        f"Mẫu đúng của cụm: `{c.canonical_pattern}`",
        "Hãy viết lại ý tưởng đó thành MỘT quy tắc cục bộ chỉ áp dụng cho cụm này.",
        "",
        "=== CÁC MẪU ĐÃ CÓ TRONG PLAYBOOK (KHÔNG LẶP LẠI) ===",
        existing_patterns(playbook),
        "",
        _TASK.format(cluster_id=c.id, max_chars=cfg.max_rule_chars),
    ])


def parse_reflection(text: str) -> Optional[dict]:
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    candidates = [text]
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        candidates.append(m.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("new_strategy"), str):
            data["new_strategy"] = " ".join(data["new_strategy"].split())
            data.setdefault("bullet_tags", [])
            return data
    return None


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class InnerReflector:
    def __init__(self, cfg, model=None, log_path: Optional[Path] = None):
        self.cfg = cfg
        self.model = model
        self.log_path = Path(log_path) if log_path else None
        self.backend = cfg.backend
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.cost_usd = 0.0
        self.seconds = 0.0
        if self.backend in ("qwen", "fake") and model is None:
            raise ValueError("The qwen/fake reflector backend needs the generator model.")
        if self.backend == "openai" and not os.environ.get(cfg.api_key_env):
            raise RuntimeError(
                f"reflector.backend=openai but ${cfg.api_key_env} is not set "
                "(on Modal: create the secret and set EVOACE_OPENAI_SECRET)."
            )
        if self.backend not in ("qwen", "fake", "openai"):
            raise ValueError(f"Unknown reflector backend {self.backend!r}")

    # -- public -------------------------------------------------------------
    def reflect(self, prompts: list[str], meta: list[dict]) -> list[Optional[dict]]:
        """One call per prompt; returns the parsed JSON (or None) in order."""
        if not prompts:
            return []
        t0 = time.time()
        if self.backend == "openai":
            raw = self._openai_many(prompts)
        else:
            raw = self._qwen_many(prompts)
        elapsed = time.time() - t0
        self.seconds += elapsed
        out = []
        for (text, tin, tout), m in zip(raw, meta):
            parsed = parse_reflection(text)
            self.calls += 1
            self.tokens_in += tin
            self.tokens_out += tout
            cost = 0.0
            if self.backend == "openai":
                cost = (tin * self.cfg.price_in_per_mtok + tout * self.cfg.price_out_per_mtok) / 1e6
                self.cost_usd += cost
            if parsed is None:
                self.failures += 1
            self._log({
                **m,
                "backend": self.backend,
                "tokens_in": tin,
                "tokens_out": tout,
                "cost_usd": round(cost, 6),
                "batch_seconds": round(elapsed, 3),
                "parsed": parsed is not None,
                "new_strategy": parsed.get("new_strategy") if parsed else None,
                "error_type": parsed.get("error_type") if parsed else None,
                "raw_head": None if parsed else text[:300],
            })
            out.append(parsed)
        return out

    def stats(self) -> dict:
        return {
            "backend": self.backend,
            "calls": self.calls,
            "parse_failures": self.failures,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 4),
            "seconds": round(self.seconds, 2),
        }

    # -- internals ------------------------------------------------------------
    def _log(self, rec: dict) -> None:
        if not self.log_path:
            return
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _qwen_many(self, prompts: list[str]) -> list[tuple[str, int, int]]:
        formatted = [
            self.model.format_prompt(system_message=SYSTEM_INNER_REFLECT, user_message=p, enable_thinking=False)
            for p in prompts
        ]
        return self.model.generate_texts(
            formatted,
            max_new_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            guided_json=InnerReflectionSchema.model_json_schema(),
        )

    def _openai_one(self, prompt: str) -> tuple[str, int, int]:
        body = json.dumps({
            "model": self.cfg.api_model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_INNER_REFLECT},
                {"role": "user", "content": prompt},
            ],
        }).encode("utf-8")
        url = self.cfg.api_base.rstrip("/") + "/chat/completions"
        key = os.environ.get(self.cfg.api_key_env, "")
        delay = 2.0
        for attempt in range(5):
            req = urllib.request.Request(url, data=body, method="POST", headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            })
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                usage = data.get("usage") or {}
                return (
                    data["choices"][0]["message"]["content"] or "",
                    int(usage.get("prompt_tokens", 0)),
                    int(usage.get("completion_tokens", 0)),
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                status = getattr(exc, "code", None)
                logger.warning("Reflector API call failed (attempt %d/5, status=%s): %s", attempt + 1, status, type(exc).__name__)
                if status in (400, 401, 403, 404):
                    break
                time.sleep(delay)
                delay *= 2
        return "", 0, 0

    def _openai_many(self, prompts: list[str]) -> list[tuple[str, int, int]]:
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as pool:
            return list(pool.map(self._openai_one, prompts))


# ---------------------------------------------------------------------------
# Counterfactual retrieval
# ---------------------------------------------------------------------------

def find_counterfactuals(item: Item, solved: list[Item], embedder, k: int = 3) -> list[tuple[str, str]]:
    """
    Past correctly-solved training cases similar to `item` (within +-1 step):
    0.40 * (cos + 1) / 2 + 0.30 * step similarity + 0.30 * Jaccard(op sets).
    """
    pool = [s for s in solved if s.qid != item.qid and abs(s.n_steps - item.n_steps) <= 1]
    if not pool:
        return []
    if embedder is not None:
        qv = embedder.encode([item.question])[0]
        mat = embedder.encode([s.question for s in pool])
        cos = mat @ qv
    else:
        cos = np.zeros(len(pool))
    target_ops = set(op_sequence(item.gold_program))
    scored = []
    for s, c in zip(pool, cos):
        ops = set(op_sequence(s.gold_program))
        jac = len(ops & target_ops) / len(ops | target_ops) if ops | target_ops else 0.0
        score = 0.40 * (float(c) + 1) / 2 + 0.30 * max(0.0, 1 - abs(s.n_steps - item.n_steps) / 3) + 0.30 * jac
        scored.append((score, s))
    scored.sort(key=lambda x: (-x[0], x[1].qid))
    return [(s.question, s.gold_program) for _, s in scored[:k]]
