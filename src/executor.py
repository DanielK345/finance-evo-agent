"""
executor.py — Evaluate a Strategy on a dataset split.

The executor translates a Strategy into per-example prompts, runs batched
inference with QwenInference, collects predicted vs. gold answers, and returns
an EvalResult with accuracy broken down by question type (if available).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from datasets import Dataset
from tqdm import tqdm
from pathlib import Path
import json

from src.model import QwenInference, extract_answer
from src.strategy import CoTFormat, FewShotExample, Strategy

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------


@dataclass
class QuestionResult:
    """Per-question prediction record stored for the reflector."""

    question_id: str           # Row index as string (or dataset-provided id)
    passage: str
    question: str

    gold_answer: str           # Gold math program (e.g. "subtract(100, 50)")
    predicted_answer: Optional[str]  # None if extraction failed
    is_correct: bool
    raw_output: str
    question_type: str = "unknown"  # Heuristic category (addition, division, etc.)
    input_tokens: int = 0
    output_tokens: int = 0
    gold_val: Optional[float] = None
    predicted_val: Optional[float] = None


@dataclass
class EvalResult:
    """Aggregate evaluation results for one strategy on one dataset split."""

    strategy_id: str
    split: str
    num_examples: int
    num_correct: int
    accuracy: float
    accuracy_by_type: dict[str, float] = field(default_factory=dict)
    count_by_type: dict[str, int] = field(default_factory=dict)
    per_question: list[QuestionResult] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "strategy_id": self.strategy_id,
            "split": self.split,
            "num_examples": self.num_examples,
            "num_correct": self.num_correct,
            "accuracy": self.accuracy,
            "accuracy_by_type": self.accuracy_by_type,
            "count_by_type": self.count_by_type,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "elapsed_seconds": self.elapsed_seconds,
        }

    def failures(self, top_k: int = 10) -> list[QuestionResult]:
        """Return up to top_k incorrect predictions."""
        return [r for r in self.per_question if not r.is_correct][:top_k]


# ------------------------------------------------------------------
# Token Budget Vault
# ------------------------------------------------------------------

@dataclass
class TokenBudget:
    """Running totals for token usage across the full run."""

    qwen_input: int = 0
    qwen_output: int = 0
    meta_total: int = 0

    def add_eval(self, result: EvalResult) -> None:
        """
        TODO: Implement this method to accumulate token usage from an EvalResult
        into qwen_input and qwen_output.
        """
        self.qwen_input += result.total_input_tokens
        self.qwen_output += result.total_output_tokens

    def add_meta(self, tokens: int) -> None:
        """
        TODO: Implement this method to accumulate meta-agent token usage (reflect/propose).
        """
        self.meta_total += tokens

    @property
    def qwen_total(self) -> int:
        """
        TODO: Return the sum of qwen_input and qwen_output tokens.
        """
        return self.qwen_input + self.qwen_output

    def summary(self) -> str:
        return (
            f"Token usage — Qwen: {self.qwen_total:,} (in={self.qwen_input:,}, "
            f"out={self.qwen_output:,}) | Meta-agent: {self.meta_total:,}"
        )


# ------------------------------------------------------------------
# Prediction cache (per-example)
# ------------------------------------------------------------------


class PredictionCache:
    """Simple on-disk cache for per-strategy, per-question prediction records.

    Stores a JSON mapping {"<strategy_id>::<question_id>": {...}} in a single
    JSON file. Designed for local experiments to avoid re-running unchanged
    strategy/example pairs.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def _key(self, strategy_id: str, question_id: str) -> str:
        return f"{strategy_id}::{question_id}"

    def get(self, strategy_id: str, question_id: str) -> dict | None:
        return self._data.get(self._key(strategy_id, question_id))

    def set(self, strategy_id: str, question_id: str, record: dict) -> None:
        self._data[self._key(strategy_id, question_id)] = record
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            # Fail silently on write errors; caching is an optimization.
            pass



# ------------------------------------------------------------------
# Question-type heuristics
# ------------------------------------------------------------------

def normalize_program(prog: Optional[str]) -> str:
    """Normalize program string by stripping all whitespace and lowercasing."""
    if not prog:
        return ""
    return "".join(prog.split()).lower()


def classify_question_type(program: str) -> str:
    """
    Assign a question type based on the operations in the program.

    Returns one of: addition, subtraction, multiplication, division, table_op, or "other".
    """
    if not program:
        return "other"
    p_lower = program.lower()
    if "add" in p_lower:
        return "addition"
    elif "subtract" in p_lower:
        return "subtraction"
    elif "multiply" in p_lower:
        return "multiplication"
    elif "divide" in p_lower:
        return "division"
    elif "table_" in p_lower:
        return "table_op"
    return "other"


# ------------------------------------------------------------------
# Prompt construction
# ------------------------------------------------------------------

_COT_INSTRUCTIONS: dict[CoTFormat, str] = {
    CoTFormat.NONE: "",
    CoTFormat.STEPBYSTEP: (
        "Hãy suy nghĩ từng bước trước khi đưa ra đáp án. "
        "Cuối cùng, viết chương trình dưới dạng 'Chương trình: <program>'."
    ),
    CoTFormat.CHAIN: (
        "Hãy lập luận theo chuỗi suy nghĩ (chain-of-thought) để giải thích cách giải. "
        "Kết thúc bằng 'Chương trình: <program>'."
    ),
}

_SYSTEM_MESSAGE = (
    "Bạn là một trợ lý AI chuyên phân tích tài chính tiếng Việt. "
    "Nhiệm vụ của bạn là viết chương trình dạng các hàm toán học để trả lời câu hỏi dựa trên văn bản và bảng số liệu được cung cấp."
)

_DSL_BLOCK = """QUY TẮC VIẾT CHƯƠNG TRÌNH:
1. ĐỌC KỸ CÂU HỎI để xác định các số liệu cần thiết. Chú ý kỹ đến ngữ cảnh (năm, đơn vị, đối tượng) của từng con số trong văn bản/bảng để trích xuất cho chính xác.
2. Sau khi đã có đủ số liệu, chọn phép toán phù hợp và xây dựng chương trình DSL.
3. Mỗi bước là một hàm riêng biệt, phân cách bằng dấu phẩy.
4. KHÔNG lồng hàm vào nhau (không dùng divide(table_average(...), ...)).
5. Dùng #0, #1, #2... để tham chiếu kết quả của bước trước (bắt đầu từ #0).
6. Tên cột/hàng trong table_xxx KHÔNG dùng dấu ngoặc kép.
7. table_xxx chỉ nhận đúng 2 tham số: (tên_hàng, none).
8. Số âm viết trực tiếp: add(-167.4, -53.3) — không dùng ngoặc thêm.
9. CỰC KỲ QUAN TRỌNG VỀ TỶ LỆ PHẦN TRĂM: Kết quả đầu ra của chương trình PHẢI luôn ở dạng tỷ lệ thập phân (ví dụ: 0.05 thay vì 5%, hay 0.03124 thay vì 3.124%). Tuyệt đối KHÔNG nhân thêm 100 ở bước cuối cùng của chương trình (KHÔNG dùng multiply(#X, 100) cho các câu hỏi tính phần trăm).
10. CỰC KỲ QUAN TRỌNG: Nếu cần một giá trị cụ thể từ bảng (ví dụ: doanh thu năm 2022), KHÔNG dùng hàm table_xxx. Hãy tự đọc bảng và viết TRỰC TIẾP con số đó vào hàm toán học.
11. CỰC KỲ QUAN TRỌNG: Nếu câu hỏi yêu cầu tính chênh lệch hoặc so sánh đơn thuần mà không có từ 'phần trăm' hoặc '%', chỉ sử dụng duy nhất phép trừ (subtract) — KHÔNG tự động thêm bước chia (divide) để tính tỷ lệ.

Ví dụ đúng:
  subtract(108.50, 100), divide(#0, 100) (Trích xuất trực tiếp số 108.50 và 100 từ văn bản/bảng)
  table_max(Lãi ròng, none), table_min(Lãi ròng, none), subtract(#0, #1) (Tính max/min trên toàn bộ hàng)
  divide(115.18, 100), divide(113.68, 100), subtract(#0, 1), subtract(#1, 1), add(#2, #3), divide(#4, 2)
"""


def build_few_shot_block(examples: list[FewShotExample]) -> str:
    """
    Format a list of few-shot examples into a single string block.
    """
    if not examples:
        return ""

    parts = ["Dưới đây là một số ví dụ mẫu:\n"]
    for idx, ex in enumerate(examples, start=1):
        is_full_cot = ex.reasoning and "</think>" in ex.reasoning
        if is_full_cot:
            parts.append(
                f"Ví dụ {idx}:\n"
                f"Đoạn văn: {ex.passage}\n"
                f"Câu hỏi: {ex.question}\n"
                f"Câu trả lời:\n{ex.reasoning}\n"
            )
        else:
            reasoning_part = f"\nGiải thích: {ex.reasoning}" if ex.reasoning else ""
            parts.append(
                f"Ví dụ {idx}:\n"
                f"Đoạn văn: {ex.passage}\n"
                f"Câu hỏi: {ex.question}\n"
                f"Chương trình: {ex.answer}{reasoning_part}\n"
            )
    parts.append("---\nBây giờ hãy giải câu hỏi dưới đây:\n")
    return "\n".join(parts)


def build_prompt(
    strategy: Strategy,
    passage: str,
    question: str,
) -> str:
    """
    Construct the user-facing portion of the prompt for one example.
    """
    few_shot_block = build_few_shot_block(strategy.few_shot_examples)

    # Check if this is a legacy template containing placeholders
    if "{passage}" in strategy.prompt_template:
        try:
            user_message = strategy.prompt_template.format(
                passage=passage,
                question=question,
                few_shot_block=few_shot_block,
                cot_instruction="",
            )
        except KeyError as exc:
            raise ValueError(
                f"Strategy {strategy.id} prompt_template references unknown key {exc}. "
                "Valid keys: passage, question, few_shot_block, cot_instruction."
            ) from exc
    else:
        # Structured scaffolding: General phrasing -> few-shot -> passage -> question
        parts = []
        if strategy.prompt_template:
            parts.append(strategy.prompt_template.strip())
        if few_shot_block:
            parts.append(few_shot_block.strip())
        
        parts.append(f"Bối cảnh:\n{passage}")
        parts.append(f"Câu hỏi: {question}")
        user_message = "\n\n".join(parts)

    # Inject DSL rules unconditionally
    user_message = f"{user_message.strip()}\n\n{_DSL_BLOCK}"
    
    # Inject CoT and output format anchor
    if strategy.cot_format != CoTFormat.NONE:
        user_message = (
            f"{user_message}\n"
            f"Quy tắc đầu ra cho mô hình lập luận (CoT):\n"
            f"1. Hãy trình bày quá trình lập luận và suy nghĩ thật ngắn gọn bên trong cặp thẻ <think>...</think> (tối đa 200 từ, tập trung hoàn toàn vào công thức toán học và các bước tính toán, KHÔNG viết dông dài hay lặp lại câu hỏi).\n"
            f"2. Ngay sau thẻ đóng </think>, hãy trả về một khối JSON duy nhất chứa câu trả lời với cấu trúc và 3 khóa chính xác như sau (KHÔNG thêm bất kỳ văn bản nào bên ngoài khối JSON này):\n"
            f"{{\n"
            f"  \"Reasoning\": \"Giải thích ngắn gọn bằng tiếng Việt (tối đa 2-3 câu) về cách tính toán\",\n"
            f"  \"Program syntax\": \"Chương trình toán học dạng phẳng viết theo DSL (ví dụ: subtract(7.758, 7.523), divide(#0, 7.523))\",\n"
            f"  \"Numerical result\": \"Kết quả số học tính toán cuối cùng ở dạng số hoặc tỷ lệ thập phân (ví dụ: 0.03124)\"\n"
            f"}}\n"
            f"3. Trường \"Program syntax\" phải chứa đúng chương trình DSL, KHÔNG dùng markdown, dấu ngoặc kép, hoặc giải thích bổ sung.\n"
            f"Chú ý: KHÔNG đặt khối JSON bên trong bất kỳ thẻ block code markdown nào khác, chỉ trả về khối JSON trần ngay sau </think>."
        )
    else:
        user_message = (
            f"{user_message}\n"
            f"Chỉ trả về một dòng duy nhất bắt đầu bằng PROGRAM: theo đúng cú pháp DSL. "
            f"KHÔNG thêm giải thích, bình luận, thẻ code markdown, hay bất kỳ văn bản nào khác. "
            f"Nếu bạn không thể tạo ra chương trình DSL hợp lệ, hãy trả về EXACTLY: PROGRAM: invalid\n"
            f"Ví dụ: PROGRAM: subtract(108.50, 100), divide(#0, 100)"
        )

    return user_message


# ------------------------------------------------------------------
# Main evaluation function
# ------------------------------------------------------------------

def evaluate(
    strategy: Strategy,
    split: str,
    dataset: Dataset,
    model: QwenInference,
    cache: PredictionCache | None = None,
) -> EvalResult:
    """
    Evaluate a strategy on a HuggingFace Dataset split.

    TODO: Implement this function.
    Steps:
      1. Parse each row in dataset (using _parse_row) to get context/questions.
      2. Call build_prompt() to build prompts, and format them using model.format_prompt().
      3. Run batched inference using model.generate_batch(prompts, cot_format=...).
      4. Compare each prediction to gold program:
         - Evaluate parsed program using evaluate_program(predicted_ans, table).
         - Floating-point accuracy: compare program execution values (abs diff <= 1e-4).
         - Fallback: check normalized exact program string matches.
      5. Aggregate counts: total_correct, total input/output tokens, accuracy, 
         accuracy by question type, count by type.
      6. Return EvalResult.
    """
    from src.evaluator import evaluate_program

    logger.info("Evaluating strategy %s on %s split.", strategy.id[:8], split)
    start_time = time.time()

    eval_items: list[tuple[str, str, str, str, str, list[list[str]], str]] = []
    prompts: list[str] = []
    enable_thinking = strategy.cot_format != CoTFormat.NONE

    # Parse rows and build prompts (we keep eval_items in order so results
    # can be rehydrated from cache in the original order).
    for idx, row in enumerate(tqdm(dataset, desc=f"Building {split} prompts")):
        question_id = str(row.get("id", idx))
        for passage, question, gold, q_type, table, exe_ans in _parse_row(row, idx):
            user_message = build_prompt(strategy, passage, question)
            prompt = model.format_prompt(
                system_message=_SYSTEM_MESSAGE,
                user_message=user_message,
                enable_thinking=enable_thinking,
            )
            prompts.append(prompt)
            eval_items.append((question_id, passage, question, gold, q_type, table, exe_ans))

    # Run batched inference for all prompts (we will merge with cache entries below).
    generations = model.generate_batch(prompts, cot_format=enable_thinking) if prompts else []

    per_question: list[QuestionResult] = []
    total_correct = 0
    total_input_tokens = 0
    total_output_tokens = 0
    correct_by_type: dict[str, int] = {}
    count_by_type: dict[str, int] = {}

    # Build cache lookup for this strategy
    cached_map: dict[str, dict] = {}
    if cache is not None:
        for item in eval_items:
            qid = item[0]
            cached = cache.get(strategy.id, qid)
            if cached is not None:
                cached_map[qid] = cached

    gen_iter = iter(generations)
    for i, item in enumerate(eval_items):
        question_id, passage, question, gold, q_type, table, exe_ans = item

        if question_id in cached_map:
            c = cached_map[question_id]
            total_input_tokens += c.get("input_tokens", 0)
            total_output_tokens += c.get("output_tokens", 0)
            count_by_type[q_type] = count_by_type.get(q_type, 0) + 1
            if c.get("is_correct"):
                total_correct += 1
                correct_by_type[q_type] = correct_by_type.get(q_type, 0) + 1

            per_question.append(
                QuestionResult(
                    question_id=c.get("question_id", question_id),
                    passage=c.get("passage", passage),
                    question=c.get("question", question),
                    gold_answer=c.get("gold_answer", gold),
                    predicted_answer=c.get("predicted_answer"),
                    is_correct=c.get("is_correct", False),
                    raw_output=c.get("raw_output", ""),
                    question_type=q_type,
                    input_tokens=c.get("input_tokens", 0),
                    output_tokens=c.get("output_tokens", 0),
                    gold_val=c.get("gold_val"),
                    predicted_val=c.get("predicted_val"),
                )
            )
            continue

        # Not cached: consume a generation and evaluate it
        generation = next(gen_iter)
        predicted = generation.predicted_answer or extract_answer(generation.raw_output)

        if predicted:
            predicted = model.repair_program(predicted)

        total_input_tokens += generation.input_tokens
        total_output_tokens += generation.output_tokens
        count_by_type[q_type] = count_by_type.get(q_type, 0) + 1

        gold_val: Optional[float] = None
        predicted_val: Optional[float] = None

        if exe_ans not in (None, ""):
            try:
                gold_val = float(str(exe_ans).replace(",", ""))
            except (TypeError, ValueError):
                gold_val = None

        if gold_val is None:
            try:
                gold_val = evaluate_program(gold, table)
            except Exception:
                gold_val = None

        if predicted:
            try:
                predicted_val = evaluate_program(predicted, table)
            except Exception:
                predicted_val = None

        is_correct = False
        if predicted_val is not None and gold_val is not None:
            is_correct = abs(predicted_val - gold_val) <= 1e-4

        if not is_correct and predicted:
            is_correct = normalize_program(predicted) == normalize_program(gold)

        if is_correct:
            total_correct += 1
            correct_by_type[q_type] = correct_by_type.get(q_type, 0) + 1

        qr = QuestionResult(
            question_id=question_id,
            passage=passage,
            question=question,
            gold_answer=gold,
            predicted_answer=predicted,
            is_correct=is_correct,
            raw_output=generation.raw_output,
            question_type=q_type,
            input_tokens=generation.input_tokens,
            output_tokens=generation.output_tokens,
            gold_val=gold_val,
            predicted_val=predicted_val,
        )

        per_question.append(qr)

        if cache is not None:
            cache.set(strategy.id, question_id, {
                "question_id": qr.question_id,
                "passage": qr.passage,
                "question": qr.question,
                "gold_answer": qr.gold_answer,
                "predicted_answer": qr.predicted_answer,
                "is_correct": qr.is_correct,
                "raw_output": qr.raw_output,
                "input_tokens": qr.input_tokens,
                "output_tokens": qr.output_tokens,
                "gold_val": qr.gold_val,
                "predicted_val": qr.predicted_val,
            })

        if (i + 1) % 20 == 0 and (i + 1) < len(eval_items):
            running_accuracy = total_correct / (i + 1)
            logger.info(
                f"  ... interim accuracy on {split} after {i+1}/{len(eval_items)}: {running_accuracy:.3f}"
            )

    accuracy_by_type = {
        q_type: correct_by_type.get(q_type, 0) / count
        for q_type, count in count_by_type.items()
        if count
    }
    accuracy = total_correct / len(eval_items) if eval_items else 0.0

    return EvalResult(
        strategy_id=strategy.id,
        split=split,
        num_examples=len(eval_items),
        num_correct=total_correct,
        accuracy=accuracy,
        accuracy_by_type=accuracy_by_type,
        count_by_type=count_by_type,
        per_question=per_question,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        elapsed_seconds=time.time() - start_time,
    )


# ------------------------------------------------------------------
# Row parsing helper
# ------------------------------------------------------------------

def _parse_row(row: dict, idx: int) -> list[tuple[str, str, str, str, list[list[str]], str]]:
    """
    Parse a flat dataset row into a single evaluation tuple (passage, question, gold, q_type, table, exe_ans).
    """
    passage = row.get("context") or ""
    question = row.get("question") or ""
    gold = row.get("answer") or ""
    table = row.get("table") or []
    exe_ans = row.get("exe_ans") or ""
    
    # Classify based on the gold program operations
    q_type = classify_question_type(gold)

    # Return as a single question result
    return [(passage, question, gold, q_type, table, exe_ans)]
