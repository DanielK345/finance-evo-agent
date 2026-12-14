"""
strategy/helpers.py - Helper functions for strategies.
"""
import uuid

from .models import (
    CoTFormat,
    FewShotExample,
    RetrievalConfig,
    Strategy,
    StrategyMetadata,
)


def make_seed_strategy() -> Strategy:
    """
    Build the iteration-0 baseline strategy: a CoT-enabled program generation prompt.
    """
    template = (
        "Bạn là một chuyên gia phân tích tài chính. Nhiệm vụ của bạn là đọc một đoạn văn bản và trả lời câu hỏi bằng cách tạo ra một chương trình toán học ngắn gọn."
    )
    ex1 = FewShotExample(
        passage="Báo cáo tài chính cho thấy tổng tài sản của công ty là 10.000 tỷ đồng và tổng nợ phải trả là 4.000 tỷ đồng.",
        question="Tính vốn chủ sở hữu của công ty.",
        answer="subtract(10000, 4000)",
        reasoning="<think>\n**1. Identify Key Numbers:** Tổng tài sản: 10.000 tỷ. Tổng nợ phải trả: 4.000 tỷ.\n**2. Formulate Plan:** Vốn chủ sở hữu = Tổng tài sản - Tổng nợ phải trả.\n**3. Construct Program:** subtract(10000, 4000).\n</think>\n{\n  \"Reasoning\": \"Lấy tổng tài sản trừ đi tổng nợ phải trả để tính vốn chủ sở hữu.\",\n  \"Program syntax\": \"subtract(10000, 4000)\",\n  \"Numerical result\": \"6000\"\n}",
    )
    ex2 = FewShotExample(
        passage="Năm 2021, doanh thu của công ty là 500 tỷ đồng. Năm 2022, doanh thu tăng lên 550 tỷ đồng. Trong một giai đoạn khác, từ quý 1 đến quý 2 năm 2023, doanh thu tăng từ 120 tỷ lên 132 tỷ.",
        question="Tính tốc độ tăng trưởng doanh thu trung bình cho hai giai đoạn được đề cập.",
        answer="divide(550, 500), subtract(#0, 1), divide(132, 120), subtract(#2, 1), add(#1, #3), divide(#4, 2)",
        reasoning="<think>\n**1. Identify Key Numbers:** Giai đoạn 1: Doanh thu gốc 500, doanh thu cuối 550. Giai đoạn 2: Doanh thu gốc 120, doanh thu cuối 132.\n**2. Formulate Plan:** a. Tính tăng trưởng GĐ1 ((cuối/gốc) - 1). b. Tính tăng trưởng GĐ2. c. Cộng hai kết quả lại và chia cho 2 để lấy trung bình.\n**3. Construct Program:** divide(550, 500), subtract(#0, 1), divide(132, 120), subtract(#2, 1), add(#1, #3), divide(#4, 2).\n</think>\n{\n  \"Reasoning\": \"Tính tốc độ tăng trưởng cho từng giai đoạn riêng biệt, sau đó lấy trung bình cộng của hai tốc độ đó.\",\n  \"Program syntax\": \"divide(550, 500), subtract(#0, 1), divide(132, 120), subtract(#2, 1), add(#1, #3), divide(#4, 2)\",\n  \"Numerical result\": \"0.1\"\n}",
    )
    ex3 = FewShotExample(
        passage="Bảng tóm tắt kết quả kinh doanh:\n| | 2020 | 2021 | 2022 |\n|---|---|---|---|\n| Doanh thu | 1,155 | 1,234 | 1,567 |\n| Lợi nhuận | 155 | 182 | 210 |",
        question="Tổng lợi nhuận từ năm 2020 đến 2022 là bao nhiêu?",
        answer="table_sum(Lợi nhuận, none)",
        reasoning="<think>\n**1. Identify Key Numbers:** Câu hỏi yêu cầu tính tổng trên hàng 'Lợi nhuận' của bảng.\n**2. Formulate Plan:** Sử dụng hàm table_sum để tính tổng tất cả các giá trị số trên hàng đó, không có điều kiện lọc.\n**3. Construct Program:** table_sum(Lợi nhuận, none).\n</think>\n{\n  \"Reasoning\": \"Sử dụng hàm table_sum để tính tổng cột Lợi nhuận.\",\n  \"Program syntax\": \"table_sum(Lợi nhuận, none)\",\n  \"Numerical result\": \"547\"\n}",
    )
    ex4 = FewShotExample(
        passage="Chi phí của công ty:\n| Chi tiết | 2021 | 2022 |\n|---|---|---|\n| Chi phí bán hàng | 200 | 250 |\n|   - Chi phí quảng cáo | 80 | 100 |",
        question="Tính tổng chi phí quảng cáo trong hai năm 2021 và 2022.",
        answer="table_sum(  - Chi phí quảng cáo, none)",
        reasoning="<think>\n**1. Identify Key Numbers:** Câu hỏi yêu cầu tính tổng trên hàng '  - Chi phí quảng cáo'. Cần chú ý khoảng trắng ở đầu để khớp chính xác.\n**2. Formulate Plan:** Sử dụng hàm table_sum trên hàng này để tính tổng.\n**3. Construct Program:** table_sum(  - Chi phí quảng cáo, none).\n</think>\n{\n  \"Reasoning\": \"Sử dụng hàm table_sum để tính tổng trên hàng con 'Chi phí quảng cáo', bao gồm cả khoảng trắng đầu dòng để khớp chính xác.\",\n  \"Program syntax\": \"table_sum(  - Chi phí quảng cáo, none)\",\n  \"Numerical result\": \"180\"\n}",
    )
    ex5 = FewShotExample(
        passage="Báo cáo tài chính của công ty PVT:\n| (Tỷ đồng) | FY 2018 | FY 2019 |\n|---|---|---|\n| Doanh thu | 7523 | 7758 |\n| Lợi nhuận | 780 | 821 |",
        question="Doanh thu của PVT trong năm 2019 tăng trưởng so với năm 2018 là bao nhiêu phần trăm?",
        answer="subtract(7758, 7523), divide(#0, 7523)",
        reasoning="<think>\n**1. Identify Key Numbers:** Doanh thu 'FY 2019' (kỳ hiện tại): 7758. Doanh thu 'FY 2018' (kỳ gốc): 7523.\n**2. Formulate Plan:** Tốc độ tăng trưởng = (hiện tại - gốc) / gốc. Đầu tiên, trừ giá trị gốc khỏi giá trị hiện tại. Sau đó, chia kết quả cho giá trị gốc (7523).\n**3. Construct Program:** subtract(7758, 7523), divide(#0, 7523).\n</think>\n{\n  \"Reasoning\": \"Trích xuất trực tiếp doanh thu 2019 và 2018 từ bảng, sau đó tính tốc độ tăng trưởng bằng cách chia cho giá trị gốc của năm 2018.\",\n  \"Program syntax\": \"subtract(7758, 7523), divide(#0, 7523)\",\n  \"Numerical result\": \"0.03123\"\n}",
    )
    return Strategy(
        id=str(uuid.uuid4()),
        prompt_template=template,
        cot_format=CoTFormat.STEPBYSTEP,
        few_shot_examples=[ex1, ex2, ex3, ex4, ex5],
        retrieval_config=RetrievalConfig(enabled=False),
        metadata=StrategyMetadata(iteration=0),
    )


# ---------------------------------------------------------------------------
# ACE-style scaffold ported to Vietnamese (EVOAGENT_ACE_COMBINED.md, 4.4 / 4.7 C5)
# ---------------------------------------------------------------------------
# ACE's system prompt (7 rules, 5 patterns, worked examples) rewritten for this
# dataset's conventions: answers are decimal ratios, constants are plain
# literals (no const_*), there is no greater/exp, growth is written either as
# subtract(new, old), divide(#0, old) or divide(new, old), subtract(#0, 1), and
# ranges are table_max, table_min, subtract(#0, #1).

ACE_VI_INSTRUCTION = """\
Bạn là chuyên gia phân tích tài chính. Đọc bối cảnh (văn bản và bảng của một trang báo cáo) rồi viết một chương trình DSL để trả lời câu hỏi. Bộ thực thi sẽ tự tính toán; bạn KHÔNG tự làm phép tính.

=== QUY TẮC BẮT BUỘC ===
1. KẾT QUẢ LUÔN LÀ SỐ THẬP PHÂN, KHÔNG PHẢI PHẦN TRĂM. "X chiếm bao nhiêu phần trăm của Y" -> divide(X, Y) cho ra 0.41, KHÔNG phải 41. Không bao giờ nhân thêm 100.
2. THỨ TỰ PHÉP TRỪ: subtract(a, b) = a - b. "Thay đổi từ năm Y1 đến năm Y2" -> subtract(giá_trị_Y2, giá_trị_Y1), kể cả khi kết quả âm. Không đảo thứ tự để tránh số âm.
3. TĂNG TRƯỞNG: mẫu số luôn là giá trị kỳ gốc (kỳ cũ hơn): subtract(mới, cũ), divide(#0, cũ).
4. ĐỔI ĐƠN VỊ chỉ khi câu hỏi yêu cầu đơn vị khác với số liệu (ví dụ số liệu là triệu đồng, câu hỏi hỏi tỷ đồng -> divide(x, 1000)). Nếu đã cùng đơn vị thì không đổi.
5. HÀM BẢNG: table_max / table_min / table_sum / table_average nhận NHÃN HÀNG (cột đầu tiên), không nhận năm, và chỉ dùng khi cần tính trên CẢ hàng. Cần một ô cụ thể thì chép thẳng con số đó.
6. KHOẢNG BIẾN ĐỘNG (chênh lệch giữa cao nhất và thấp nhất của một hàng): table_max(hàng, none), table_min(hàng, none), subtract(#0, #1).
7. ÍT BƯỚC NHẤT và PHẲNG: không thêm bước thừa, không lồng hàm. Hằng số viết trực tiếp (1, 2, 3, 100, 1000), không dùng const_.

=== MẪU NHIỀU BƯỚC ===
A. Tăng trưởng: subtract(mới, cũ), divide(#0, cũ)   (tương đương: divide(mới, cũ), subtract(#0, 1))
B. Trung bình của N giá trị: add(a, b), add(#0, c), divide(#1, 3)
C. Tỷ trọng của một phần trong tổng chưa có sẵn: add(a, b), add(#0, c), divide(a, #1)
D. Chênh lệch hai tốc độ tăng trưởng: subtract(a_mới, a_cũ), divide(#0, a_cũ), subtract(b_mới, b_cũ), divide(#2, b_cũ), subtract(#1, #3)
E. Giá trị sau khi tăng x%: multiply(giá_trị, 1.0x)"""

_ACE_VI_EXAMPLES = [
    ("Doanh thu năm 2018 là 450 tỷ đồng, năm 2019 là 500 tỷ đồng.",
     "Doanh thu năm 2019 tăng trưởng bao nhiêu phần trăm so với năm 2018?",
     "subtract(500, 450), divide(#0, 450)"),
    ("Tổng doanh thu đạt 2217.6 tỷ đồng, trong đó mảng bán lẻ đạt 911.3 tỷ đồng.",
     "Mảng bán lẻ chiếm bao nhiêu phần trăm tổng doanh thu?",
     "divide(911.3, 2217.6)"),
    ("Chi phí lãi vay các năm 2019, 2020, 2021 lần lượt là 120, 135 và 142 tỷ đồng.",
     "Tổng chi phí lãi vay trong ba năm là bao nhiêu?",
     "add(120, 135), add(#0, 142)"),
    ("Biên lợi nhuận ròng các năm 2019-2021 lần lượt là 29, 24 và 21 (đơn vị: %).",
     "Biên lợi nhuận ròng trung bình giai đoạn 2019-2021 là bao nhiêu?",
     "add(29, 24), add(#0, 21), divide(#1, 3)"),
    ("Bảng:\n | 2019 | 2020 | 2021\nLãi ròng | 25 | 81 | 78",
     "Lãi ròng cao nhất trong giai đoạn 2019-2021 là bao nhiêu?",
     "table_max(Lãi ròng, none)"),
    ("Bảng:\n | 2019 | 2020 | 2021\nBiên lợi nhuận gộp | 0.21 | 0.25 | 0.19",
     "Khoảng biến động của biên lợi nhuận gộp trong giai đoạn này là bao nhiêu?",
     "table_max(Biên lợi nhuận gộp, none), table_min(Biên lợi nhuận gộp, none), subtract(#0, #1)"),
    ("Lợi nhuận hoạt động năm 2020 là 12207 tỷ đồng, năm 2021 là 17005 tỷ đồng.",
     "Lợi nhuận hoạt động thay đổi bao nhiêu từ năm 2020 đến năm 2021?",
     "subtract(17005, 12207)"),
    ("Doanh thu năm 2020 đạt 11228 tỷ đồng; công ty dự kiến tăng 3% trong năm 2021.",
     "Doanh thu dự phóng năm 2021 là bao nhiêu?",
     "multiply(11228, 1.03)"),
]


def make_ace_scaffold_vi(cot_format: CoTFormat = CoTFormat.NONE) -> Strategy:
    """
    ACE-style scaffold in Vietnamese (control (b) in rollout step 2, and the
    default frozen scaffold for variant B).

    Direct output (one PROGRAM: line) by default: the inner loop generates many
    times per step, and direct output costs a fraction of CoT.
    """
    examples = [FewShotExample(passage=p, question=q, answer=a) for p, q, a in _ACE_VI_EXAMPLES]
    return Strategy(
        id=str(uuid.uuid4()),
        prompt_template=ACE_VI_INSTRUCTION,
        cot_format=cot_format,
        few_shot_examples=examples,
        retrieval_config=RetrievalConfig(enabled=True),
        metadata=StrategyMetadata(iteration=0, extra={"scaffold": "ace_vi"}),
    )


def make_vinumqa_scaffold_vi() -> Strategy:
    """
    ViNumQA's engineered prompt as a scaffold (src/executor/prompt_vinumqa.py).

    The template is the WHOLE system prompt (layout "vinumqa"): no repo DSL block,
    its own two examples, and ViNumQA's user message. Use it with
    generation.reasoning brief or think and data.context_style vinumqa.
    """
    from src.executor.prompt_vinumqa import VINUMQA_SYSTEM_PROMPT

    return Strategy(
        id=str(uuid.uuid4()),
        prompt_template=VINUMQA_SYSTEM_PROMPT,
        cot_format=CoTFormat.NONE,
        few_shot_examples=[],
        retrieval_config=RetrievalConfig(enabled=True),
        metadata=StrategyMetadata(iteration=0, extra={"scaffold": "vinumqa_vi", "layout": "vinumqa"}),
    )
