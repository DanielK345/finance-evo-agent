"""
strategy/helpers.py - Helper functions for strategies.
"""
import uuid

from .models import (
    CoTFormat,
    FewShotExample,
    RetrievalConfig,
    SolverConfig,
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


def make_rsc_strategy(samples: int = 1) -> Strategy:
    """
    Iteration-0 strategy of the Retrieve-Solve-Check solver. samples=1 (greedy and repair) keeps the
    evolution loop cheap; samples=5 turns on the adaptive vote for the final predictions.
    """
    return Strategy(
        id=str(uuid.uuid4()),
        prompt_template="",                       # nothing added to the measured prompt yet
        cot_format=CoTFormat.NONE,
        few_shot_examples=[],                     # the retrieved train questions take their place
        retrieval_config=RetrievalConfig(enabled=True, top_k=3),
        metadata=StrategyMetadata(iteration=0),
        solver=SolverConfig(kind="rsc", samples=samples),
    )
