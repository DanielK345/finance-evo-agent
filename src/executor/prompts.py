from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.strategy.models import FewShotExample, Strategy

_SYSTEM_MESSAGE = (
    "Bạn là một trợ lý AI chuyên phân tích tài chính tiếng Việt. "
    "Nhiệm vụ của bạn là viết chương trình dạng các hàm toán học để trả lời câu hỏi dựa trên văn bản và bảng số liệu được cung cấp."
)

_DSL_BLOCK = """QUY TẮC VIẾT CHƯƠNG TRÌNH:
1. ƯU TIÊN HÀNG ĐẦU: Trước khi viết chương trình, hãy xác định và liệt kê tất cả các số liệu liên quan đến câu hỏi cùng với ngữ cảnh của chúng (ví dụ: năm, đơn vị, đối tượng). Chỉ sau khi chắc chắn đã có đủ dữ liệu đúng thì mới xây dựng chương trình.
2. ĐỌC KỸ CÂU HỎI để xác định các số liệu cần thiết. Chú ý kỹ đến ngữ cảnh (năm, đơn vị, đối tượng) của từng con số trong văn bản/bảng để trích xuất cho chính xác.
3. Sau khi đã có đủ số liệu, chọn phép toán phù hợp và xây dựng chương trình DSL.
4. Mỗi bước là một hàm riêng biệt, phân cách bằng dấu phẩy.
5. KHÔNG lồng hàm vào nhau (không dùng divide(table_average(...), ...)).
6. Dùng #0, #1, #2... để tham chiếu kết quả của bước trước (bắt đầu từ #0).
7. Tên cột/hàng trong table_xxx KHÔNG dùng dấu ngoặc kép.
8. table_xxx chỉ nhận đúng 2 tham số: (tên_hàng, none).
9. Số âm viết trực tiếp: add(-167.4, -53.3) — không dùng ngoặc thêm.
10. CỰC KỲ QUAN TRỌNG VỀ TỶ LỆ PHẦN TRĂM: Kết quả đầu ra của chương trình PHẢI luôn ở dạng tỷ lệ thập phân (ví dụ: 0.05 thay vì 5%, hay 0.03124 thay vì 3.124%). Tuyệt đối KHÔNG nhân thêm 100 ở bước cuối cùng của chương trình (KHÔNG dùng multiply(#X, 100) cho các câu hỏi tính phần trăm).
11. CỰC KỲ QUAN TRỌNG KHI TÍNH TĂNG TRƯỞNG/TỶ LỆ: Khi tính toán tốc độ tăng trưởng hoặc tỷ lệ thay đổi (ví dụ: (mới - cũ) / cũ), phép chia (divide) PHẢI LUÔN LUÔN sử dụng giá trị GỐC (số liệu của kỳ trước/cũ hơn) làm mẫu số.
12. CỰC KỲ QUAN TRỌNG: Nếu cần một giá trị cụ thể từ bảng (ví dụ: doanh thu năm 2022), KHÔNG dùng hàm table_xxx. Hãy tự đọc bảng và viết TRỰC TIẾP con số đó vào hàm toán học.
13. CỰC KỲ QUAN TRỌNG: Nếu câu hỏi yêu cầu tính chênh lệch hoặc so sánh đơn thuần mà không có từ 'phần trăm' hoặc '%', chỉ sử dụng duy nhất phép trừ (subtract) — KHÔNG tự động thêm bước chia (divide) để tính tỷ lệ.

Ví dụ đúng:
  subtract(108.50, 100), divide(#0, 100) (Trích xuất trực tiếp số 108.50 và 100 từ văn bản/bảng)
  table_max(Lãi ròng, none), table_min(Lãi ròng, none), subtract(#0, #1) (Tính max/min trên toàn bộ hàng)
  divide(115.18, 100), divide(113.68, 100), subtract(#0, 1), subtract(#1, 1), add(#2, #3), divide(#4, 2)
"""


def build_few_shot_block(examples: list["FewShotExample"]) -> str:
    """Format a list of few-shot examples into a single string block."""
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


def build_prompt(strategy: "Strategy", passage: str, question: str) -> str:
    """Construct the user-facing prompt for one example."""
    few_shot_block = build_few_shot_block(strategy.few_shot_examples)

    parts = [strategy.prompt_template.strip(), _DSL_BLOCK]
    if few_shot_block:
        parts.append(few_shot_block)

    parts.append(f"Bối cảnh:\n{passage}\n\nCâu hỏi: {question}")
    user_message = "\n\n".join(parts)

    if strategy.cot_format != "none":
        user_message += (
            "\n\nQuy tắc đầu ra cho mô hình lập luận (CoT):\n"
            "1. Hãy trình bày quá trình lập luận và suy nghĩ thật ngắn gọn bên trong cặp thẻ <think>...</think> (tập trung hoàn toàn vào công thức toán học và các bước tính toán, KHÔNG viết dông dài hay lặp lại câu hỏi).\n"
            "2. Ngay sau thẻ đóng </think>, hãy trả về một khối JSON duy nhất chứa câu trả lời với cấu trúc và 3 khóa chính xác như sau (KHÔNG thêm bất kỳ văn bản nào bên ngoài khối JSON này):\n"
            "{\n"
            '  "Reasoning": "Giải thích ngắn gọn bằng tiếng Việt (tối đa 2-3 câu) về cách tính toán",\n'
            '  "Program syntax": "Chương trình toán học dạng phẳng viết theo DSL (ví dụ: subtract(7.758, 7.523), divide(#0, 7.523))",\n'
            '  "Numerical result": "Kết quả số học tính toán cuối cùng ở dạng số hoặc tỷ lệ thập phân (ví dụ: 0.03124)"\n'
            "}\n"
            '3. Trường "Program syntax" phải chứa đúng chương trình DSL, KHÔNG dùng markdown, dấu ngoặc kép, hoặc giải thích bổ sung.\n'
            "Chú ý: KHÔNG đặt khối JSON bên trong bất kỳ thẻ block code markdown nào khác, chỉ trả về khối JSON trần ngay sau </think>."
        )
    else:
        user_message += (
            "\n\nChỉ trả về một dòng duy nhất bắt đầu bằng PROGRAM: theo đúng cú pháp DSL. "
            "KHÔNG thêm giải thích, bình luận, thẻ code markdown, hay bất kỳ văn bản nào khác. "
            "Nếu bạn không thể tạo ra chương trình DSL hợp lệ, hãy trả về EXACTLY: PROGRAM: invalid\n"
            "Ví dụ: PROGRAM: subtract(108.50, 100), divide(#0, 100)"
        )
    return user_message


__all__ = ["_SYSTEM_MESSAGE", "_DSL_BLOCK", "build_few_shot_block", "build_prompt"]
