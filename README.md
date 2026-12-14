# ACE-lite cho FinQA tiếng Việt (ViNumQA)

Mô hình nhỏ (Qwen3.5-4B) viết chương trình DSL để trả lời câu hỏi trên báo cáo tài chính; executor chạy
chương trình đó. Chỉ có một thứ được học: **playbook**, tối đa 30 luật ngắn rút ra từ các câu sai.
Mục tiêu: EA và PA đều trên 60 trên dev/test (chưa đo với module này).

```mermaid
flowchart LR
    T["Câu hỏi train"] --> G["Generator đóng băng<br/>prompt 2_brief + 3 ví dụ kNN<br/>+ tối đa 7 bullet"]
    G --> X{"Executor<br/>EA và PA"}
    X -- đúng --> T
    X -- sai --> R["Reflector DeepSeek<br/>đề xuất 1 luật"]
    R --> V{"Verify: chạy lại câu sai<br/>+ 5 câu train láng giềng"}
    V -- "sửa được, không làm hỏng câu nào" --> C["Curator<br/>khử trùng, tối đa 30"]
    V -- "thất bại sau 2 vòng" --> T
    C --> P[("Playbook")]
    P --> G
    P -. "mỗi 100 câu" .-> D{"Dev gate<br/>so với playbook rỗng"}
```

- **Generator** (cố định): prompt `2_brief` (quy tắc DSL, phân tích ngắn rồi mới viết chương trình), 3 câu train
  gần nhất (BM25) làm ví dụ, và 1 lần sửa nếu executor từ chối chương trình. `generator.prompt: vinumqa`
  dùng prompt của ViNumQA.
- **Verify**: luật chỉ được giữ khi câu sai thành đúng cả EA lẫn PA, và không câu láng giềng nào đang đúng bị
  hỏng. Luật chép số liệu của câu nguồn hoặc trùng luật cũ bị loại trước khi sinh lại.
- **Dev gate**: giữ bản playbook tốt nhất có EA cao hơn playbook rỗng và PA không thấp hơn quá 0,5 điểm.
  Cuối run đánh giá trên toàn bộ dev (McNemar); nếu không hơn thì trả về playbook rỗng. Vì gate chọn trên
  200 câu dev, report có thêm dòng tính riêng trên các câu dev ngoài gate (test không có đáp án).

## Cài đặt

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
modal setup                     # đăng nhập Modal
copy .env.example .env          # điền DEEPSEEK_API_KEY
```

Modal cần thêm secret tên `huggingface` chứa `HF_TOKEN`.

## Chạy

```powershell
python -m pytest -q tests
python -m src.acelite train --config configs/acelite_fake.yaml --out runs/acelite/fake   # offline, số liệu vô nghĩa

modal run run_acelite.py::check                                                       # CPU, model giả
modal run run_acelite.py::compare --run-id gen_v1                                     # so cấu hình generator, chưa có playbook
modal run run_acelite.py::train --run-id lite_smoke --config configs/acelite_smoke.yaml
modal run --detach run_acelite.py::train --run-id lite_v1                             # run đầy đủ
modal run run_acelite.py::get --run-id lite_v1                                        # tải trace về runs/acelite/
modal run run_acelite.py::evaluate --run-id lite_v1 --split dev                       # so với playbook rỗng
modal run run_acelite.py::evaluate --run-id lite_v1 --split test                      # submission.csv
```

Chạy lại cùng `--run-id` sẽ tiếp tục từ `state.json`. Đổi cấu hình bằng
`--overrides "train.questions=200;generator.reasoning=think"`; dùng `--empty` ở `evaluate` để lấy kết quả
không có playbook. A10G khoảng 1,44 USD/giờ; `EVOACE_MAX_HOURS` (mặc định 4) là trần cho mỗi container.

## Output mỗi run (`runs/acelite/<run_id>/`)

| File | Nội dung |
|---|---|
| `report.md`, `summary.json` | EA/PA dev, McNemar, số luật đề xuất và bị loại, chi phí reflector |
| `best_playbook.json` | playbook được chọn |
| `steps.jsonl` | trace từng câu train: output thô, chương trình, giá trị, bullet đã dùng |
| `rules.jsonl` | mọi luật được đề xuất và lý do nhận/loại |
| `state.json`, `config.yaml`, `run.log` | resume và cấu hình |
| `gen_cache.jsonl` | cache generation (`get --include-cache` để tải) |

## Mã nguồn

| File | Vai trò |
|---|---|
| `src/acelite/train.py` | vòng lặp, verify, dev gate |
| `src/acelite/generator.py` | prompt → sinh → sửa → chấm |
| `src/acelite/dsl.py` | executor, EA/PA, trích chương trình |
| `src/acelite/retrieval.py` | BM25 cho ví dụ kNN và bullet |
| `src/acelite/playbook.py` | curator |
| `src/acelite/reflector.py`, `model.py` | DeepSeek; SGLang |
| `run_acelite.py` | app Modal |

`src/acelite/vinumqa_prompt.py`, ví dụ kNN và bước sửa được port từ
*Agentic-Context-Engineering-for-Financial-Question-Answering-with-Small-Language-Models*
(MIT, Copyright (c) 2025 hoangbuituananh).

Bản EvoAgent + ACE trước đây nằm ở branch `feat/evoace`.
