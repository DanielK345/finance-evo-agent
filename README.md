# EvoAgent + Retrieve-Solve-Check cho FinQA tiếng Việt

Một mô hình nhỏ đọc trang báo cáo tài chính, viết chương trình DSL trả lời câu hỏi, và executor chạy chương
trình đó. Dự án bắt nguồn từ bài tập Project Evo (VietAI Advanced-NLP06, `assignment03`) và giữ nguyên cấu trúc
EvoAgent: executor, reflector, proposer, harness.

Phần cải tiến là **Retrieve-Solve-Check (RSC)**, một cách trả lời mới trong executor. Không đổi weight của mô
hình, không cần fine-tune.

Hai chỉ số: **EA** (giá trị chạy ra đúng, sai số 1e-4) và **PA** (chương trình đúng).

## Kết quả

Toàn bộ 584 câu dev của ViNumQA:

| Cấu hình | Model | EA | PA | Token vào / ra mỗi câu |
|---|---|---:|---:|---|
| EvoAgent, strategy seed | Qwen3.5-4B-AWQ | 66.61 | 60.45 | 3.780 / 663 |
| EvoAgent, strategy seed (parser rộng) | Qwen3-4B-Instruct-2507 | 65.24 | 55.99 | 3.891 / 262 |
| RSC, greedy | Qwen3-4B-Instruct-2507 | 75.34 | 67.81 | 4.162 / 258 |
| **RSC, có bỏ phiếu** | Qwen3-4B-Instruct-2507 | **77.40** | **69.01** | 9.946 / 703 |

- RSC có bỏ phiếu hơn strategy seed của EvoAgent khoảng 11 điểm EA (McNemar p < 0.001).
- Dòng "parser rộng": Qwen3-4B-Instruct viết sai thẻ think mà strategy seed yêu cầu, nên parser gốc không đọc
  được câu nào (EA 0). Số trong bảng đọc trường `Program syntax` ở bất kỳ đâu trong output.
- Một lần đo RSC khác cho 77.74 / 69.52. Chênh lệch giữa các lần chạy khoảng ±1.5 điểm EA.
- Mốc so là strategy **seed, chưa tiến hoá**. Cấu hình RSC được chọn trên chính tập dev nên số dev hơi lạc quan.

### Tập test ViNumQA (494 câu)

Tập test không có đáp án nên **không tính được EA/PA ở local**; điểm chỉ có khi nộp `submission.csv` lên Kaggle.
Số liệu của một lần chạy RSC có bỏ phiếu (Qwen3-4B-Instruct-2507, strategy seed chưa tiến hoá):

| Số đo | Giá trị |
|---|---|
| Câu có chương trình chạy ra giá trị | 484 / 494 (10 câu còn lại ghi `0.0`) |
| Câu được cứu nhờ bước sửa chương trình | 30 |
| Câu chỉ cần 2 lần sinh (greedy + 1 mẫu) | 395 (80%) |
| Số lần sinh mỗi câu | 2.65 |
| Token vào / ra mỗi câu | 10.340 / 745 |
| Chi phí Modal (A10G) | khoảng $0.37 |

### FinQA tiếng Anh (có đáp án)

Cùng model và cấu hình RSC, ví dụ kNN lấy từ train của FinQA. Số được tính lại bằng cách phát lại output đã lưu
của một lần chạy trước qua solver hiện tại. Đây **không phải** tập test Kaggle, và dữ liệu FinQA không nằm trong repo.

| Tập | RSC greedy (EA / PA) | RSC có bỏ phiếu (EA / PA) | Số lần sinh mỗi câu |
|---|---|---|---:|
| dev, 883 câu | 69.76 / 61.27 | 71.46 / 62.74 | 2.62 |
| test, 1147 câu | 70.53 / 63.21 | **71.75 / 64.08** | 2.58 |

## Cách hoạt động

```mermaid
flowchart TB
    subgraph EVO["Vòng tiến hoá EvoAgent (giữ nguyên)"]
        P["Proposer"] --> S["Strategy"]
        S --> E["Executor"]
        E --> R["Reflector: phân tích câu sai"]
        R --> P
    end
    subgraph RSC["Trong executor, khi solver.kind = rsc"]
        K["1. Retrieve: 3 câu train gần nhất (BM25)"] --> G["2. Solve: phân tích ngắn rồi viết chương trình"]
        G --> C{"3. Check: chạy được?"}
        C -- không --> F["Sửa 1 lần, kèm lý do bị từ chối"]
        C -- có --> V["4. Sinh thêm 1 câu trả lời"]
        F --> V
        V -- "cùng giá trị" --> D["Dừng"]
        V -- "khác" --> M["Sinh thêm 3, bỏ phiếu đa số trên 5"]
    end
    E -.-> K
```

1. **Retrieve.** Tìm 3 câu train giống nhất làm ví dụ (câu hỏi, chương trình, đáp án). Câu đang hỏi không bao giờ
   tự truy xuất chính nó. Chỉ dùng train.
2. **Solve.** System prompt gồm luật DSL và ví dụ mẫu; model phân tích vài dòng rồi viết một khối `program`.
3. **Check.** Chương trình không chạy được thì model viết lại một lần, được cho biết vì sao bị từ chối.
4. **Vote.** Sinh thêm một câu trả lời ở nhiệt độ 0.7. Nếu ra cùng giá trị với câu greedy thì dừng, nếu khác thì
   sinh thêm ba câu và bỏ phiếu theo giá trị chạy ra. Trung bình khoảng 2,5 lần sinh mỗi câu.

### Bật RSC bằng Strategy

| Strategy | Hàm tạo | Ý nghĩa |
|---|---|---|
| EvoAgent gốc (mặc định) | `make_seed_strategy()` | `solver.kind = "direct"`, một lần sinh từ `prompt_template` |
| RSC | `make_rsc_strategy(samples=1)` | `solver.kind = "rsc"`; `samples=5` bật bỏ phiếu |

Các trường của `Strategy.solver`: `kind`, `repair`, `samples`, `early_stop`, `sample_temperature`,
`max_new_tokens`. kNN bật qua `Strategy.retrieval_config` (`enabled`, `top_k`). File strategy cũ không có
`solver` vẫn đọc được.

Khi tiến hoá một strategy RSC, proposer giữ nguyên kNN và solver, chỉ phần **hướng dẫn bổ sung**
(`prompt_template`) thay đổi. Nên tiến hoá ở `samples=1` để tiết kiệm token và chỉ bật bỏ phiếu khi tạo dự đoán cuối.

## Cài đặt

Python 3.10–3.12. Máy local dùng để sửa code, chạy test và graders; suy luận chạy trên Modal (GPU A10G).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
modal setup
modal secret create huggingface HF_TOKEN=hf_...
```

Không commit `.env`, token, weight, kết quả chạy hay file proof/submission. `run_modal.py` không đưa `.env`
vào image. Trên Windows, đặt `$env:PYTHONIOENCODING = "utf-8"` nếu lệnh `modal` báo lỗi `charmap`.

## Chạy

### Kiểm tra local (không cần GPU)

```powershell
python -m pytest -q tests
python graders/grade_stage1_executor.py
python main.py --help
```

### Proof cho graders

```powershell
modal run run_modal.py::sandbox                  # sandbox_proof.json (stage 0)
modal run run_modal.py::smoke                    # smoke_proof.json
modal run --detach run_modal.py::main            # tiến hoá EvoAgent gốc
modal run run_modal.py::get_proof                # evolution_proof.json (stage 4)
```

### Tiến hoá với RSC

```powershell
modal run --detach run_modal.py::main --seed-strategy rsc     # ghi vào /runs/exp_rsc
modal volume get evoagent-runs exp_rsc ./runs
```

`run_modal.py::main` **xoá thư mục run cũ tương ứng trên volume** (`exp_self` hoặc `exp_rsc`) trước khi chạy.

### Dự đoán tập test (Kaggle)

```powershell
python -c "from src.strategy.helpers import make_rsc_strategy; open('rsc_seed.json','w',encoding='utf-8').write(make_rsc_strategy().to_json())"
modal volume put evoagent-runs rsc_seed.json rsc_seed.json
modal run run_modal.py::submit --strategy-path rsc_seed.json --vote
```

Strategy đã tiến hoá thì truyền đường dẫn trên volume, ví dụ `--strategy-path exp_rsc/iter_003_strategy.json`.
Model được chọn theo loại strategy, đổi bằng `--model`. Định dạng CSV: [docs/SUBMISSION_FORMAT.md](docs/SUBMISSION_FORMAT.md).

### So sánh trên dev

```powershell
modal run run_modal.py::bench --run-id v1                        # seed EvoAgent và RSC trên Qwen3
modal run run_modal.py::bench --run-id v1_35 --model QuantTrio/Qwen3.5-4B-AWQ --arms evoagent_seed
```

Kết quả nằm ở `runs/evoagent_rsc/<run-id>/report.md`. Trên A10G, lần so sánh đầy đủ mất khoảng 25 phút.

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
|---|---|
| `src/executor/` | chấm một strategy; `rsc.py`, `rsc_prompt.py`, `retrieval.py` là RSC |
| `src/evaluator/` | chạy DSL; `metrics.py` tính EA/PA dùng trong RSC và bench |
| `src/strategy/` | `Strategy`, `SolverConfig`, lịch sử tiến hoá |
| `src/reflector/`, `src/proposer/`, `src/harness/` | vòng tiến hoá |
| `src/model/` | SGLang |
| `src/bench.py` | so sánh trên dev |
| `main.py`, `submit.py`, `run_modal.py` | CLI, tạo submission, app Modal |
| `graders/`, `tests/` | graders của bài tập, test |

`accuracy` mà EvoAgent ghi lại dùng bộ chấm riêng của nó (tính cả trường hợp chương trình trùng chuỗi), nên lệch
nhẹ so với EA.

## Những gì đã thử và không giữ lại

| Thử nghiệm | Kết quả trên dev |
|---|---|
| Playbook kiểu ACE (luật rút từ câu sai) | EA 75.52 → 69.79 trên 384 câu ngoài cổng chọn (Qwen3.5) |
| Bộ nhớ ca (chú thích gắn vào ví dụ kNN) | không khác biệt có ý nghĩa thống kê |
| System prompt rút gọn (590 thay vì 2.314 token) | kém 3.25 điểm EA khi có bỏ phiếu (p = 0.018) |
| Chế độ `think` | EA 54.89 so với 68.21 trên 368 câu, chậm hơn nhiều (Qwen3.5) |
| LoRA SFT trên FinQA tiếng Anh, bằng chứng oracle | EA 69.18 |

Đóng góp của từng bước trong RSC: phân tích ngắn +18.7 EA và kNN +8 EA (đo trên Qwen3.5), repair khoảng +1,
bỏ phiếu +2.4 (Qwen3). Code của các thử nghiệm này nằm ở các branch `feat/evoace`, `feat/ace-lite`, `feat/rsc`.

## Chưa làm

- Chưa chạy vòng tiến hoá trên RSC, và chưa đo EvoAgent gốc **sau** tiến hoá.
- Lệnh `main --seed-strategy rsc` chưa chạy thật trên Modal.
- Chưa nộp Kaggle, nên chưa có điểm trên tập test ViNumQA.
- Graders: stage 1 và 2 đạt. Stage 3 trượt một test có sẵn từ trước (proposer chọn 2 ví dụ, grader chờ 3).
  Stage 0, 4 và smoke cần file proof từ Modal.

## Ghi công

Định dạng ví dụ kNN và bước sửa chương trình được port từ
[Agentic-Context-Engineering-for-Financial-Question-Answering-with-Small-Language-Models](https://github.com/ThanhDatVN/Agentic-Context-Engineering-for-Financial-Question-Answering-with-Small-Language-Models)
(MIT, Copyright (c) 2025 hoangbuituananh).

Tài liệu thêm: [cú pháp DSL](docs/DSL_SYNTAX.md), [mô tả dữ liệu](data_description.md),
[Phase 3 Kaggle](docs/PHASE3_KAGGLE.md), [nộp bài ThinkFlic](docs/THINKFLIC_SUBMISSION.md).
