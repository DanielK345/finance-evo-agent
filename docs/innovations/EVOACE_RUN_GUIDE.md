# Hướng dẫn chạy EvoACE từng bước

Hướng dẫn này chạy EvoACE: vòng EvoAgent tiến hóa scaffold, bên trong mỗi vòng là vòng ACE xây playbook.
- Thiết kế: [EVOAGENT_ACE_COMBINED.md](EVOAGENT_ACE_COMBINED.md).
- Code: `src/ace/`, `ace_main.py` (chạy local) và `run_modal_ace.py` (chạy trên Modal).

Các thành phần:
- **Generator:** Qwen3.5-4B-AWQ trên SGLang, chạy trên Modal.
- **Reflector:** DeepSeek API, model `deepseek-flash`.

Mọi lệnh dưới đây viết cho PowerShell trên Windows. Trên Linux hoặc macOS, kích hoạt venv bằng `source .venv/bin/activate`; các lệnh còn lại giữ nguyên.

## Chạy tiết kiệm với $30 credit Modal (khuyến nghị)

Giá Modal (`modal billing rates`, tháng 12/2026): A10G $0.99/giờ, 4 CPU $0.19/giờ, 32 GiB RAM $0.26/giờ, tổng khoảng **$1.44/giờ**. $30 tương đương khoảng 20 giờ GPU.

Chạy đủ các bước 7 và 9 (hai biến thể, mỗi biến thể 3 seed, 600 hoặc 300 câu train) chưa được đo, và nhiều khả năng vượt $30. Chỉ cần các bước sau:

```powershell
modal run run_modal_ace.py::ace_smoke                      # bước 6
modal run --detach run_modal_ace.py::ace_train --run-id a_budget --seeds "42" --config configs/evoace_vi_budget.yaml
modal run run_modal_ace.py::ace_report --run-id a_budget   # bước 8
modal run run_modal_ace.py::ace_get --run-id a_budget      # bước 10 (bằng chứng)
modal run run_modal_ace.py::ace_eval --run-id a_budget --seed 42 --split test   # bước 11
modal billing summary                                      # đã tiêu bao nhiêu
```

- Bỏ qua bước 7 (biến thể B), bước 12 và các seed phụ. Một seed thì không kết luận được cải thiện có vượt nhiễu hay không.
- **Ước tính trước khi chạy `a_budget`:** đo bằng model giả, run này sinh khoảng 7 lần số câu của smoke (model thật có thể hơn). Lấy thời gian smoke (dòng `Wall time` trong report) nhân 8, rồi nhân $1.44. Nếu vượt $20, giảm tiếp: `--overrides "outer.T=1;data.train_slice=120"`.
- Mỗi container training bị giới hạn 4 giờ (`EVOACE_MAX_HOURS`), và được tự retry một lần, nên một lệnh tốn tối đa khoảng $12. Nếu chưa xong, chạy lại đúng lệnh đó để tiếp tục từ checkpoint.
- Nên đặt thêm giới hạn chi tiêu trong phần Usage & Billing trên dashboard Modal.

## Bước 0: Chuẩn bị tài khoản

- **Modal:** một tài khoản.
- **Hugging Face:** một token quyền read.
- **DeepSeek:** một API key, và tài khoản phải còn tiền.

## Bước 1: Code và môi trường local

```powershell
cd C:\PKDUY\Github\finance-evo-agent
git checkout feat/evoace
python -m venv .venv            # bỏ qua nếu đã có .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Bước 2: Đăng nhập Modal và tạo secret Hugging Face

```powershell
modal setup
modal secret list                                     # đã có "huggingface" thì bỏ qua dòng dưới
modal secret create huggingface HF_TOKEN=hf_xxx
```

## Bước 3: Điền key DeepSeek

Copy `.env.example` thành `.env` ở thư mục gốc repo (nếu chưa có), rồi điền:

```
DEEPSEEK_API_KEY=sk-...
```

- `.env` đã được gitignore và không bị đưa vào image Modal.
- `run_modal_ace.py` đọc key từ file này trên máy bạn và chỉ gửi riêng key lên Modal, dưới dạng secret tạm thời.
- Nếu thiếu key, lệnh dừng ngay, trước khi bật GPU.

## Bước 4: Kiểm tra offline (vài giây, không tốn tiền)

```powershell
python ace_main.py train --config configs/ace_vi_fake.yaml --out runs/evoace/fake/seed_42
```

Lệnh này in ra một report. Con số trong đó vô nghĩa vì dùng model giả; bước này chỉ để chắc chắn pipeline, traces và evidence chạy được.

## Bước 5: Kiểm tra trên Modal bằng CPU (không dùng GPU, không gọi DeepSeek)

```powershell
modal run run_modal_ace.py::ace_check
```

- Lần đầu sẽ lâu vì phải build image SGLang.
- Kết quả: report được in ra và lưu tại `runs\evoace\check\seed_42\`.

## Bước 6: Smoke test trên GPU (Qwen thật + DeepSeek)

```powershell
modal run run_modal_ace.py::ace_smoke
```

- Dòng đầu phải là `Reflector: deepseek (deepseek-flash)`. Nếu báo thiếu key thì quay lại bước 3.
- Trong report, kiểm tra ba chỗ:
  - **Status** là `success`.
  - Bảng **Inner-loop yield**: `Rules > 0`, `Gate pass > 0`, và tốt nhất là `Admitted ≥ 1`.
  - Phần **Cost**: `Reflector calls > 0`.
- Nếu `Rules = 0`: chạy `modal run run_modal_ace.py::ace_get --run-id smoke`, rồi mở `runs\evoace\smoke\seed_42\ace\iter_000\reflector_calls.jsonl` và xem các dòng có `parsed: false`.

## Bước 7: Biến thể B với 3 seed

```powershell
modal run --detach run_modal_ace.py::ace_train --run-id b_v1 --seeds "42,43,44" --config configs/ace_vi.yaml
```

- Nhờ `--detach`, bạn có thể tắt terminal mà run vẫn chạy.
- Xem log qua link dashboard Modal được in ra lúc khởi chạy.
- Không cần chạy control riêng: mỗi run B và A đã tự đo control (playbook rỗng) trên cùng tập dev.
- `configs/control_vi.yaml` chỉ cần khi muốn đo một scaffold khác, ví dụ strategy tốt nhất của EvoAgent: thêm `--scaffold /runs/exp_self/iter_XXX_strategy.json`.

## Bước 8: Xem kết quả và decision gate

```powershell
modal run run_modal_ace.py::ace_report --run-id b_v1
```

- Lệnh in `report.md` của từng seed, rồi phần Aggregate gồm `dev_ea`, `ctrl_ea`, `delta_ea` (dạng mean ± std) và `decision gate`.
- **FAIL:** playbook không thắng được độ nhiễu. Khoan chạy A, hãy thử `--overrides "reflector.api_model=deepseek-v4-pro"` hoặc `--overrides "reflector.thinking=enabled"`.
- **PASS:** sang bước 9.

## Bước 9: Biến thể A (EvoACE đầy đủ)

```powershell
modal run --detach run_modal_ace.py::ace_train --run-id a_v1 --seeds "42,43,44" --config configs/evoace_vi.yaml
modal run run_modal_ace.py::ace_report --run-id a_v1
```

So sánh kết quả với `b_v1`. Chọn run và seed tốt nhất **theo dev EA**, không dựa vào test.

## Bước 10: Tải toàn bộ traces về máy

```powershell
modal run run_modal_ace.py::ace_get --run-id a_v1
```

- Mọi file sẽ nằm trong `runs\evoace\a_v1\`.
- Mặc định không tải `gen_cache.jsonl` vì file này lớn; thêm `--include-cache` nếu cần.

Mỗi seed có các file sau:

| File | Nội dung |
|---|---|
| `report.md`, `evoace_proof.json` | Dev so với control, kèm McNemar p; yield theo từng giai đoạn; playbook cuối; lý do bị loại; chi phí |
| `evolution_proof.json` | Cùng định dạng với repo gốc (grader Stage 4) |
| `manifest.json`, `config.yaml`, `run.log` | Commit, hash config và dữ liệu, GPU, số lần resume, thời gian chạy |
| `history.jsonl`, `iter_XXX_*.json` | Scaffold và kết quả từng câu hỏi (EA, PA, outcome, bullet đã dùng) |
| `ace/iter_XXX/` | Traces của vòng trong: `steps.jsonl`, `curator.jsonl`, `reflector_calls.jsonl`, `outer_reflector_calls.jsonl`, `maintenance.jsonl`, `playbook.md`, `checkpoints/` |
| `best/` | Scaffold và playbook dùng để dự đoán dev và test |

## Bước 11: Dự đoán tập test và nộp Kaggle

```powershell
modal run run_modal_ace.py::ace_eval --run-id a_v1 --seed 42 --split test
```

- Upload file `runs\evoace\a_v1\seed_42\submission.csv` lên Kaggle.
- Không dùng `--limit` cho bản nộp thật.
- `--split dev` chấm lại dev, kèm control và McNemar.

## Bước 12 (tùy chọn): Proof cho grader Stage 4

```powershell
modal run run_modal_ace.py::ace_report --run-id a_v1 --export-proof
python graders/grade_stage4_harness.py
```

Baseline ở đây là EA của control (scaffold vòng 0, playbook rỗng), nên grader chỉ pass nếu playbook thực sự cải thiện kết quả.

## Khi gặp sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| `needs $DEEPSEEK_API_KEY` | Chưa điền `.env` (bước 3) |
| Log có `status=401` | Key DeepSeek sai |
| Log có `status=402` | Tài khoản DeepSeek hết tiền |
| Container chết hoặc hết giờ | Chạy lại đúng lệnh cũ, **không** thêm `--fresh`: run sẽ tiếp tục từ checkpoint. Modal cũng tự retry một lần. |
| Muốn chạy lại từ đầu | Thêm `--fresh` |
| Muốn đổi tham số | `--overrides "data.train_slice=200;outer.T=2"` |
| Muốn GPU mạnh hơn | Chạy `$env:EVOACE_GPU="A100"` trước lệnh `modal run` |
| Muốn quay về reflector Qwen | `--overrides "reflector.backend=qwen"` |
| Run vẫn đang chạy, chưa có report | `ace_report` in đoạn cuối `run.log` và `error.txt` (nếu có) |

Trong PowerShell, luôn đặt `--seeds` và `--overrides` trong dấu ngoặc kép. Nếu không, PowerShell sẽ tách `42,43,44` thành nhiều đối số và coi `;` là dấu kết thúc lệnh.

Chi phí DeepSeek trong report tính theo giá giờ cao điểm, nên là mức trần. Giờ cao điểm là 01:00–04:00 và 06:00–10:00 UTC, từ thứ Hai đến thứ Sáu; ngoài giờ đó giá chỉ bằng một nửa.
