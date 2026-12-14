"""ViNumQA's engineered prompt as a scaffold, and its context layout."""

import hashlib
import json
from pathlib import Path

from src.ace.config import load_config
from src.ace.evoace import make_scaffold
from src.ace.fake import FakeModel
from src.ace.retrieval import BulletRetriever, HashingEmbedder
from src.ace.runner import Item, Runner
from src.data import _load_json_split, build_context
from src.executor.prompt_vinumqa import EXAMPLES_START, QUESTION_START, VINUMQA_SYSTEM_PROMPT
from src.executor.prompts import PROMOTED_HEADER, RECALL_QUESTION, build_messages, build_system_message
from src.strategy.helpers import make_vinumqa_scaffold_vi
from src.strategy.models import Strategy

DATA = Path(__file__).resolve().parent.parent / "data"


def test_prompt_is_verbatim_with_the_three_corrections():
    # sha256 of vinumqa.prompts.PromptKit().ENGINEERED_SYSTEM_PROMPT (6414 chars)
    assert hashlib.sha256(VINUMQA_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16] == "e6b47abd3c31c9a1"
    assert "table_max(nhãn_hàng, none)" in VINUMQA_SYSTEM_PROMPT          # row label, not column
    assert "add(#0,c), add(#1,d)" in VINUMQA_SYSTEM_PROMPT               # chain the previous step
    assert "GIỮ dấu âm" in VINUMQA_SYSTEM_PROMPT and "DƯƠNG" in VINUMQA_SYSTEM_PROMPT  # sign of decreases
    assert VINUMQA_SYSTEM_PROMPT.index(EXAMPLES_START) < VINUMQA_SYSTEM_PROMPT.index(QUESTION_START)


def test_layout_system_and_user_messages():
    s = make_vinumqa_scaffold_vi()
    system = build_system_message(s)
    assert system.strip() == VINUMQA_SYSTEM_PROMPT.strip()       # no repo DSL block in front
    assert "QUY TẮC VIẾT CHƯƠNG TRÌNH" not in system
    msgs = build_messages(s, "Pre-text: a\nPost-text: b\nBảng:\nX | 1", "Q?", reasoning="think",
                          bullets=["[pg-00001] Khi hỏi tỷ lệ, dùng divide(a, b)."])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == RECALL_QUESTION
    user = msgs[-1]["content"]
    assert user.startswith("Câu hỏi: Q?\n") and "Pre-text: a" in user and user.endswith("Output:")
    assert "Phân tích bằng tiếng việt" in user
    assert "ngắn gọn" in build_messages(s, "P", "Q?", reasoning="brief")[-1]["content"]
    # promoted rules go just before the examples block
    s.promoted_rules = ["Khi hỏi tổng cả hàng, dùng table_sum(nhãn, none)."]
    system = build_system_message(s)
    assert system.index(PROMOTED_HEADER) < system.index(EXAMPLES_START)


def test_scaffold_round_trips_and_is_selectable():
    s = make_vinumqa_scaffold_vi()
    back = Strategy.from_json(s.to_json())
    assert back.prompt_template == VINUMQA_SYSTEM_PROMPT and back.metadata.extra["layout"] == "vinumqa"
    cfg = load_config(overrides={"scaffold": {"source": "vinumqa_vi"}})
    assert make_scaffold(cfg).metadata.extra["scaffold"] == "vinumqa_vi"


def test_context_styles():
    item = {"pre_text": ["Doanh thu tăng."], "post_text": ["Hết."],
            "table": [["", "2019", "2020"], ["Doanh thu, thuần", "$ 1,200", "1,350"]]}
    plain = build_context(item)
    assert plain.startswith("Doanh thu tăng.") and "$ 1,200" in plain
    vn = build_context(item, "vinumqa")
    assert vn.splitlines()[:3] == ["Pre-text: Doanh thu tăng.", "Post-text: Hết.", "Bảng:"]
    assert "Doanh thu, thuần | 1200 | 1350" in vn            # label verbatim, values cleaned
    assert "--- | --- | ---" in vn
    assert "Không có bảng." in build_context({"pre_text": ["x"]}, "vinumqa")
    rows = _load_json_split(DATA / "dev.json", "vinumqa")
    assert len(rows) == 584 and all(r["context"].startswith("Pre-text: ") for r in rows)


def test_runner_end_to_end_with_fake_model():
    items = [Item(qid="q1", question="Mảng A chiếm bao nhiêu phần trăm tổng?", context="Pre-text: A 1, tổng 4\nPost-text: \nBảng:\nKhông có bảng.",
                  table=[], gold_program="divide(1, 4)", gold_val=0.25, n_steps=1)]
    model = FakeModel({it.question: it.gold_program for it in items}, base_skill=1.0)
    r = Runner(model, make_vinumqa_scaffold_vi(), BulletRetriever(HashingEmbedder()), reasoning="think")
    p = r.evaluate(items, None)[0]
    assert p.ea and p.pa and "```plaintext" in p.raw
    assert json.loads(r.render(r.request_for(items[0], None)))["thinking"] is True
