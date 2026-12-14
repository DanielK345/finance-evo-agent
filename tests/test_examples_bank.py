"""Retrieved train examples (kNN few-shot, a port of ViNumQA's KhoViDu)."""

import json

from src.ace.config import load_config
from src.ace.evoace import make_example_bank
from src.ace.examples import ExampleBank, is_noisy, words
from src.ace.fake import FakeModel
from src.ace.retrieval import BulletRetriever, HashingEmbedder
from src.ace.runner import Item, Runner
from src.executor.prompt_vinumqa import EXAMPLES_START, QUESTION_START
from src.executor.prompts import TRAIN_EXAMPLES_HEADER, build_messages
from src.strategy.helpers import make_ace_scaffold_vi, make_vinumqa_scaffold_vi


def _it(qid, q, prog, val, table=None, exe=""):
    return Item(qid=qid, question=q, context="", table=table or [], gold_program=prog, gold_val=val,
                exe_ans=exe or str(val))


def _pool():
    table = [["", "2019", "2020"], ["Doanh thu thuần", "10", "30"], ["Lợi nhuận", "1", "2"]]
    return [
        _it("t1", "Doanh thu năm 2020 tăng bao nhiêu phần trăm so với năm 2019?", "subtract(30, 10), divide(#0, 10)", 2.0),
        _it("t2", "Tổng doanh thu thuần hai năm là bao nhiêu?", "table_sum(Doanh thu thuần, none)", 40.0, table),
        _it("t3", "Lợi nhuận chiếm bao nhiêu phần trăm doanh thu?", "divide(2, 30)", 2 / 30),
        _it("t4", "Tỷ lệ tăng trưởng doanh thu là bao nhiêu phần trăm?", "subtract(30, 10), divide(#0, 10), multiply(#1, 100)", 200.0),
        _it("t5", "Doanh thu bình quân là bao nhiêu?", "add(10, 30), divide(#1, 2)", 20.0),  # does not execute to its answer
    ]


def test_noisy_gold_is_left_out():
    pool = _pool()
    assert is_noisy(pool[3]) and is_noisy(pool[4]) and not is_noisy(pool[0])
    bank = ExampleBank(pool, k=3)
    assert len(bank) == 3 and bank.n_filtered == 2
    assert len(ExampleBank(pool, k=3, filter_noisy=False)) == 5


def test_rank_excludes_self_and_is_deterministic():
    bank = ExampleBank(_pool(), k=2)
    q = _it("t1", "Doanh thu năm 2020 tăng bao nhiêu phần trăm so với năm 2019?", "x", 0.0)
    got = [e.qid for e in bank.lookup(q)]
    assert "t1" not in got and got == [e.qid for e in bank.lookup(q)]
    dev = _it("d1", "Doanh thu 2020 tăng bao nhiêu phần trăm?", "", None)
    assert bank.lookup(dev)[0].qid == "t1"
    assert words("Doanh-thu 2020 tăng 5%") == ["doanh", "thu", "2020", "tăng"]


def test_block_shows_program_answer_and_row_labels():
    bank = ExampleBank(_pool(), k=3)
    block = bank.block(_it("d", "Tổng doanh thu thuần là bao nhiêu?", "", None))
    assert block.startswith("Ví dụ 1:\nCâu hỏi: ")
    assert "program: table_sum(Doanh thu thuần, none)" in block and "answer: 40.0" in block
    assert "Nhãn hàng của bảng: Doanh thu thuần | Lợi nhuận" in block


def test_examples_replace_fixed_ones_in_vinumqa_layout_and_open_the_user_message_otherwise():
    block = "Ví dụ 1:\nCâu hỏi: A?\nOutput:\nprogram: add(1, 2)\nanswer: 3"
    v = build_messages(make_vinumqa_scaffold_vi(), "P", "Q?", reasoning="think", examples_block=block)
    system = v[0]["content"]
    examples = system[system.index(EXAMPLES_START):system.index(QUESTION_START)]
    assert block in examples and "Doanh thu lớn nhất từ 2015" not in examples   # the fixed example is gone
    assert "Câu hỏi: A?" not in v[-1]["content"]
    a = build_messages(make_ace_scaffold_vi(), "P", "Q?", reasoning="brief", examples_block=block)
    assert a[-1]["content"].startswith(TRAIN_EXAMPLES_HEADER + "\n" + block)
    assert a[-1]["content"].rindex("Câu hỏi: Q?") > a[-1]["content"].index("Câu hỏi: A?")


def test_runner_uses_the_bank_for_every_request():
    pool = _pool()
    bank = ExampleBank(pool, k=2)
    dev = [_it("d1", "Doanh thu 2020 tăng bao nhiêu phần trăm?", "subtract(30, 10), divide(#0, 10)", 2.0)]
    model = FakeModel({dev[0].question: dev[0].gold_program}, base_skill=1.0)
    r = Runner(model, make_vinumqa_scaffold_vi(), BulletRetriever(HashingEmbedder()), reasoning="think", examples=bank)
    req = r.request_for(dev[0], None, train_examples=[("x", "add(1, 1)")])
    assert req.examples_block and not req.train_examples          # the bank replaces train_fewshot
    system = json.loads(r.render(req))["messages"][0]["content"]
    assert "Doanh thu năm 2020 tăng bao nhiêu phần trăm so với năm 2019?" in system
    assert r.evaluate(dev, None)[0].ea


def test_config_switch():
    assert make_example_bank(load_config(), _pool()) is None
    bank = make_example_bank(load_config(overrides={"generation": {"examples": 3}}), _pool())
    assert bank is not None and bank.k == 3
