"""ACE-lite: DSL, retrieval, playbook, generator and the full loop with the offline fake model."""

import hashlib
import json
from pathlib import Path

import pytest

from src.acelite.__main__ import main
from src.acelite.ace_vi_prompt import ACE_VI_SYSTEM_PROMPT
from src.acelite.compare import compare_run
from src.acelite.config import load_config, parse_overrides
from src.acelite.data import Item, load_split
from src.acelite.dsl import canonical, execute, extract_program, pa_match, why_rejected
from src.acelite.evaluate import evaluate_run, mcnemar
from src.acelite.generator import Cache, Generator
from src.acelite.memory import build_memory, note_of
from src.acelite.model import FakeModel
from src.acelite.playbook import Playbook
from src.acelite.prompts import build_messages
from src.acelite.reflector import build_prompt
from src.acelite.retrieval import ExampleBank
from src.acelite.train import check_rule, train_run
from src.acelite.vinumqa_prompt import EXAMPLES_START, QUESTION_START, VINUMQA_SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parent.parent
TABLE = [["", "2019", "2020"], ["Doanh thu", "10", "30"]]


def test_gold_programs_execute_on_dev():
    for it in load_split("dev"):
        assert execute(it.program, it.table) == pytest.approx(it.gold_val, abs=1e-4), it.qid


def test_dsl():
    assert execute("add(1, 15%), divide(5310, #0)") == pytest.approx(5310 / 1.15)
    assert execute('table_sum("doanh thu", none)', TABLE) == 40
    assert execute("divide(1, 0)") is None and execute("add(1, 2), add(#1, 1)") is None
    assert pa_match("add(2, 1)", "add(1, 2)") and pa_match("add(1, 15%)", "add(1, 0.15)")
    assert not pa_match("subtract(2, 1)", "subtract(1, 2)") and canonical("foo(1, 2)") is None
    assert why_rejected("divide(add(1, 2), 3)") == "nested" and why_rejected(None) == "no_program"


def test_extract_program():
    block = "Phân tích...\n```plaintext\nprogram: subtract(30, 10), divide(#0, 10)\nanswer: 2\n```"
    assert extract_program(block) == "subtract(30, 10), divide(#0, 10)"
    assert extract_program("nháp add(1, 2)\n</think>\n" + block) == "subtract(30, 10), divide(#0, 10)"
    assert extract_program("nháp add(1, 2)\n</think>\nkhông biết") is None
    assert extract_program("PROGRAM: divide(5, 10).") == "divide(5, 10)"


def test_prompt_is_verbatim_and_examples_replace_the_fixed_ones():
    assert hashlib.sha256(VINUMQA_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16] == "e6b47abd3c31c9a1"
    m = build_messages("ctx", "Q?", "brief", examples="Ví dụ 1: X", bullets=["[r001] Khi a, b."], prompt="vinumqa")
    system = m[0]["content"]
    assert system[system.index(EXAMPLES_START):system.index(QUESTION_START)].strip().endswith("Ví dụ 1: X")
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"] and m[-1]["content"].startswith("Câu hỏi: Q?")


def test_ace_vi_prompt_is_the_measured_one():
    assert hashlib.sha256(ACE_VI_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16] == "80d9e594ab56ece6"
    m = build_messages("ctx", "Q?", "brief", examples="Ví dụ 1: X")
    assert m[0]["content"] == ACE_VI_SYSTEM_PROMPT and load_config().generator.prompt == "ace_vi"
    assert m[-1]["content"].startswith("Các câu hỏi tương tự") and "Bối cảnh:\nctx\n\nCâu hỏi: Q?" in m[-1]["content"]


def test_compare_variants(tmp_path):
    spec = tmp_path / "spec.yaml"
    spec.write_text("config: " + (ROOT / "configs" / "acelite_fake.yaml").as_posix() + "\n"
                    "variants:\n  - {name: a, set: {generator: {examples: 0}}}\n"
                    "  - {name: b, set: {generator: {examples: 3}}, against: a}\n", encoding="utf-8")
    report = compare_run(str(spec), str(tmp_path / "out"), limit=20)
    rows = json.loads((tmp_path / "out" / "compare.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in rows] == ["a", "b"] and rows[1]["delta"]["against"] == "a" and "| b |" in report


def test_playbook_dedup_evict_retrieve(tmp_path):
    pb = Playbook(max_bullets=2)
    pb.add("Khi hỏi tỷ lệ tăng trưởng, chia cho giá trị cũ")
    pb.add("Khi hỏi tổng cả hàng, dùng table_sum")
    assert pb.duplicate_of("Khi hỏi tỷ lệ tăng trưởng, chia cho giá trị cũ.", 0.7)
    pb.record(["r002"], True)
    pb.add("Khi hỏi trung bình, chia cho số kỳ")             # evicts the least useful: r001
    assert [b.id for b in pb.bullets] == ["r002", "r003"]
    assert pb.retrieve("trung bình bao nhiêu", 1)[0].id == "r003"
    pb.save(tmp_path / "p.json")
    assert Playbook.load(tmp_path / "p.json").to_dict() == pb.to_dict()


def test_rule_checks():
    item = Item(qid="q", question="Doanh thu 2020?", context="3564 tỷ", program="add(3564, 1)")
    pb = Playbook()
    assert check_rule(None, item, pb, 0.7) == "no_rule"
    assert check_rule("Khi hỏi, lấy 3564 cộng thêm vào tổng số.", item, pb, 0.7) == "copies_numbers"
    assert check_rule("Khi hỏi doanh thu, lấy đúng hàng và kỳ được hỏi.", item, pb, 0.7) is None


def test_generator_repairs_once(tmp_path):
    item = Item(qid="q", question="Tổng doanh thu?", table=TABLE, program="table_sum(Doanh thu, none)", gold_val=40)

    class Breaks(FakeModel):
        def generate(self, prompts, max_tokens, temperature):
            self.calls += 1
            prog = "table_sum(Bịa, none)" if self.calls == 1 else "table_sum(Doanh thu, none)"
            return [(f"```plaintext\nprogram: {prog}\n```", 1, 1) for _ in prompts]

    cfg = load_config().generator
    model = Breaks({})
    gen = Generator(model, cfg, cache=Cache(tmp_path / "c.jsonl"))
    p = gen.run([item])[0]
    assert p.repaired and p.ea and p.pa and model.calls == 2
    again = Generator(model, cfg, cache=Cache(tmp_path / "c.jsonl")).run([item])[0]
    assert again.ea and model.calls == 2                        # both generations cached


def test_example_bank_never_returns_itself():
    train = load_split("train")
    bank = ExampleBank(train, 3)
    assert all(train[0].qid != ex.qid for ex in bank.nearest(train[0]))
    assert bank.block(load_split("dev")[0]).startswith("Ví dụ 1:")


def test_mcnemar():
    assert mcnemar([True, True, False], [False, False, False]) == {"fixed": 2, "broken": 0, "p_value": 0.5}


def test_reflector_sees_the_table():
    item = Item(qid="q", question="Q?", context="x" * 3000 + "\nBảng:\nDoanh thu | 10", program="add(1, 2)")
    pred = Generator(FakeModel({}), load_config().generator).run([item])[0]
    assert "Doanh thu | 10" in build_prompt(item, pred, "")


def test_rejected_playbook_is_still_measured(tmp_path):
    cfg = load_config(ROOT / "configs" / "acelite_fake.yaml",
                      parse_overrides(["train.questions=16", "train.pa_guard=-2"]))     # nothing passes the gate
    s = train_run(cfg, str(tmp_path / "run"))
    assert s["candidate_from_gate"] is False and s["dev_candidate"] and s["playbook_size"] == 0
    assert "none passed the gate" in (tmp_path / "run" / "report.md").read_text(encoding="utf-8")


def test_sft_eval_wiring(tmp_path):
    from src.acelite.sft_eval import full_context, parent_strategy, run_sft_eval

    golds = {it.question: it.program for it in load_split("dev")[:12]}

    class Fake:
        name = "fake"

        def prompt(self, messages, thinking):
            return json.dumps(messages, ensure_ascii=False)

        def generate(self, prompts, max_tokens, temperature, lora=None):
            out = []
            for p in prompts:
                m = json.loads(p)
                q = m[1]["content"].rsplit("Question: ", 1)[1]
                if lora and len(m) == 2:
                    out.append((f"Strategy: {parent_strategy(golds[q])}\nProgram: {golds[q]}", 1, 1))
                else:
                    out.append(("Strategy: RATIO\nProgram: divide(1, 0)" if len(m) == 2 else "Program: add(1, 2)", 1, 1))
            return out

    report = run_sft_eval(str(tmp_path / "o"), Fake(), limit=12)
    rows = json.loads((tmp_path / "o" / "sft_eval.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in rows] == ["base", "sft", "sft_repair"] and rows[1]["ea"] > 0.9 > rows[0]["ea"]
    assert rows[0]["not_run"] == 12 and rows[0]["two_line_format"] == 1.0 and "| sft |" in report
    assert full_context({"pre_text": ["a"], "post_text": ["b"], "table": [["", "2020"], ["x", "$1,000"]]}) \
        == "Text: a b\nTable:\n | 2020\n--- | ---\nx | 1000"


def test_finqa_greater_is_yes_no():
    from src.acelite.dsl import gold_value

    assert execute("greater(5, 3)") == 1.0 and execute("greater(3, 5)") == 0.0
    assert gold_value("yes") == 1.0 and gold_value("No") == 0.0


def test_self_consistency_vote(tmp_path):
    item = Item(qid="q", question="Tổng doanh thu?", table=TABLE, program="table_sum(Doanh thu, none)", gold_val=40)

    class Noisy(FakeModel):
        def generate(self, prompts, max_tokens, temperature):
            self.calls += 1
            if temperature == 0:                                    # greedy: wrong
                return [("```plaintext\nprogram: add(1, 2)\n```", 1, 1) for _ in prompts]
            progs = ["table_sum(Doanh thu, none)", "add(10, 30)", "add(5, 5)", "subtract(50, 10)"]
            return [(f"```plaintext\nprogram: {progs[i % 4]}\n```", 1, 1) for i, _ in enumerate(prompts)]

    cfg = load_config(overrides={"generator": {"samples": 5, "examples": 0}}).generator
    p = Generator(Noisy({}), cfg, cache=Cache(tmp_path / "c.jsonl")).run([item])[0]
    assert p.ea and p.greedy_ea is False and p.votes == [3, 1, 1]       # 40 wins 3 votes to 1
    assert p.program == "table_sum(Doanh thu, none)" and p.pa          # the most common program of the group

    class Tie(Noisy):
        def generate(self, prompts, max_tokens, temperature):
            if temperature == 0:
                return [("```plaintext\nprogram: add(1, 2)\n```", 1, 1) for _ in prompts]
            return [(f"```plaintext\nprogram: add({i}, 0)\n```", 1, 1) for i, _ in enumerate(prompts)]

    q = Generator(Tie({}), cfg, cache=Cache(tmp_path / "d.jsonl")).run([item])[0]
    assert q.program == "add(1, 2)" and q.value == 3                    # all tied: the greedy answer stays


def test_compare_on_another_data_dir(tmp_path):
    data = tmp_path / "fq"
    data.mkdir()
    for split in ("train", "dev", "test"):
        (data / f"{split}.json").write_text((ROOT / "data" / "dev.json").read_text(encoding="utf-8"), encoding="utf-8")
    spec = tmp_path / "spec.yaml"
    spec.write_text("config: " + (ROOT / "configs" / "acelite_fake.yaml").as_posix() + "\n"
                    f"variants:\n  - {{name: t, split: test, set: {{data_dir: {data.as_posix()}, "
                    "generator: {samples: 3}}}\n", encoding="utf-8")
    compare_run(str(spec), str(tmp_path / "out"), limit=10)
    row = json.loads((tmp_path / "out" / "compare.json").read_text(encoding="utf-8"))[0]
    assert row["split"] == "test" and row["n"] == 10 and "greedy_ea" in row


def test_sft_bench_wiring(tmp_path):
    import shutil

    from src.acelite.sft_eval import oracle_context, run_sft_bench

    root = tmp_path / "root"
    for name in ("data", "finqa"):
        (root / name).mkdir(parents=True)
        for split in ("train", "dev", "test"):
            shutil.copy(ROOT / "data" / "dev.json", root / name / f"{split}.json")
    golds = {it.question: it.program for it in load_split("dev")}

    class Fake:
        name = "fake"

        def prompt(self, messages, thinking):
            return json.dumps(messages, ensure_ascii=False)

        def generate(self, prompts, max_tokens, temperature, lora=None):
            out = []
            for i, p in enumerate(prompts):
                q = json.loads(p)[1]["content"].rsplit("Question: ", 1)[1]
                good = temperature > 0 and i % 4 != 3                  # 3 of 4 samples right, greedy wrong
                out.append((f"Strategy: DIFF\nProgram: {golds[q] if good else 'add(1, 2)'}", 1, 1))
            return out

    report = run_sft_bench(str(tmp_path / "o"), Fake(), limit=8, data_root=root)
    rows = json.loads((tmp_path / "o" / "sft_bench.json").read_text(encoding="utf-8"))
    assert len(rows) == 12 and "finqa_test_repair_sc5" in report
    sc = next(r for r in rows if r["name"] == "vinumqa_dev_repair_sc5")
    greedy = next(r for r in rows if r["name"] == "vinumqa_dev_greedy")
    assert greedy["ea"] == 0 and sc["ea"] == 1.0
    raw = {"pre_text": ["p"], "post_text": [], "table": [["", "2020"], ["x", "1"], ["y", "2"]],
           "qa": {"gold_inds": {"table_0": "h", "table_2": "y", "text_1": "fact"}}}
    assert oracle_context(raw) == "Text: fact\nTable:\n | 2020\n--- | ---\ny | 2"


def test_full_loop_resume_and_eval(tmp_path):
    cfg = load_config(ROOT / "configs" / "acelite_fake.yaml", parse_overrides(["train.questions=32"]))
    s = train_run(cfg, str(tmp_path / "run"))
    assert s["questions"] == 32 and s["counts"]["rules_proposed"] > 0 and s["counts"].get("rules_accepted", 0) > 0
    assert s["dev_best"]["ea"] >= s["dev_empty"]["ea"]           # never worse than the empty playbook
    assert s["dev_outside_gate"]["selected"]["n"] == len(load_split("dev")) - cfg.train.gate_size
    assert (tmp_path / "run" / "report.md").exists() and (tmp_path / "run" / "best_playbook.json").exists()
    again = train_run(cfg, str(tmp_path / "run"))                 # resumes: no new questions
    assert again["counts"]["questions"] == 32
    res = evaluate_run(str(tmp_path / "run"), "test", limit=10)
    assert res["n"] == 10
    rows = (tmp_path / "run" / "submission.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "id,Usage,predicted_value" and len(rows) == 11


def test_cli(tmp_path, capsys):
    main(["train", "--config", str(ROOT / "configs" / "acelite_fake.yaml"), "--out", str(tmp_path / "c"),
          "--set", "train.questions=16", "--set", "train.gate_size=20"])
    assert "ACE-lite report" in capsys.readouterr().out


def test_modal_app_is_importable_with_stubbed_volume():
    import run_acelite

    assert run_acelite.REMOTE_ROOT == "/runs/acelite"


def test_adaptive_vote_stops_when_the_first_sample_agrees(tmp_path):
    items = [Item(qid=q, question=q, table=TABLE, program="add(1, 2)", gold_val=3) for q in ("easy?", "split?")]

    class Scripted(FakeModel):
        def generate(self, prompts, max_tokens, temperature):
            self.calls += 1
            if temperature == 0:
                return [("```plaintext\nprogram: add(1, 2)\n```", 10, 1) for _ in prompts]
            return [("```plaintext\nprogram: add(2, 1)\n```" if "easy?" in p else
                     "```plaintext\nprogram: add(5, 5)\n```", 10, 1) for p in prompts]

    cfg = load_config(overrides={"generator": {"samples": 5, "early_stop": 1, "examples": 0}}).generator
    easy, split = Generator(Scripted({}), cfg, cache=Cache(tmp_path / "c.jsonl")).run(items)
    assert easy.calls == 2 and easy.votes == [2] and easy.ea and easy.tokens_in == 20
    assert split.calls == 5 and split.votes == [4, 1] and not split.ea and split.greedy_ea


def test_short_prompt():
    m = build_messages("ctx", "Q?", "brief", prompt="ace_vi_short")
    assert len(m[0]["content"]) < len(ACE_VI_SYSTEM_PROMPT) / 2 and "table_average" in m[0]["content"]
    assert load_config(overrides={"generator": {"prompt": "ace_vi_short"}}).generator.prompt == "ace_vi_short"


def test_case_memory(tmp_path):
    solved = Item(qid="a", question="Tổng doanh thu hai năm?", table=TABLE, program="add(10, 30)", gold_val=40,
                  exe_ans="40")
    failed = Item(qid="b", question="Doanh thu tăng bao nhiêu?", table=TABLE, program="subtract(30, 10)",
                  gold_val=20, exe_ans="20")
    note = "Khi hỏi mức tăng, lấy giá trị kỳ mới trừ giá trị kỳ cũ."

    class Scripted(FakeModel):
        def generate(self, prompts, max_tokens, temperature):
            out = []
            for p in prompts:
                last = json.loads(p)[-1]["content"]
                if "Chương trình trên SAI" in last:
                    out.append((f"Lưu ý: {note}", 1, 1))
                    continue
                asked = last.rsplit("Câu hỏi: ", 1)[1]
                program = "add(10, 30)" if "Tổng" in asked else \
                    "subtract(30, 10)" if note in asked else "add(1, 1)"
                out.append((f"Phân tích ngắn.\n```plaintext\nprogram: {program}\n```", 1, 1))
            return out

    cfg = load_config(overrides={"generator": {"examples": 1}}).generator
    bank = ExampleBank([solved, failed], 1)
    memory, stats = build_memory(Generator(Scripted({}), cfg, bank, Cache(tmp_path / "c.jsonl")))
    assert memory == {"a": {"analysis": "Phân tích ngắn.", "program": "add(10, 30)"}, "b": {"note": note}}
    assert stats["solved"] == 1 and stats["failed"] == 1 and stats["notes_kept"] == 1
    block = ExampleBank([solved], 1, memory).block(failed)
    assert "Phân tích ngắn.\n```plaintext\nprogram: add(10, 30)" in block
    assert f"Lưu ý khi giải: {note}" in ExampleBank([failed], 1, memory).block(solved)


def test_note_that_copies_numbers_is_dropped():
    item = Item(qid="q", question="Doanh thu 2020?", context="5310", program="add(5310, 1)")
    assert note_of("Khi hỏi doanh thu, lấy 5310 làm giá trị gốc rồi cộng.", item) is None
    assert note_of("Khi hỏi phần trăm, không nhân 100 ở bước cuối nhé.", item)


def test_compare_builds_the_memory_first(tmp_path):
    spec = tmp_path / "spec.yaml"
    fake = (ROOT / "configs" / "acelite_fake.yaml").as_posix()
    spec.write_text(f"config: {fake}\nmemory: {{file: memory.json, set: {{generator: {{examples: 3}}}}}}\n"
                    "variants:\n  - {name: m, set: {generator: {examples: 3, memory: memory.json}}}\n",
                    encoding="utf-8")
    report = compare_run(str(spec), str(tmp_path / "out"), limit=12)
    assert (tmp_path / "out" / "memory.json").is_file() and (tmp_path / "out" / "memory_stats.json").is_file()
    assert "In tokens" in report and "| m |" in report
