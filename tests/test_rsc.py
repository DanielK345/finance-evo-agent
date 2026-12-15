"""Retrieve-Solve-Check inside EvoAgent: prompt, kNN, repair, adaptive vote, strategy round trip."""

import hashlib

from datasets import Dataset

from src.executor import evaluate
from src.executor.retrieval import ExampleBank
from src.executor.rsc import solve
from src.executor.rsc_prompt import ACE_VI_SYSTEM_PROMPT, build_messages
from src.strategy import SolverConfig, Strategy
from src.strategy.helpers import make_rsc_strategy, make_seed_strategy

TABLE = [["", "2019", "2020"], ["Doanh thu", "10", "30"]]


def row(qid, question, answer="add(10, 30)", exe="40"):
    return {"id": qid, "context": "ctx", "question": question, "answer": answer, "exe_ans": exe, "table": TABLE}


class Scripted:
    """Greedy answers by question; sampled answers come from `sampled`."""

    def __init__(self, greedy, sampled=lambda prompt: "add(10, 30)"):
        self.greedy, self.sampled, self.calls = greedy, sampled, []

    def format_chat(self, messages):
        return "\n".join(m["content"] for m in messages)

    def generate_texts(self, prompts, max_new_tokens, temperature):
        self.calls.append((temperature, len(prompts)))
        pick = self.greedy if temperature == 0 else self.sampled
        return [(f"Phân tích.\n```plaintext\nprogram: {pick(p)}\n```", 10, 2) for p in prompts]


def test_prompt_is_the_measured_one():
    assert hashlib.sha256(ACE_VI_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16] == "80d9e594ab56ece6"
    user = build_messages("ctx", "Q?")[1]["content"]
    assert user.startswith("Bối cảnh:\nctx\n\nCâu hỏi: Q?\n\nPhân tích ngắn gọn")
    evolved = build_messages("ctx", "Q?", instruction="Chú ý đơn vị.")[1]["content"]
    assert evolved.index("Chú ý đơn vị.") < evolved.index("Phân tích ngắn gọn")


def test_strategy_round_trip_and_old_files():
    s = make_rsc_strategy(samples=5)
    again = Strategy.from_json(s.to_json())
    assert again.solver == s.solver and again.retrieval_config.enabled and again.prompt_template == ""
    old = make_seed_strategy().to_dict()
    del old["solver"]
    assert Strategy.from_dict(old).solver == SolverConfig() and Strategy.from_dict(old).solver.kind == "direct"


def test_examples_never_include_the_question_itself():
    filler = [row(f"f{i}", f"chỉ tiêu{i} khác{i}?") for i in range(20)]   # BM25 skips words most rows share
    bank = ExampleBank([row("a", "Tổng doanh thu?"), row("b", "Tổng doanh thu hai năm?"), *filler])
    assert [r["id"] for r in bank.nearest("Tổng doanh thu?", "a", 3)] == ["b"]
    assert "program: add(10, 30)" in bank.block("Tổng doanh thu?", "a", 3)


def test_repair_and_adaptive_vote():
    greedy = lambda p: "add(10, 30)" if "dễ" in p else "add(add(1, 2), 3)" if "TỪ CHỐI" not in p and "hỏng" in p \
        else "add(10, 30)" if "hỏng" in p else "add(1, 1)"
    model = Scripted(greedy)
    easy, broken, split = solve(make_rsc_strategy(samples=5),
                                [row("1", "dễ?"), row("2", "hỏng?"), row("3", "lệch?")], model,
                                bank=ExampleBank([row("t", "Tổng?")]))
    assert easy.calls == 2 and easy.value == 40                        # the first sample agrees: stop
    assert broken.value == 40 and broken.calls == 3 and "=== SỬA ===" in broken.raw_output
    assert split.calls == 5 and split.value == 40                      # 4 samples outvote the greedy 2
    assert model.calls == [(0.0, 3), (0.0, 1), (0.7, 3), (0.7, 3)]


def test_evaluate_runs_the_solver(monkeypatch):
    import src.executor.rsc as rsc

    monkeypatch.setattr(rsc, "train_bank", lambda: ExampleBank([row("t", "Tổng?")]))
    data = Dataset.from_list([row("1", "Tổng doanh thu?")])
    result = evaluate(make_rsc_strategy(), "dev", data, Scripted(lambda p: "add(10, 30)"))
    assert result.accuracy == 1.0 and result.total_input_tokens == 10
    assert result.per_question[0].predicted_answer == "add(10, 30)"
