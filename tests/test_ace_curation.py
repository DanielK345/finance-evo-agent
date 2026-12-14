"""Quality gate (every check), reflector prompt/parse, curator stages."""

import pytest

from src.ace.clusters import ClusterSet
from src.ace.config import load_config
from src.ace.curator import Candidate, Curator
from src.ace.fake import FakeModel
from src.ace.gate import quality_gate
from src.ace.playbook import Playbook
from src.ace.reflector import InnerReflector, ReflectCase, build_reflect_prompt, parse_reflection
from src.ace.runner import Item, Prediction

CFG = load_config()
GOOD = "Khi tính tốc độ tăng trưởng doanh thu, dùng subtract(giá_trị_mới, giá_trị_cũ), divide(#0, giá_trị_cũ)."


def gate(rule, pb=None):
    return quality_gate(rule, pb, CFG.gate)


def test_gate_accepts_good_rule():
    assert gate(GOOD)[0]
    assert gate("Khi hỏi trung bình ba năm, dùng add(v1, v2), add(#0, v3), divide(#1, 3).")[0]
    assert gate("Khi hỏi tỷ trọng khi tổng chưa có sẵn, dùng add(phần_1, phần_2), divide(phần_1, #0).")[0]
    assert gate("Khi số liệu là triệu đồng mà câu hỏi hỏi tỷ đồng, dùng divide(giá_trị, 1000), add(#0, phần_khác).")[0]


@pytest.mark.parametrize(
    "rule,check",
    [
        ("Khi x, add(a, b).", "length"),
        ("Khi gặp trường hợp này thì hãy làm như sau cho cẩn thận nhé bạn.", "vagueness"),
        ("Khi tính doanh thu, hãy xác định các giá trị liên quan rồi dùng add(a, b), divide(#0, 2).", "vagueness"),
        ("Khi tính tăng trưởng năm 2021, dùng subtract(mới, cũ), divide(#0, cũ).", "leakage"),
        ("Khi tính doanh thu, dùng subtract(7758, 7523), divide(#0, 7523) cho đúng.", "leakage"),
        ("Khi tính tăng trưởng của Công ty PVT, dùng subtract(mới, cũ), divide(#0, cũ).", "leakage"),
        ("Khi tính tăng trưởng doanh thu HPG, dùng subtract(mới, cũ), divide(#0, cũ).", "leakage"),
        ("Khi tính tăng trưởng doanh thu, chỉ dùng subtract(giá_trị_mới, giá_trị_cũ) thôi.", "dsl"),
        ("Khi tính tăng trưởng doanh thu, dùng subtract(mới, cũ), divide(#1, cũ).", "dsl"),
        ("Khi tính tỷ lệ doanh thu, dùng divide(a, const_100), add(#0, b).", "dsl"),
        ("Khi tính phần trăm doanh thu, dùng divide(phần, tổng), multiply(#0, 100).", "bad_pattern"),
        ("Khi tính trung bình doanh thu, dùng add(tổng, 3), divide(#0, 3).", "bad_pattern"),
        ("Khi tính tỷ lệ doanh thu, dùng subtract(a, b), divide(#0, 2.5).", "leakage"),
        ("Khi tính tỷ lệ doanh thu, dùng subtract(a, b), divide(#0, 37).", "denominator"),
        ("Khi tính tốc độ tăng trưởng doanh thu, dùng subtract(giá_trị_mới, giá_trị_cũ), divide(#0, giá_trị_mới).", "synthetic"),
        ("Khi tính trung bình doanh thu, dùng add(v1, v2), add(#0, v3), divide(#1, 2).", "synthetic"),
        ("Khi hỏi tỷ trọng của mảng trong doanh thu, dùng subtract(tổng, phần), divide(#0, tổng).", "synthetic"),
    ],
)
def test_gate_rejections(rule, check):
    ok, name, reason = gate(rule)
    assert not ok and name == check, (name, reason)


def test_gate_duplicate():
    pb = Playbook.empty()
    pb.add(GOOD, "pg")
    ok, name, _ = gate(GOOD.replace("doanh thu", "lợi nhuận"), pb)
    assert not ok and name == "duplicate"


def _case(diagnosis="wrong_direct_value", feedback=None):
    item = Item(qid="q1", question="Doanh thu tăng trưởng bao nhiêu phần trăm?", context="x" * 2000, table=[],
                gold_program="subtract(500, 450), divide(#0, 450)", gold_val=0.111, n_steps=2,
                family="PCT_CHANGE", cluster="C01_pct_change")
    pred = Prediction(qid="q1", program="subtract(500, 450), divide(#0, 500)", value=0.1, ea=False, pa=False,
                      outcome="wrong_reasoning", raw="")
    return ReflectCase(item=item, pred=pred, diagnosis=diagnosis, retrieved=["[pg-00001] Khi a, dùng add(x, y)."],
                       feedback=feedback)


def test_reflect_prompt_has_cluster_hints_and_truncated_context():
    cs = ClusterSet.load()
    p = build_reflect_prompt(_case(feedback={"reason": "gate", "previous": "R"}), Playbook.empty(), cs, CFG.reflector)
    assert "Cụm (cluster): C01_pct_change" in p and "Mẫu đúng của cụm:" in p
    assert "x" * 601 not in p and "Lần thử trước bị loại" in p and "[pg-00001]" in p


def test_parse_reflection_variants():
    assert parse_reflection('{"new_strategy": " Khi  a ", "error_type": "x"}')["new_strategy"] == "Khi a"
    assert parse_reflection('<think>..</think> noise {"new_strategy": "Khi b"} tail')["new_strategy"] == "Khi b"
    assert parse_reflection("not json") is None


def test_reflector_fake_backend_logs(tmp_path):
    cs = ClusterSet.load()
    cfg = load_config(overrides={"reflector": {"backend": "fake"}}).reflector
    r = InnerReflector(cfg, model=FakeModel({}), log_path=tmp_path / "calls.jsonl")
    out = r.reflect([build_reflect_prompt(_case(), Playbook.empty(), cs, cfg)], [{"qid": "q1"}])
    assert out[0]["new_strategy"].startswith("Khi")
    assert gate(out[0]["new_strategy"])[0], gate(out[0]["new_strategy"])
    assert (tmp_path / "calls.jsonl").exists() and r.stats()["calls"] == 1


def test_curator_quarantine_quota_ab_dedup(tmp_path):
    cs = ClusterSet.load()
    cur = Curator(CFG, cs, log_path=tmp_path / "curator.jsonl")
    pb = Playbook.empty()
    cand = Candidate(rule=GOOD, cluster="C01_pct_change", diagnosis="wrong_direct_value", step=10)
    assert cur.precheck(cand, pb)[0]
    bad = Candidate(rule="Khi x, add(a, b).", cluster="C01_pct_change", diagnosis="x", step=11)
    ok, stage, _ = cur.precheck(bad, pb)
    assert not ok and stage == "gate"
    cur.log(bad, stage, False, "gate")
    assert cur.precheck(Candidate(rule=bad.rule, cluster="C01_pct_change", diagnosis="x", step=50), pb)[1] == "quarantine"
    cur.insert(cand, pb)
    pb.add("Khi tính tăng trưởng lợi nhuận, dùng divide(giá_trị_mới, giá_trị_cũ), subtract(#0, 1).", "pg",
           cluster="C01_pct_change")
    assert cur.precheck(Candidate(rule=GOOD, cluster="C01_pct_change", diagnosis="x", step=12), pb)[1] == "quota"
    ok, reason = cur.dedup(Candidate(rule=GOOD.replace("doanh thu", "lãi"), cluster="C04_diff", diagnosis="x"), pb)
    assert not ok

    def P(ea, pa):
        return Prediction(qid="q", program="p", value=1.0, ea=ea, pa=pa,
                          outcome={(1, 1): "correct", (1, 0): "lucky_guess", (0, 1): "exec_mismatch",
                                   (0, 0): "wrong_reasoning"}[(int(ea), int(pa))], raw="")
    without = [P(False, False)] * 10
    ok, _, m = cur.ab_decide(cand, without, [P(True, True)] + [P(False, False)] * 9, rare=False)
    assert ok and m["gain"] > 0
    ok, reason, _ = cur.ab_decide(cand, [P(True, True)] * 10, [P(True, False)] + [P(True, True)] * 9, rare=False)
    assert not ok and "lucky_guess" in reason
    ok, reason, _ = cur.ab_decide(cand, without, without, rare=False)
    assert not ok and "gain" in reason
    assert (tmp_path / "curator.jsonl").read_text(encoding="utf-8").count("\n") == 1
