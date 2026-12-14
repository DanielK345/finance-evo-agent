"""Clusters, diagnosis, playbook and retrieval (no model needed)."""

from src.ace.clusters import ClusterSet
from src.ace.diagnosis import diagnose
from src.ace.playbook import Playbook
from src.ace.retrieval import BulletRetriever, HashingEmbedder, bm25_scores
from src.ace.text import rule_ops, tokenize, trigger_of, word_jaccard
from src.strategy.models import RetrievalConfig


def test_vietnamese_tokens_and_triggers():
    toks = tokenize("Tốc độ TĂNG TRƯỞNG doanh thu")
    assert "tăng" in toks and "tăng_trưởng" in toks
    rule = "Khi tính tốc độ tăng trưởng, dùng subtract(mới, cũ), divide(#0, cũ)."
    assert trigger_of(rule) == "tính tốc độ tăng trưởng"
    assert rule_ops(rule) == [("subtract", ["mới", "cũ"]), ("divide", ["#0", "cũ"])]
    assert word_jaccard(rule, rule) == 1.0


def test_cluster_assignment():
    cs = ClusterSet.load()
    assert cs.assign("Doanh thu tăng trưởng bao nhiêu?", "subtract(5, 4), divide(#0, 4)") == "C01_pct_change"
    assert cs.assign("Mảng A chiếm bao nhiêu phần trăm tổng?", "divide(1, 4)") == "C02_ratio_share"
    assert cs.assign("Tỷ lệ nợ trên vốn?", "divide(1, 4)") == "C03_ratio_other"
    assert cs.assign("Lãi ròng cao nhất?", "table_max(Lãi ròng, none)") == "C07_table_extreme"
    assert cs.assign("Trung bình hàng X?", "table_average(X, none)") == "C08_table_mean_sum"
    assert cs.assign("?", "subtract(1, 2), add(#0, 3)") == "C14_misc_other"


def test_diagnosis_rules():
    g = "subtract(500, 450), divide(#0, 450)"
    assert diagnose(None, None, g, 0.111) == "no_program"
    assert diagnose("divide(1, 0)", None, g, 0.111) == "exec_fail"
    assert diagnose("subtract(450, 500), divide(#0, 450)", -0.1111, g, 0.1111) == "sign_error"
    assert diagnose("subtract(500, 450), divide(#0, 4.5)", 11.11, g, 0.1111) == "magnitude_error"
    assert diagnose("subtract(500, 450)", 50.0, g, 0.111) == "missed_step"
    assert diagnose("subtract(500, 450), divide(#0, 450), add(#1, 1)", 1.5, g, 0.111) == "extra_step"
    assert diagnose("subtract(500, 400), divide(#0, 400)", 0.25, g, 0.111) == "wrong_direct_value"
    assert diagnose("divide(500, 450), add(#0, 1)", 2.11, g, 0.111) == "wrong_operation"
    assert diagnose("table_max(x, none), divide(#0, 2)", 3.0, g, 0.111) == "wrong_aggregate"


def test_playbook_add_tags_save_load(tmp_path):
    pb = Playbook.empty(max_bullets=30)
    b = pb.add("Khi tính tăng trưởng, dùng subtract(mới, cũ), divide(#0, cũ).", "pg", cluster="C01_pct_change")
    assert b.id == "pg-00001" and b.value == 0.5
    pb.apply_tags([{"id": "pg-00001", "tag": "helpful"}, {"id": "zz", "tag": "harmful"}])
    assert pb.get("pg-00001").helpful == 1
    pb.save(tmp_path)
    assert "[pg-00001]" in (tmp_path / "playbook.md").read_text(encoding="utf-8")
    pb2 = Playbook.load(tmp_path)
    assert pb2.get("pg-00001").helpful == 1 and pb2.counters["pg"] == 1
    assert pb2.add("Khi x, dùng add(a, b), divide(#0, 2).", "pg").id == "pg-00002"


def test_section_balance_rule():
    pb = Playbook.empty()
    for i in range(8):
        pb.add(f"Khi điều kiện {i}, dùng add(a, b), divide(#0, 2).", "pg")
    assert pb.choose_section("pg") != "pg"


def test_bm25_prefers_matching_bullet():
    s = bm25_scores("tốc độ tăng trưởng doanh thu", ["Khi tính tăng trưởng doanh thu", "Khi lấy giá trị cao nhất"])
    assert s[0] > s[1]


def test_retrieval_tiers_and_counts():
    pb = Playbook.empty()
    texts = [
        "Khi tính tốc độ tăng trưởng, dùng subtract(mới, cũ), divide(#0, cũ).",
        "Khi hỏi tỷ trọng trong tổng, dùng add(a, b), divide(a, #0).",
        "Khi hỏi khoảng biến động, dùng table_max(hàng, none), table_min(hàng, none), subtract(#0, #1).",
    ]
    for t in texts:
        pb.add(t, "pg")
    cfg = RetrievalConfig(enabled=True, max_bullets=2)
    r = BulletRetriever(HashingEmbedder())
    got = r.retrieve("Doanh thu tăng trưởng bao nhiêu phần trăm?", pb, cfg, update_counts=True)
    assert len(got) == 2 and got[0].id == "pg-00001" and got[0].uses == 1
    pb.get("pg-00003").tier = 1
    got = r.retrieve("Doanh thu tăng trưởng?", pb, RetrievalConfig(enabled=True))
    assert got[0].id == "pg-00003"  # Tier 1 first
    assert r.retrieve("x", pb, RetrievalConfig(enabled=False)) == []
