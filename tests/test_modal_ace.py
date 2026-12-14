"""run_modal_ace.py without Modal: the app builds, and the remote bodies run locally with stubbed volumes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")

REPO = Path(__file__).resolve().parent.parent


class _Volume:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


@pytest.fixture
def m(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    import run_modal_ace as mod

    monkeypatch.setattr(mod, "runs", _Volume())
    monkeypatch.setattr(mod, "hf_cache", _Volume())
    monkeypatch.setattr(mod, "_enter_repo", lambda: os.chdir(REPO))
    monkeypatch.setattr(mod, "REMOTE_ROOT", str(tmp_path / "vol" / "evoace"))
    monkeypatch.setattr(mod, "LOCAL_ROOT", tmp_path / "local" / "evoace")
    return mod


def test_overrides_parse(m):
    assert m._parse_overrides("outer.T=2;data.dev_size=20") == {"outer": {"T": 2}, "data": {"dev_size": 20}}
    assert m._parse_overrides('{"outer": {"T": 1}}') == {"outer": {"T": 1}}
    assert m._parse_overrides("") == {}


def test_remote_bodies_end_to_end(m, tmp_path):
    res = m._train("t", 1, "configs/ace_vi_fake.yaml", "",
                   "outer.T=1;data.dev_size=16;data.train_slice=24;data.holdout_size=8", "abc", cache_models=False)
    assert res["status"] == "success" and "McNemar" in res["report"]
    assert json.loads(res["evolution_proof"])["status"] == "success"
    assert m.runs.commits > 0 and m.hf_cache.commits == 0

    m._show(res)
    local = tmp_path / "local" / "evoace" / "t" / "seed_1"
    assert (local / "report.md").exists() and (local / "evolution_proof.json").exists()

    c = m.collect.local("t")
    assert list(c["seeds"]) == ["seed_1"] and c["aggregate"]["n"] == 1

    e = m.evaluate_split.local("t", 1, "test", "best", 3)
    assert {"test_predictions.json", "submission.csv"} <= set(e["files"])
    e = m.evaluate_split.local("t", 1, "dev", "best", 4)
    assert json.loads(e["files"]["dev_eval_best.json"])["num_examples"] == 4


@pytest.mark.parametrize("api_secret", ["", "my-keys"])
def test_same_dependencies_locally_and_in_the_container(api_secret):
    """Modal re-imports the file remotely; a different secret count makes every container crash at startup."""
    code = (
        "import sys, modal\n"
        "modal.is_local = lambda: sys.argv[1] == 'local'\n"
        "import run_modal_ace as m\n"
        "print(len(m.secrets))\n"
    )
    counts = []
    for side, key in (("local", "sk-test"), ("remote", "")):
        env = dict(os.environ, EVOACE_API_SECRET=api_secret, DEEPSEEK_API_KEY=key)
        out = subprocess.run([sys.executable, "-c", code, side], cwd=REPO, env=env, capture_output=True, text=True)
        assert out.stdout.strip(), out.stderr
        counts.append(int(out.stdout.split()[-1]))
    assert counts[0] == counts[1] == (3 if api_secret else 2)
