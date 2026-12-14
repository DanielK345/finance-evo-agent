"""DeepSeek / OpenAI-compatible reflector against a local fake server (no network), and .env loading."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.ace.config import load_config
from src.ace.dotenv import load_dotenv
from src.ace.reflector import InnerReflector, check_api_key, reflector_model_name, resolve_api

RULE = {"error_type": "wrong_formula", "root_cause": "Sai mẫu số.",
        "new_strategy": "Khi hỏi tốc độ tăng trưởng, dùng subtract(giá_trị_mới, giá_trị_cũ), divide(#0, giá_trị_cũ).",
        "bullet_tags": []}


class _Server:
    """Replies with queued (status, body) pairs and records every request body."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"])
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                       "body": json.loads(self.rfile.read(n))})
                status, body = outer.replies.pop(0) if outer.replies else (500, {})
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def _ok(content, hit=0, tin=1000, tout=100):
    return 200, {"choices": [{"message": {"content": content}}],
                 "usage": {"prompt_tokens": tin, "completion_tokens": tout,
                           "prompt_cache_hit_tokens": hit, "prompt_cache_miss_tokens": tin - hit}}


def _cfg(url, **extra):
    return load_config(overrides={"reflector": {"backend": "deepseek", "api_base": url, "workers": 2, **extra}}).reflector


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("src.ace.reflector.time.sleep", lambda s: None)


def test_deepseek_is_the_default_reflector():
    cfg = load_config().reflector
    api = resolve_api(cfg)
    assert cfg.backend == "deepseek"
    assert (api.base, api.model, api.key_env) == ("https://api.deepseek.com", "deepseek-flash", "DEEPSEEK_API_KEY")
    assert api.extra == {"thinking": {"type": "disabled"}}
    assert reflector_model_name(cfg) == "deepseek-flash"
    pro = resolve_api(load_config(overrides={"reflector": {"api_model": "deepseek-v4-pro"}}).reflector)
    assert pro.price_out > api.price_out


def test_missing_key_fails_fast(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        check_api_key(load_config().reflector)
    from src.ace.evoace import EvoACE

    cfg = load_config(overrides={"run": {"variant": "B"}, "model": {"backend": "fake"}})
    with pytest.raises(RuntimeError, match=".env"):
        EvoACE(cfg, "unused-out-dir")


def test_request_payload_cost_and_parse(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    srv = _Server([_ok(json.dumps(RULE, ensure_ascii=False), hit=600)])
    try:
        r = InnerReflector(_cfg(srv.url))
        out = r.reflect(["Câu hỏi sai ..."], [{"qid": "q1"}])
    finally:
        srv.close()
    assert out[0]["new_strategy"].startswith("Khi hỏi")
    req = srv.requests[0]
    assert req["path"] == "/chat/completions" and req["auth"] == "Bearer sk-test"
    body = req["body"]
    assert body["model"] == "deepseek-flash"
    assert body["thinking"] == {"type": "disabled"}
    assert body["response_format"] == {"type": "json_object"}
    assert "json" in body["messages"][0]["content"] + body["messages"][1]["content"]
    # 600 cache-hit + 400 miss input tokens, 100 output tokens at the peak deepseek-flash prices
    expected = (600 * 0.006 + 400 * 0.30 + 100 * 1.20) / 1e6
    assert r.stats()["cost_usd"] == round(expected, 4)
    assert r.stats()["model"] == "deepseek-flash"


def test_blank_content_is_retried_and_auth_errors_are_not(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    srv = _Server([_ok("   "), _ok(json.dumps(RULE))])
    try:
        assert InnerReflector(_cfg(srv.url)).reflect(["x"], [{}])[0] is not None
        assert len(srv.requests) == 2
    finally:
        srv.close()
    srv = _Server([(401, {"error": {"message": "Authentication Fails"}})] * 5)
    try:
        r = InnerReflector(_cfg(srv.url))
        assert r.reflect(["x"], [{}]) == [None]
        assert len(srv.requests) == 1 and r.stats()["parse_failures"] == 1
    finally:
        srv.close()


def test_thinking_mode_payload(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    srv = _Server([_ok(json.dumps(RULE))])
    try:
        InnerReflector(_cfg(srv.url, thinking="enabled", reasoning_effort="high")).reflect(["x"], [{}])
    finally:
        srv.close()
    body = srv.requests[0]["body"]
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"
    assert body["max_tokens"] >= 8192


def test_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("EVOACE_T1", raising=False)
    monkeypatch.delenv("EVOACE_T2", raising=False)
    monkeypatch.setenv("EVOACE_T3", "from-env")
    f = tmp_path / ".env"
    f.write_text('# comment\nEVOACE_T1="quoted value"\nexport EVOACE_T2=plain # note\nEVOACE_T3=from-file\nEMPTY=\n',
                 encoding="utf-8")
    loaded = load_dotenv(f)
    import os

    assert os.environ["EVOACE_T1"] == "quoted value" and os.environ["EVOACE_T2"] == "plain"
    assert os.environ["EVOACE_T3"] == "from-env"  # existing variables win
    assert set(loaded) == {"EVOACE_T1", "EVOACE_T2"}
