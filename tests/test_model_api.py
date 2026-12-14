"""QwenInference API additions, tested with a stub engine (no GPU)."""

from src.model.main import QwenInference


class _Tok:
    pad_token = "<pad>"
    eos_token = "<eos>"

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))

    def decode(self, ids, skip_special_tokens=True):
        return " ".join("w" for _ in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + f"|think={enable_thinking}"


class _Engine:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, params):
        self.calls.append((prompts, dict(params)))
        meta = {"prompt_tokens": 3, "completion_tokens": 2}
        if isinstance(prompts, list):
            return [{"text": "PROGRAM: add(1, 2)", "meta_info": meta} for _ in prompts]
        return {"text": "ok", "meta_info": meta}


def _model():
    m = QwenInference(max_new_tokens=4096, max_model_len=16384)
    m._tokenizer = _Tok()
    m._llm = _Engine()
    return m


def test_format_prompt_accepts_messages_and_legacy_args():
    m = _model()
    legacy = m.format_prompt(system_message="S", user_message="U", enable_thinking=False)
    assert legacy == "system:S|user:U|think=False"
    chat = m.format_prompt(
        messages=[
            {"role": "system", "content": "S"},
            {"role": "user", "content": "recall?"},
            {"role": "assistant", "content": "bullets"},
            {"role": "user", "content": "Q"},
        ]
    )
    assert chat.startswith("system:S|user:recall?|assistant:bullets|user:Q")


def test_generate_text_forwards_repetition_penalty():
    m = _model()
    m.generate_text("p", max_new_tokens=8, repetition_penalty=1.1)
    assert m._llm.calls[-1][1]["repetition_penalty"] == 1.1
    m.generate_text("p", max_new_tokens=8)
    assert "repetition_penalty" not in m._llm.calls[-1][1]


def test_generate_batch_overrides_cap_and_penalty():
    m = _model()
    res = m.generate_batch(["a", "b"], cot_format=False, max_new_tokens=300, repetition_penalty=1.1)
    params = m._llm.calls[-1][1]
    assert params["max_new_tokens"] == 300 and params["repetition_penalty"] == 1.1
    assert len(res) == 2 and res[0].output_tokens == 2
    m.generate_batch(["a"], cot_format=False)
    assert m._llm.calls[-1][1]["max_new_tokens"] == 256


def test_generate_texts_batches_with_schema():
    m = _model()
    out = m.generate_texts(["a", "b", "c"], max_new_tokens=64, guided_json={"type": "object"})
    prompts, params = m._llm.calls[-1]
    assert len(prompts) == 3 and params["json_schema"] == '{"type": "object"}'
    assert out[0] == ("PROGRAM: add(1, 2)", 3, 2)
