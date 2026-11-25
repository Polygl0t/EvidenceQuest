"""Tests for context-window resolution and message trimming."""

import json

from evidencequest import utils


def test_explicit_model_max_len_wins():
    assert utils.resolve_context_window("vllm", "whatever", 4096) == 4096


def test_infers_from_local_config_file(tmp_path):
    config = {
        "model_type": "wrapper",
        "text_config": {"max_position_embeddings": 131072},
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert utils.resolve_context_window("vllm", str(tmp_path), None) == 131072


def test_infers_from_tokenizer(tmp_path):
    class FakeTokenizer:
        model_max_length = 8192

    class FakeModel:
        tokenizer = FakeTokenizer()

    # No config anywhere -> the tokenizer is the last "model object" source.
    missing = tmp_path / "missing"
    assert utils.resolve_context_window("vllm", str(missing), None, model=FakeModel()) == 8192


def test_config_beats_tokenizer():
    """A checkpoint config (40960) must win over a tokenizer that over-advertises."""

    class FakeTokenizer:
        model_max_length = 131072

    class FakeConfig:
        max_position_embeddings = 40960

    class FakeInner:
        config = FakeConfig()

    class FakeModel:
        tokenizer = FakeTokenizer()
        model = FakeInner()

    assert utils.resolve_context_window("vllm", None, None, model=FakeModel()) == 40960


def test_config_file_beats_tokenizer(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"max_position_embeddings": 40960}), encoding="utf-8"
    )

    class FakeTokenizer:
        model_max_length = 131072

    class FakeModel:
        tokenizer = FakeTokenizer()

    assert utils.resolve_context_window("vllm", str(tmp_path), None, model=FakeModel()) == 40960


def test_engine_max_model_len_beats_config_and_tokenizer():
    class FakeTokenizer:
        model_max_length = 131072

    class FakeModelConfig:
        max_model_len = 32768

    class FakeEngine:
        model_config = FakeModelConfig()

    class FakeInner:
        llm_engine = FakeEngine()
        config = type("C", (), {"max_position_embeddings": 40960})()

    class FakeModel:
        tokenizer = FakeTokenizer()
        model = FakeInner()

    assert utils.resolve_context_window("vllm", "some-id", None, model=FakeModel()) == 32768


def test_falls_back_to_default(tmp_path):
    assert (
        utils.resolve_context_window("vllm", str(tmp_path / "missing"), None)
        == utils._DEFAULT_CONTEXT_WINDOW
    )


class Msg:
    def __init__(self, role, text):
        self.role = role
        self.content = [{"type": "text", "text": text}]


def _build_conversation(steps=6, obs_chars=4000):
    messages = [Msg("system", "System prompt"), Msg("user", "New task: solve it")]
    for i in range(steps):
        messages.append(Msg("assistant", f"thought {i} " + "A" * 200))
        messages.append(Msg("tool-response", "Observation:\n" + "O" * obs_chars))
    return messages


def _count(text):
    return max(1, len(text) // 4)


def _total(messages):
    return sum(_count(utils._message_text(m)) for m in messages)


def test_no_trimming_when_under_budget():
    messages = _build_conversation(steps=1, obs_chars=100)
    before = [utils._message_text(m) for m in messages]
    out = utils.trim_messages_to_budget(messages, 10**6, _count)
    assert [utils._message_text(m) for m in out] == before


def test_trims_oldest_observations_first():
    messages = _build_conversation()
    budget = 3000
    out = utils.trim_messages_to_budget(messages, budget, _count)
    assert _total(out) <= budget
    # System prompt and task are preserved verbatim.
    assert utils._message_text(out[0]) == "System prompt"
    assert utils._message_text(out[1]).startswith("New task")
    # The most recent observation is never truncated.
    assert "O" * 100 in utils._message_text(out[-1])


def test_truncated_observation_carries_note():
    messages = _build_conversation()
    out = utils.trim_messages_to_budget(messages, 3000, _count)
    assert any("truncated to fit" in utils._message_text(m) for m in out)


def test_handles_dict_messages():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "New task"},
        {"role": "assistant", "content": "a" * 100},
        {"role": "tool-response", "content": "Observation\n" + "o" * 8000},
        {"role": "assistant", "content": "b" * 100},
        {"role": "tool-response", "content": "Observation\n" + "o" * 8000},
    ]
    out = utils.trim_messages_to_budget(messages, 1500, _count)
    assert _total(out) <= _total(messages)
    assert out[0]["content"] == "sys"


def test_install_context_trimmer_wraps_generate_once():
    calls = {}

    class FakeModel:
        def __init__(self):
            self.tokenizer = type(
                "T",
                (),
                {
                    "model_max_length": 4096,
                    "encode": lambda self, t, add_special_tokens=False: list(range(len(t) // 4)),
                },
            )()

        def generate(self, messages, *args, **kwargs):
            calls["n"] = len(messages)
            return "ok"

    model = FakeModel()
    budget = utils.install_context_trimmer(model, 4096, 1000)
    assert budget == 4096 - 1000 - utils._CONTEXT_TRIM_RESERVE
    first = model.generate
    # Installing again is a no-op (no double wrapping).
    utils.install_context_trimmer(model, 4096, 1000)
    assert model.generate is first
    assert model.generate([{"role": "user", "content": "hi"}]) == "ok"
    assert calls["n"] == 1
