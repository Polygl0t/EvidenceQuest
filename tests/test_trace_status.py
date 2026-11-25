"""A clean agent finish must only count as `success` when a correct answer was given."""

from types import SimpleNamespace

import pytest

from evidencequest import utils


def _run_trace(monkeypatch, output):
    class FakeAgent:
        def __init__(self, *args, **kwargs):
            self.memory = SimpleNamespace(steps=[], get_full_steps=lambda: [])

        def run(self, prompt, return_full_result=False):
            return SimpleNamespace(output=output, state="success", token_usage=None)

    monkeypatch.setattr(utils, "CodeAgent", FakeAgent)
    row = {"id": "t1", "prompt": "p", "ground_truth": "11692", "answer_type": "integer"}
    return utils.execute_single_trace(
        row,
        model=None,
        prompt_templates={"system_prompt": ""},
        max_steps=5,
        executor_timeout=None,
        tools=[],
    )


@pytest.mark.parametrize(
    ("output", "status", "answer_match"),
    [
        (None, utils.TRACE_STATUS_FAIL, None),
        ("11692", utils.TRACE_STATUS_SUCCESS, True),
        ("1", utils.TRACE_STATUS_FAIL, False),
    ],
)
def test_status_requires_a_correct_answer(monkeypatch, output, status, answer_match):
    trace = _run_trace(monkeypatch, output)
    assert trace.status == status
    assert trace.answer_match is answer_match


def test_missing_answer_records_an_error(monkeypatch):
    trace = _run_trace(monkeypatch, None)
    assert "without a final answer" in trace.error


@pytest.mark.parametrize("timeout", [120, None])
def test_executor_timeout_reaches_the_code_executor(monkeypatch, timeout):
    seen = {}

    class FakeAgent:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)
            self.memory = SimpleNamespace(steps=[], get_full_steps=lambda: [])

        def run(self, prompt, return_full_result=False):
            return SimpleNamespace(output="1", state="success", token_usage=None)

    monkeypatch.setattr(utils, "CodeAgent", FakeAgent)
    row = {"id": "t1", "prompt": "p", "ground_truth": "1", "answer_type": "integer"}
    utils.execute_single_trace(
        row,
        model=None,
        prompt_templates={"system_prompt": ""},
        max_steps=5,
        executor_timeout=timeout,
        tools=[],
    )
    assert seen["executor_kwargs"] == {"timeout_seconds": timeout}
