"""Tests for the smolagents compatibility shims in `evidencequest.patches`."""

from smolagents.models import ChatMessage, LiteLLMModel

from evidencequest import patches


def _completion_kwargs(model, model_id):
    return model._prepare_completion_kwargs(
        messages=[ChatMessage(role="user", content="hi")],
        stop_sequences=["Observation:"],
        model=model_id,
    )


def test_stop_dropped_for_model_missing_from_smolagents_list():
    # `gpt-6-luna` accepts no `stop`, but smolagents' hard-coded pattern only
    # covers o3/o4/gpt-5/grok, so the unpatched model still sends it.
    model_id = "openai/gpt-6-luna"
    assert "stop" in _completion_kwargs(LiteLLMModel(model_id=model_id), model_id)
    kwargs = _completion_kwargs(patches._PatchedLiteLLMModel(model_id=model_id), model_id)
    assert "stop" not in kwargs


def test_stop_kept_for_model_that_accepts_it():
    model_id = "openai/gpt-4o"
    kwargs = _completion_kwargs(patches._PatchedLiteLLMModel(model_id=model_id), model_id)
    assert kwargs["stop"] == ["Observation:"]


def test_stop_dropped_for_models_on_smolagents_list():
    model_id = "openai/o3"
    kwargs = _completion_kwargs(patches._PatchedLiteLLMModel(model_id=model_id), model_id)
    assert "stop" not in kwargs


def test_unknown_model_assumed_to_support_stop():
    # Self-hosted aliases have no LiteLLM metadata; keep smolagents' behaviour.
    assert patches._litellm_supports_param("some-unmapped-model", "stop") is True
