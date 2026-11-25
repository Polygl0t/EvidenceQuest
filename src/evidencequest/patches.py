"""
Patches and compatibility shims for smolagents + vLLM interoperability.

These patches address known issues in smolagents 1.26.0 when used with
newer versions of vLLM (>= 0.11), and its stale list of API models that
reject the `stop` parameter.

They should not be necessary in future smolagents releases that fix the
following issues:
    - https://github.com/huggingface/smolagents/issues/2417
    - https://github.com/huggingface/smolagents/issues/2417
    - https://github.com/huggingface/smolagents/issues/2464
"""

import functools
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from smolagents.models import LiteLLMModel, VLLMModel


class _PatchedVLLMModel(VLLMModel):
    """VLLMModel patch that fixes generation-time sampling-parameter handling.

    smolagents 1.26.0 forwards unrecognized kwargs (such as `max_tokens`)
    straight into `vllm.LLM.generate()`, which rejects them and crashes
    the run.

    This subclass keeps the requested generation settings working by:

    * storing `max_tokens`, `temperature`, `top_p` and `top_k`
      separately (so they never land in `self.kwargs` and leak into
      `LLM.generate()`),
    * injecting `max_tokens` and `temperature` into each `generate()`
      call so the `SamplingParams` built by smolagents honours them,
    * temporarily wrapping `vllm.SamplingParams` to inject
      `top_p`/`top_k` (which smolagents never forwards), and
    * temporarily wrapping the underlying `LLM.generate()` to drop the
      leaked sampling kwargs before vLLM sees them.

    You can see the discussion here:
    - https://github.com/huggingface/smolagents/issues/2417
    """

    def __init__(
        self,
        *args: Any,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._generation_max_tokens = max_tokens
        self._generation_temperature = temperature
        self._generation_top_p = top_p
        self._generation_top_k = top_k

    def generate(self, messages, **kwargs):  # type: ignore[override]
        if self._generation_max_tokens is not None:
            kwargs.setdefault("max_tokens", self._generation_max_tokens)
        # `temperature` is the only sampling param read from the generate
        # kwargs by smolagents' SamplingParams construction.
        if self._generation_temperature is not None:
            kwargs.setdefault("temperature", self._generation_temperature)

        # smolagents never forwards `top_p`/`top_k` to SamplingParams,
        # so we inject them by wrapping the SamplingParams constructor for
        # the duration of this call.
        import vllm  # type: ignore

        original_sampling_params = vllm.SamplingParams
        extra_sampling: dict[str, Any] = {}
        if self._generation_top_p is not None:
            extra_sampling["top_p"] = self._generation_top_p
        if self._generation_top_k is not None:
            extra_sampling["top_k"] = self._generation_top_k

        def _sampling_params_with_extra(*sp_args: Any, **sp_kwargs: Any):
            for key, value in extra_sampling.items():
                sp_kwargs.setdefault(key, value)
            return original_sampling_params(*sp_args, **sp_kwargs)

        original_generate = self.model.generate

        def _generate_without_leaked_kwargs(*gen_args: Any, **gen_kwargs: Any):
            # smolagents leaks sampling kwargs into LLM.generate(); strip the
            # ones the vLLM offline engine does not accept (they are already
            # applied via SamplingParams).
            for leaked in ("max_tokens", "temperature", "top_p", "top_k"):
                gen_kwargs.pop(leaked, None)
            # Suppress vLLM's per-call "Processed prompts" tqdm progress bar,
            # which otherwise floods stderr (and leaks into captured error
            # messages).
            gen_kwargs.setdefault("use_tqdm", False)
            return original_generate(*gen_args, **gen_kwargs)

        vllm.SamplingParams = _sampling_params_with_extra
        self.model.generate = _generate_without_leaked_kwargs
        try:
            return super().generate(messages, **kwargs)
        finally:
            self.model.generate = original_generate
            vllm.SamplingParams = original_sampling_params


def _ensure_vllm_tokenizer_compat() -> None:
    """Restore the legacy `vllm.transformers_utils.tokenizer` import path.

    smolagents 1.26.0 imports `get_tokenizer` from
    `vllm.transformers_utils.tokenizer`, but vLLM >= ~0.11 moved that
    function to `vllm.tokenizers`. When running against the newer vLLM we
    register an alias module so the import keeps working without pinning
    an older vLLM build.

    You can see the discussion here:
    - https://github.com/huggingface/smolagents/issues/2417
    """
    import importlib
    import sys
    import types

    legacy_path = "vllm.transformers_utils.tokenizer"
    if legacy_path in sys.modules:
        return
    try:
        importlib.import_module(legacy_path)
        return  # Legacy path already exists on this vLLM version.
    except ModuleNotFoundError:
        pass

    try:
        from vllm.tokenizers import cached_get_tokenizer, get_tokenizer
    except Exception as exc:
        print(f"Could not set up vLLM tokenizer compatibility shim: {exc}")
        return

    shim = types.ModuleType(legacy_path)
    shim.get_tokenizer = get_tokenizer
    shim.cached_get_tokenizer = cached_get_tokenizer
    sys.modules[legacy_path] = shim
    print(f"🩹 Applied vLLM tokenizer compatibility shim ({legacy_path} -> vllm.tokenizers).")


def _patch_smolagents_execution_timeout() -> None:
    """Patch smolagents' code-execution timeout to never deadlock the run.

    `smolagents.local_python_executor.timeout()` (1.26.0) wraps each code
    step in `with ThreadPoolExecutor(max_workers=1) as executor:` and calls
    `future.result(timeout=timeout_seconds)`.  If the wrapped call never
    returns, e.g., a hung network request from `DuckDuckGoSearchTool` /
    `WikipediaSearchTool` (no internet egress on some compute nodes, DNS
    hang, upstream rate limiting, ...) or literally an LLM-generated
    infinite loop, `future.result()` correctly raises after
    *timeout_seconds*, but the surrounding `with` block still calls
    `executor.shutdown(wait=True)` on exit. Since the leaked worker thread
    can never be killed and never returns, `shutdown(wait=True)` blocks
    *forever*, silently freezing the whole job with zero further log
    output.

    This patches the module-level `timeout` decorator (referenced by name
    at call time inside `LocalPythonExecutor.__call__`, so replacing the
    module attribute here takes effect immediately) to call
    `executor.shutdown(wait=False)` instead, so a stuck call can no longer
    block per-example progress.

    You can see the discussion here:
    - https://github.com/huggingface/smolagents/issues/2464
    """
    import smolagents.local_python_executor as _lpe

    def _non_deadlocking_timeout(timeout_seconds: int):
        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any):
                executor = ThreadPoolExecutor(max_workers=1)
                future = executor.submit(func, *args, **kwargs)
                try:
                    return future.result(timeout=timeout_seconds)
                except FuturesTimeoutError:
                    # Do NOT block on shutdown(wait=True): the worker thread
                    # may be stuck forever on a hung network call.
                    executor.shutdown(wait=False)
                    raise _lpe.ExecutionTimeoutError(
                        f"Code execution exceeded the maximum execution time "
                        f"of {timeout_seconds} seconds"
                    ) from None

            return wrapper

        return decorator

    _lpe.timeout = _non_deadlocking_timeout


@functools.cache
def _litellm_supports_param(model_id: str, param: str) -> bool:
    """Whether LiteLLM's model metadata lists `param` for `model_id`.

    Args:
        model_id: LiteLLM model identifier, e.g. `openai/gpt-6-luna`.
        param:    OpenAI parameter name, e.g. `stop`.

    Returns:
        True when the parameter may be sent.

    The answer is cached: smolagents asks once per generation step, and the
    model table does not change while the process runs.
    """
    try:
        import litellm

        supported = litellm.get_supported_openai_params(model=model_id)
    except Exception:
        return True
    if not supported:
        return True
    return param in supported


class _PatchedLiteLLMModel(LiteLLMModel):
    """`LiteLLMModel` that asks LiteLLM which parameters the model accepts.

    smolagents 1.26.0 hard-codes the API models that reject `stop` (`o3*`,
    `o4*`, `gpt-5*` and grok — see `models.supports_stop_parameter()`).
    Reasoning models released after that list was written (e.g.
    `openai/gpt-6-luna`) fall through the check, so smolagents attaches
    `stop=["Observation:", ...]` to every step and LiteLLM rejects the whole
    call with::

        UnsupportedParamsError: openai does not support parameters: ['stop']

    Deferring to LiteLLM's own per-model metadata fixes this for every model
    and provider, without maintaining a model-name list here.  When `stop` is
    not accepted, smolagents falls back to trimming the completion at the
    first stop sequence (`remove_content_after_stop_sequences`), which is
    exactly what it already does for the models on its hard-coded list.
    """

    @property
    def supports_stop_parameter(self) -> bool:
        if not super().supports_stop_parameter:
            return False
        return _litellm_supports_param(self.model_id or "", "stop")
