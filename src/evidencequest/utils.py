"""
Utilities for the EvidenceQuest evaluation harness.
"""

import contextlib
import functools
import hashlib
import importlib.resources
import io
import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import datasets
import yaml
from smolagents import CodeAgent
from smolagents.agents import EMPTY_PROMPT_TEMPLATES, PromptTemplates, populate_template
from smolagents.default_tools import (
    FinalAnswerTool,
    PythonInterpreterTool,
    VisitWebpageTool,
)
from smolagents.local_python_executor import BASE_BUILTIN_MODULES
from smolagents.memory import ActionStep, FinalAnswerStep, PlanningStep, SystemPromptStep, TaskStep
from smolagents.models import (
    LiteLLMModel,
    TransformersModel,
    VLLMModel,
)
from smolagents.monitoring import LogLevel
from smolagents.tools import Tool

from .grader import AnswerSpec, grade_answer
from .memory import MEMORY_INDEX_MARKER
from .patches import (
    _ensure_vllm_tokenizer_compat,
    _patch_smolagents_execution_timeout,
    _PatchedLiteLLMModel,
    _PatchedVLLMModel,
)

# Logger for generate_agent_traces.py and utils.py
logger = logging.getLogger("AgentTraceRecorder")

# Constants for trace completion status
TRACE_STATUS_SUCCESS = "success"
TRACE_STATUS_FAIL = "fail"

# How the agent run ended, independent of whether the answer was right.
FINISH_FINAL_ANSWER = "final_answer"  # the agent called final_answer itself
FINISH_MAX_STEPS = "max_steps"  # smolagents forced an answer after max_steps
FINISH_ERROR = "error"  # exception, interrupt or unknown state

# Default system-prompt templates shipped with the package (Brazilian Portuguese,
# like the benchmark).  Resolved relative to this file so it works regardless of
# the current working directory (e.g. when launched from a SLURM scratch directory).
DEFAULT_SYSTEM_PROMPT_FILE = Path(__file__).resolve().parent / "prompts" / "system_prompt.yaml"

# Repository root for a source checkout.  This package uses the src layout
# (`<repo>/src/evidencequest/`), so the repository root is two levels up.  Only
# meaningful for an editable install / source checkout; a wheel install should
# pass `--dataset` explicitly.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Bundled local dataset.  Used as the fallback when neither a HuggingFace Hub
# ID nor an explicit local file is available.
DEFAULT_DATA_FILE = REPO_ROOT / "data" / "eval.jsonl"

# Supported file formats for dataset loading
_FILE_FORMATS = {".jsonl": "json", ".json": "json", ".parquet": "parquet"}

# Time threshold for cleaning up old Triton cache files (in seconds)
TRITON_CACHE_CLEANUP_AGE = 3600

# Lines matching this pattern are progress-bar / framework noise written
# directly to stderr (tqdm bars, weight-loading shards, Triton bundler
# spam, ...).
_STDERR_NOISE_RE = re.compile(
    r"it/s\]|it/s,|s/it\]|\d+%\s*\|"  # tqdm progress bars
    r"|Processed prompts|Adding requests|Adding lora"  # vLLM generate bars
    r"|Loading .*shards|Loading safetensors|Capturing CUDA"  # weight loading
    r"|triton_bundler|is not empty - skipping"  # Triton bundler warnings
)


@dataclass
class TraceRecord:
    """All information recorded for a single dataset example."""

    id: str
    prompt: str
    attempt: int = 1
    ground_truth: str | None = None
    status: str = TRACE_STATUS_FAIL
    final_answer: Any = None
    finish_reason: str = FINISH_ERROR
    answer_match: bool | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str = ""
    started_at: str = ""
    ended_at: str = ""
    duration_seconds: float = 0.0
    num_steps: int = 0
    total_tokens: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class OutputManager:
    """Manages raw trace output as a single JSON array file.

    Traces are written as a proper JSON array (`[{…}, {…}]`) in
    `raw_traces/traces.json`.

    The file is always kept valid: each new trace is appended by rewriting
    the full array to a temporary file and atomically renaming it into
    place, so a crash can never leave a truncated or syntactically broken
    array behind.  Existing entries are loaded once so subsequent runs can
    resume appending to them, and duplicate `(id, attempt)` writes are
    rejected.

    Args:
        output_dir: Base directory for trace output.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._filepath = self.output_dir / "raw_traces" / "traces.json"
        self._filepath.parent.mkdir(parents=True, exist_ok=True)
        self._entries = self._load_entries(self._filepath)
        self._seen = {
            (str(entry.get("id")), int(entry.get("attempt", 1)))
            for entry in self._entries
            if isinstance(entry, dict) and entry.get("id")
        }

    @staticmethod
    def _load_entries(filepath: Path) -> list[dict[str, Any]]:
        """Load the existing JSON array, tolerating missing/corrupt files."""
        try:
            with open(filepath, encoding="utf-8") as fh:
                data = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    @property
    def entry_count(self) -> int:
        """Number of traces currently recorded (loaded + appended)."""
        return len(self._entries)

    def save_raw_trace(self, trace: TraceRecord) -> Path:
        """Append a raw trace to the consolidated JSON array file.

        Rejects duplicate `(id, attempt)` pairs and writes atomically.

        Args:
            trace: The trace record to save.

        Returns:
            Path to the file that was written to.

        Raises:
            ValueError: If `(id, attempt)` is already recorded.
        """
        key = (str(trace.id), int(trace.attempt))
        if key in self._seen:
            raise ValueError(
                f"Duplicate trace (id={trace.id}, attempt={trace.attempt}) already recorded."
            )

        data: dict[str, Any] = {
            "id": trace.id,
            "attempt": trace.attempt,
            "prompt": trace.prompt,
            "ground_truth": trace.ground_truth,
            "status": trace.status,
            "finish_reason": trace.finish_reason,
            "answer_match": trace.answer_match,
            "final_answer": trace.final_answer,
            "system_prompt": trace.system_prompt,
            "started_at": trace.started_at,
            "ended_at": trace.ended_at,
            "duration_seconds": trace.duration_seconds,
            "num_steps": trace.num_steps,
            "total_tokens": trace.total_tokens,
            "error": trace.error,
            "steps": trace.steps,
            "metadata": trace.metadata,
        }

        self._entries.append(data)
        self._seen.add(key)
        _atomic_write_json(self._filepath, self._entries)
        return self._filepath


def setup_triton_cache() -> None:
    """Setup a per-rank Triton cache directory with stale-file cleanup.

    Determines the local rank using (in order of preference):
    1. torch.distributed.get_rank() if distributed is initialized
    2. LOCAL_RANK environment variable
    3. CUDA_VISIBLE_DEVICES environment variable (comma-joined values
       replaced with hyphens)
    4. Falls back to "0"

    Creates a directory scoped to the SLURM job (if running under SLURM)
    and the determined rank, then cleans up cache files older than
    TRITON_CACHE_CLEANUP_AGE seconds.
    """
    cache_dir = os.environ.get("TRITON_CACHE_DIR", "./.cache/triton_cache")
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")

    # Determine rank: prefer torch.distributed, then env vars, then default.
    try:
        import torch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = str(torch.distributed.get_rank())
        elif "LOCAL_RANK" in os.environ:
            rank = os.environ["LOCAL_RANK"]
        elif "CUDA_VISIBLE_DEVICES" in os.environ:
            rank = os.environ["CUDA_VISIBLE_DEVICES"].replace(",", "-")
        else:
            rank = "0"
    except ImportError:
        rank = os.environ.get(
            "LOCAL_RANK",
            os.environ.get("CUDA_VISIBLE_DEVICES", "0").replace(",", "-"),
        )

    rank_cache_dir = f"{cache_dir}/{slurm_job_id}/rank_{rank}"

    os.makedirs(rank_cache_dir, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = rank_cache_dir

    # Clean up stale cache files
    try:
        current_time = time.time()
        for root, _, files in os.walk(rank_cache_dir):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    if os.path.getmtime(file_path) < current_time - TRITON_CACHE_CLEANUP_AGE:
                        os.remove(file_path)
                except OSError:
                    pass
    except Exception:
        pass


def load_dataset(
    path: str | Path = "Polygl0t/EvidenceQuest",
    split: str | None = "test",
    cache_dir: str | None = "./.cache",
) -> list[dict[str, Any]]:
    """Load a dataset from the Hub, an explicit file, or the bundled fallback.

    Resolution order:
    1. Local file        when `path` points to an existing .jsonl/.json/
                           .parquet file
    2. HuggingFace Hub   `datasets.load_dataset(path, split=split)` when
                           `path` is not a local path
    3. Bundled fallback  `data/eval.jsonl` relative to this repository

    Args:
        path:     HF Hub ID or local file path (default: `"Polygl0t/EvidenceQuest"`).
        split:    Dataset split to load (default `"test"`).
        cache_dir: Optional directory for caching dataset files.

    Returns:
        A list of dicts, each with at least `{"id", "prompt", "ground_truth"}`.

    Raises:
        ValueError: If a required column (`id`, `ground_truth`, or the prompt
            column) is missing.
        FileNotFoundError: If no dataset could be loaded from any source.
    """
    path_str = str(path)
    split = split or "test"

    dataset = None

    # 1. An explicit local file is loaded directly.
    if os.path.isfile(path_str):
        ext = Path(path_str).suffix.lower()
        fmt = _FILE_FORMATS.get(ext)
        if fmt is None:
            raise ValueError(f"Unsupported file format '{ext}'. Expected .jsonl or .parquet.")
        dataset = datasets.load_dataset(
            fmt, data_files=path_str, split="train", cache_dir=cache_dir
        )

    # 2. Otherwise, try the HuggingFace Hub, but only for non-local paths.
    #    A local directory is never passed to `datasets.load_dataset`, which
    #    would otherwise auto-scan it and load every .jsonl file inside.
    elif not os.path.isdir(path_str):
        with contextlib.suppress(Exception):
            dataset = datasets.load_dataset(path_str, split=split, cache_dir=cache_dir)

    # 3. Fallback: the bundled dataset.
    if dataset is None:
        if not DEFAULT_DATA_FILE.is_file():
            raise FileNotFoundError(
                f"Could not load dataset from '{path_str}': not found on HuggingFace Hub, "
                f"not an explicit local file, and no fallback file at '{DEFAULT_DATA_FILE}'."
            )
        dataset = datasets.load_dataset(
            "json", data_files=str(DEFAULT_DATA_FILE), split="train", cache_dir=cache_dir
        )

    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    # Validate required columns. `id` and `ground_truth` are standard fields
    # in every EvidenceQuest sample and are always expected.
    for required in ("prompt", "id", "ground_truth"):
        if required not in dataset.column_names:
            raise ValueError(
                f"Column '{required}' not found in dataset. "
                f"Available columns: {dataset.column_names}"
            )

    # Convert to list of dicts
    rows = list(dataset)

    # Normalize ids to strings so the trace id always equals the sample id.
    for r in rows:
        r["id"] = str(r["id"])
        try:
            AnswerSpec.from_row(r)  # fail fast on unparseable answer_* fields
        except ValueError as e:
            raise ValueError(f"Invalid answer schema in sample {r['id']}: {e}") from e

    # Warn about duplicate ids.
    seen: dict[str, int] = {}
    for r in rows:
        seen[r["id"]] = seen.get(r["id"], 0) + 1
    duplicates = sorted(tid for tid, count in seen.items() if count > 1)
    if duplicates:
        logger.warning(
            "⚠️  Duplicate ids detected: %d distinct id(s) shared by %d sample(s): %s. "
            "All samples will still be evaluated, but duplicate ids make resume "
            "and per-subset results unreliable.",
            len(duplicates),
            sum(seen[tid] for tid in duplicates),
            ", ".join(duplicates[:10]),
        )

    return rows


# Reproducibility helpers: run manifests, hashes, and checkpoint validation.
def _atomic_write_json(filepath: Path, data: Any) -> None:
    """Write JSON to `filepath` atomically via a temp file + rename."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp = filepath.with_name(filepath.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, filepath)


def canonical_json(obj: Any) -> str:
    """Serialize `obj` to a deterministic JSON string for hashing."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def sha256_hex(data: str | bytes) -> str:
    """SHA-256 hex digest of a string or bytes."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def hash_file(path: str | Path) -> str | None:
    """SHA-256 of a file's bytes, or None when the file is missing."""
    try:
        return sha256_hex(Path(path).read_bytes())
    except OSError:
        return None


def hash_rows(rows: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over the loaded dataset rows (in order)."""
    return sha256_hex(canonical_json(rows))


def git_info() -> dict[str, Any]:
    """Collect git revision info, degrading gracefully outside a git repo."""

    def _run(*cmd: str) -> str | None:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    commit = _run("git", "rev-parse", "HEAD")
    branch = _run("git", "rev-parse", "--abbrev-ref", "HEAD")
    dirty: bool | None = None
    if commit is not None:
        try:
            status = subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True
            ).stdout
            dirty = bool(status.strip())
        except Exception:
            dirty = None
    return {"commit": commit, "branch": branch, "dirty": dirty}


def dependency_versions() -> dict[str, str]:
    """Return the installed distribution name -> version mapping, sorted."""
    from importlib import metadata as importlib_metadata

    versions = {
        dist.metadata["Name"]: dist.version
        for dist in importlib_metadata.distributions()
        if dist.metadata.get("Name")
    }
    return dict(sorted(versions.items()))


def hardware_info() -> dict[str, Any]:
    """Collect host/hardware info for the run manifest."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch  # noqa: F401

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except ImportError:
        pass
    return info


def resolve_hf_revision(model_id: str, revision: str | None) -> str | None:
    """Resolve a HuggingFace model revision to a concrete commit SHA.

    Returns the requested revision string when it was supplied but could not
    be resolved, the repo's default-branch SHA when no revision was supplied,
    or None for non-Hub ids / lookup failures.
    """
    if "/" not in model_id:
        return None
    try:
        from huggingface_hub import HfApi

        kwargs: dict[str, Any] = {"files_metadata": False}
        if revision:
            kwargs["revision"] = revision
        info = HfApi().model_info(model_id, **kwargs)
        return getattr(info, "sha", None) or revision
    except Exception:
        return revision


def resolve_system_prompt_path(path: str | Path | None = None) -> Path:
    """Resolve the prompt template file that `load_system_prompt` would use."""
    return Path(path) if path is not None else DEFAULT_SYSTEM_PROMPT_FILE


def prompt_fingerprint(path: str | Path | None = None) -> dict[str, Any]:
    """Return `{file, sha256}` for the prompt templates in effect for a run.

    Mirrors `load_system_prompt`: the given (or packaged) YAML when it exists,
    otherwise the smolagents library default.
    """
    resolved = resolve_system_prompt_path(path)
    if resolved.exists():
        return {"file": str(resolved), "sha256": hash_file(resolved)}
    return {
        "file": None,
        "sha256": sha256_hex(canonical_json(_load_smolagents_default_prompt())),
    }


def manifest_sha256(manifest: dict[str, Any]) -> str:
    """SHA-256 over the canonical JSON of a run manifest."""
    return sha256_hex(canonical_json(manifest))


def build_run_manifest(
    *,
    cli_flags: dict[str, Any],
    model_id: str,
    model_type: str,
    revision: str | None,
    tokenizer_revision: str | None,
    dtype: str | None,
    rows: list[dict[str, Any]],
    dataset_source: str,
    split: str | None,
    prompt_file: str | None,
    prompt_hash: str | None,
    max_steps: int,
    num_tries: int,
    executor_timeout: int | None,
    seed: int | None,
    run_signature: dict[str, Any],
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the immutable run manifest recorded before evaluation starts.

    `environment` describes where the network tools are served from: `{"env": "live"}`
    (default) or, in local mode, the local server URL and the snapshot's sha256/date.
    """
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "reproducibility_override": reproducibility_override(),
        "git": git_info(),
        "dataset": {
            "source": dataset_source,
            "split": split,
            "n_rows": len(rows),
            "sha256": hash_rows(rows),
        },
        "prompts": {
            "file": prompt_file,
            "sha256": prompt_hash,
        },
        "model": {
            "type": model_type,
            "id": model_id,
            "revision": revision,
            # API (litellm) models have no Hub repo, so there is no commit to
            # resolve; skip the lookup entirely instead of making a doomed call.
            "resolved_revision": (
                None if model_type == "litellm" else resolve_hf_revision(model_id, revision)
            ),
            "tokenizer_revision": tokenizer_revision,
            "dtype": dtype,
        },
        "dependencies": dependency_versions(),
        "hardware": hardware_info(),
        "seeds": {"seed": seed},
        "budget": {
            "max_steps": max_steps,
            "num_tries": num_tries,
            "executor_timeout": executor_timeout,
        },
        "run": run_signature,
        "environment": environment or {"env": "live"},
        "cli_flags": cli_flags,
    }


def save_run_manifest(output_dir: Path, manifest: dict[str, Any]) -> Path:
    """Write the run manifest once, atomically, refusing to overwrite."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "run_manifest.json"
    if filepath.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing run manifest: {filepath} (manifests are immutable)."
        )
    _atomic_write_json(filepath, manifest)
    return filepath


def load_run_manifest(output_dir: Path) -> dict[str, Any] | None:
    """Load a previously written run manifest, if present."""
    try:
        with open(Path(output_dir) / "run_manifest.json", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def reproducibility_override() -> bool:
    """Whether the user opted out of reproducibility guarantees."""
    return os.getenv("NO_REPRODUCIBILITY_GUARANTEES", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def load_raw_trace_keys(output_dir: Path) -> set[tuple[str, int]]:
    """Return the `(id, attempt)` pairs already present in the raw traces file."""
    path = Path(output_dir) / "raw_traces" / "traces.json"
    if not path.exists():
        return set()
    try:
        with open(path, encoding="utf-8") as fh:
            traces = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return set()
    if not isinstance(traces, list):
        return set()
    keys: set[tuple[str, int]] = set()
    for trace in traces:
        if isinstance(trace, dict) and trace.get("id"):
            keys.add((str(trace["id"]), int(trace.get("attempt", 1))))
    return keys


def validate_checkpoint(output_dir: Path, current_run_signature: dict[str, Any]) -> list[str]:
    """Validate a checkpoint folder against the current run configuration.

    Returns a list of human-readable problems; an empty list means the
    checkpoint is consistent and safe to resume.
    """
    problems: list[str] = []
    run_config = _load_run_config(output_dir)
    checkpoint_run = run_config.get("run")
    if checkpoint_run is None:
        problems.append("checkpoint has no 'run' signature (pre-manifest run).")
    elif checkpoint_run != current_run_signature:
        differing = sorted(
            k
            for k in set(current_run_signature) | set(checkpoint_run)
            if checkpoint_run.get(k) != current_run_signature.get(k)
        )
        problems.append(f"run signature differs from checkpoint ({', '.join(differing)}).")

    processed = load_processed_attempts(output_dir)
    raw_keys = load_raw_trace_keys(output_dir)
    metadata_only = [
        (tid, attempt)
        for tid, attempts in processed.items()
        for attempt in attempts
        if (tid, attempt) not in raw_keys
    ]
    if metadata_only:
        problems.append(
            f"{len(metadata_only)} metadata entry(ies) lack a raw trace (e.g. {metadata_only[:3]})."
        )
    return problems


def check_dependency_pins(lockfile: str | Path | None = None) -> list[str]:
    """Compare installed package versions against `requirements.lock`.

    Returns a list of mismatch descriptions (empty when everything matches).
    """
    from importlib import metadata as importlib_metadata

    lock = Path(lockfile) if lockfile is not None else REPO_ROOT / "requirements.lock"
    if not lock.exists():
        return [f"Lock file not found: {lock}"]
    problems: list[str] = []
    with open(lock, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            name, sep, expected = line.partition("==")
            if not sep:
                continue
            name = name.strip()
            expected = expected.split("#", 1)[0].strip()
            try:
                actual = importlib_metadata.version(name)
            except importlib_metadata.PackageNotFoundError:
                problems.append(f"{name}: not installed (lock wants {expected})")
                continue
            if actual != expected:
                problems.append(f"{name}: installed {actual} != locked {expected}")
    return problems


def append_tool_calls(trace: TraceRecord, output_dir: Path) -> None:
    """Append one JSON line per tool invocation to `raw_traces/tool_calls.jsonl`.

    Records the full tool arguments and the full tool response (observation)
    so live web calls can be inspected/reproduced after the fact.
    """
    path = Path(output_dir) / "raw_traces" / "tool_calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for step in trace.steps:
            if step.get("_step_type") != "ActionStep":
                continue
            calls = step.get("tool_calls")
            if isinstance(calls, list) and calls:
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function")
                    if isinstance(fn, dict):
                        tool_name = fn.get("name")
                        arguments = fn.get("arguments")
                    else:
                        tool_name = call.get("name")
                        arguments = call.get("arguments")
                    f.write(
                        json.dumps(
                            {
                                "id": trace.id,
                                "attempt": trace.attempt,
                                "step_number": step.get("step_number"),
                                "tool": tool_name,
                                "arguments": arguments,
                                "response": step.get("observations"),
                                "error": step.get("error"),
                            },
                            ensure_ascii=False,
                            default=str,
                        )
                        + "\n"
                    )
            elif step.get("is_final_answer"):
                f.write(
                    json.dumps(
                        {
                            "id": trace.id,
                            "attempt": trace.attempt,
                            "step_number": step.get("step_number"),
                            "tool": "final_answer",
                            "arguments": None,
                            "response": step.get("action_output"),
                            "error": step.get("error"),
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )
            elif step.get("code_action"):
                f.write(
                    json.dumps(
                        {
                            "id": trace.id,
                            "attempt": trace.attempt,
                            "step_number": step.get("step_number"),
                            "tool": "python_interpreter",
                            "arguments": {"code": step.get("code_action")},
                            "response": step.get("observations"),
                            "error": step.get("error"),
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )


def _detect_device() -> str:
    """Return 'cuda' if GPU is available, otherwise 'cpu'."""
    try:
        import torch  # noqa: F401

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _resolve_dtype(dtype: str | None, model_id: str) -> str:
    """Resolve the model dtype, defaulting sensibly for older GPUs.

    Resolution order:
      1. Explicit `dtype` argument (e.g. "bfloat16" or "float16").
      2. AWQ-quantized models -> "float16".
      3. GPUs with compute capability < 8.0 (e.g. Tesla T4) -> "float16",
         since bfloat16 requires compute capability >= 8.0.
      4. Otherwise -> "bfloat16".

    Args:
        dtype:    User-specified dtype string (or None).
        model_id: The model identifier (used to detect AWQ).

    Returns:
        A dtype string accepted by Transformers/vLLM.
    """
    if dtype:
        return dtype
    if "awq" in model_id.lower():
        return "float16"
    try:
        import torch  # noqa: F401

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            if (major, minor) < (8, 0):
                return "float16"
    except Exception:
        pass
    return "bfloat16"


def build_model(
    model_type: str,
    model_id: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    max_new_tokens: int = 16384,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    dtype: str | None = None,
    apply_chat_template_kwargs: dict[str, Any] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    model_max_len: int | None = None,
    revision: str | None = None,
    tokenizer_revision: str | None = None,
    seed: int | None = None,
) -> LiteLLMModel | TransformersModel | VLLMModel:
    """Build a model instance based on the requested type.

    Args:
        model_type:  One of "litellm", "transformers", "vllm".
        model_id:    The model identifier.  Falls back to MODEL_ID env var
                     if not provided.
        api_key:     API key (for litellm).
        api_base:    API base URL (for litellm).
        max_new_tokens:  Max tokens to generate (for transformers/vllm).
        temperature: Sampling temperature (transformers/vllm).  When None the
                     model's own generation defaults are used.
        top_p:       Nucleus-sampling probability (transformers/vllm).  When
                     None the model's own generation defaults are used.
        top_k:       Top-k sampling cutoff (transformers/vllm).  When None the
                     model's own generation defaults are used.
        dtype:       Model dtype (transformers/vllm), e.g. "bfloat16" or
                     "float16".  When None, defaults to "bfloat16", except on
                     GPUs with compute capability < 8.0 (e.g. Tesla T4) and
                     AWQ models, which use "float16".
        apply_chat_template_kwargs: Extra kwargs for tokenizer apply_chat_template.
        model_kwargs:       Extra kwargs passed to the model constructor.
                           For TransformersModel these are unpacked as **kwargs.
                           For VLLMModel these are merged into model_kwargs.
        model_max_len:      Maximum model sequence length (context window) for
                            VLLMModel.  When None, vLLM uses the model's own
                            maximum supported length.
        revision:           Model revision (branch/tag/commit) to pin for
                            local models (transformers/vllm).  Recorded in
                            the run manifest.
        tokenizer_revision: Tokenizer revision to pin for vLLM models.
                            (smolagents 1.26.0 does not forward this to
                            TransformersModel; it is still recorded.)
        seed:               Random seed for local models (transformers/vllm).
                            Recorded in the run manifest.

    Returns:
        A model instance.

    Raises:
        ValueError: If the model type is unknown.
    """
    model_type = model_type.lower()

    # Collect only the explicitly-requested sampling parameters so that, when
    # left unset, the model's own generation defaults remain in effect.
    sampling_kwargs: dict[str, Any] = {}
    if temperature is not None:
        sampling_kwargs["temperature"] = temperature
    if top_p is not None:
        sampling_kwargs["top_p"] = top_p
    if top_k is not None:
        sampling_kwargs["top_k"] = top_k

    resolved_model_id = model_id or os.getenv("MODEL_ID")
    if not resolved_model_id:
        raise RuntimeError(
            "No model ID provided. Set --model-id or the MODEL_ID environment variable."
        )

    # Resolve the dtype once so both local-model branches share the same
    # logic (including the auto-fallback to float16 on older GPUs).
    dtype = _resolve_dtype(dtype, resolved_model_id)

    if model_type == "litellm":
        if not api_key:
            api_key = os.getenv("API_KEY")
            if not api_key:
                raise RuntimeError(
                    "No API key provided. Set --api-key or the API_KEY environment variable."
                )
        return _PatchedLiteLLMModel(
            model_id=resolved_model_id,
            api_key=api_key,
            api_base=api_base or os.getenv("API_BASE"),
        )

    elif model_type == "transformers":
        device = _detect_device()
        # Forward sampling params into the constructor **kwargs; they become
        # `self.kwargs` and are passed through to HF `model.generate()`.
        transformers_kwargs: dict[str, Any] = dict(model_kwargs or {})
        transformers_kwargs.update(sampling_kwargs)
        if seed is not None:
            transformers_kwargs.setdefault("seed", seed)
        # HF only applies temperature/top_p/top_k when sampling is enabled.
        if sampling_kwargs and (temperature is None or temperature > 0):
            transformers_kwargs.setdefault("do_sample", True)
        # `revision` must reach `from_pretrained` (via the `model_kwargs`
        # parameter), not the `**kwargs` that become generation kwargs.
        # smolagents 1.26.0 does not forward a tokenizer revision to
        # TransformersModel; it is still recorded in the run manifest.
        from_pretrained_kwargs: dict[str, Any] = {}
        if revision is not None:
            from_pretrained_kwargs["revision"] = revision
        logger.info(
            "📦 TransformersModel("
            "model_id=%s, torch_dtype=%s, "
            "max_new_tokens=%s, apply_chat_template_kwargs=%s, "
            "device_map=%s, model_kwargs=%s)",
            resolved_model_id,
            dtype,
            max_new_tokens,
            apply_chat_template_kwargs or {},
            device,
            transformers_kwargs,
        )
        return TransformersModel(
            model_id=resolved_model_id,
            device_map=device,
            torch_dtype=dtype,
            max_new_tokens=max_new_tokens,
            apply_chat_template_kwargs=apply_chat_template_kwargs or {},
            model_kwargs=from_pretrained_kwargs or None,
            **transformers_kwargs,
        )

    elif model_type == "vllm":
        setup_triton_cache()
        _ensure_vllm_tokenizer_compat()
        device = _detect_device()
        vlm_kwargs: dict[str, Any] = {
            "tensor_parallel_size": 1,
            "dtype": dtype,
            # Set to False to disable the "Loading safetensors checkpoint shards" tqdm bar.
            "use_tqdm_on_load": True,
        }
        if device == "cuda":
            try:
                import torch  # noqa: F401

                gpu_count = torch.cuda.device_count()
                vlm_kwargs["tensor_parallel_size"] = gpu_count
            except Exception:
                pass
        if model_kwargs:
            vlm_kwargs.update(model_kwargs)
        if revision is not None:
            vlm_kwargs["revision"] = revision
        if tokenizer_revision is not None:
            vlm_kwargs["tokenizer_revision"] = tokenizer_revision
        if seed is not None:
            vlm_kwargs.setdefault("seed", seed)
        if model_max_len is not None:
            vlm_kwargs["max_model_len"] = model_max_len
        logger.info(
            "📦 VLLMModel("
            "model_id=%s, torch_dtype=%s, "
            "max_new_tokens=%s, apply_chat_template_kwargs=%s, "
            "device_map=%s, model_kwargs=%s, sampling=%s)",
            resolved_model_id,
            dtype,
            max_new_tokens,
            apply_chat_template_kwargs or {},
            device,
            vlm_kwargs,
            sampling_kwargs,
        )
        return _PatchedVLLMModel(
            model_id=resolved_model_id,
            model_kwargs=vlm_kwargs,
            apply_chat_template_kwargs=apply_chat_template_kwargs or {},
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    else:
        raise ValueError(
            f"Unknown model type: '{model_type}'. Choose from: litellm, transformers, vllm"
        )


def _load_smolagents_default_prompt() -> dict[str, Any]:
    """Load the original code_agent.yaml prompt templates from the smolagents library.

    This is the same default that CodeAgent uses internally when no
    prompt_templates are provided.

    Returns:
        A PromptTemplates-compatible dict.
    """
    text = importlib.resources.files("smolagents.prompts").joinpath("code_agent.yaml").read_text()
    return yaml.safe_load(text)


def load_system_prompt(path: str | Path | None = None) -> dict[str, Any]:
    """Load prompt templates from a YAML file.

    By default, loads the packaged prompt template,
    `src/evidencequest/prompts/system_prompt.yaml`, or the user-provided `path`.
    If that file cannot be found, falls back to smolagents' built-in
    `code_agent.yaml`.

    Args:
        path: Path to a YAML file with prompt templates.  Defaults to
              `src/evidencequest/prompts/system_prompt.yaml`.

    Returns:
        A PromptTemplates-compatible dict.
    """
    resolved = resolve_system_prompt_path(path)
    if resolved.exists():
        with open(resolved, encoding="utf-8") as f:
            templates = yaml.safe_load(f)
        logger.info(f"📋 System prompt loaded from: {resolved}")
        return templates

    # Fall back to smolagents' library default when the prompt file is
    # missing from either the specified path or its default location.
    logger.warning(
        "⚠️  System prompt file not found: %s. Falling back to smolagents.prompts/code_agent.yaml",
        resolved,
    )
    return _load_smolagents_default_prompt()


# Answer grading has moved to `src/evidencequest/grader.py` (typed answer
# schemas).  The legacy grader combined a global 1% numeric tolerance with
# bidirectional substring containment, which accepted wrong answers (e.g. "5"
# for gold "15").  It is replaced by `grader.grade_answer` (imported above),
# which grades each item against its own typed answer schema (`AnswerSpec`).


def append_metadata_entry(
    trace: TraceRecord,
    output_dir: Path,
) -> None:
    """Append a one-line JSON record to metadata.jsonl.

    Args:
        trace:      The trace record.
        output_dir: Base output directory.
    """
    metadata_path = output_dir / "metadata.jsonl"
    entry: dict[str, Any] = {
        "id": trace.id,
        "attempt": trace.attempt,
        "status": trace.status,
        "finish_reason": trace.finish_reason,
        "answer_match": trace.answer_match,
        "num_steps": trace.num_steps,
        "total_tokens": trace.total_tokens,
        "duration_seconds": trace.duration_seconds,
        "error": trace.error,
    }
    # Off-loaded memory (context that was evicted from the prompt, plus how
    # often the agent read it back).  Only present when memory off-loading ran.
    memory = trace.metadata.get("memory") if isinstance(trace.metadata, dict) else None
    if isinstance(memory, dict):
        entry["memory_blocks"] = int(memory.get("blocks") or 0)
        entry["memory_chars_spilled"] = int(memory.get("chars") or 0)
        entry["memory_recalls"] = int(memory.get("recalls") or 0)
    with open(metadata_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_processed_ids(output_dir: Path) -> set[str]:
    """Load already-processed trace IDs from `metadata.jsonl`.

    This enables resume functionality: on a subsequent run, the script can
    skip traces whose IDs already appear in the metadata file.

    Args:
        output_dir: Base output directory containing `metadata.jsonl`.

    Returns:
        Set of trace IDs that have already been processed (may be empty).
    """
    metadata_path = output_dir / "metadata.jsonl"
    if not metadata_path.exists():
        return set()

    ids: set[str] = set()
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                trace_id = entry.get("id")
                if trace_id:
                    ids.add(trace_id)
            except (json.JSONDecodeError, KeyError):
                pass
    return ids


def load_processed_attempts(output_dir: Path) -> dict[str, set[int]]:
    """Load already-processed (task id, attempt) pairs from `metadata.jsonl`.

    This enables resume functionality when each task is run multiple times
    (`--num-tries`): a task can be partially processed, so the harness must
    know which individual attempts are already recorded rather than just
    which task ids exist.

    Metadata entries written before multi-attempt support lack an `attempt`
    field; those default to attempt 1.

    Args:
        output_dir: Base output directory containing `metadata.jsonl`.

    Returns:
        Mapping of task id to the set of attempt numbers already recorded
        (may be empty).
    """
    metadata_path = output_dir / "metadata.jsonl"
    if not metadata_path.exists():
        return {}

    attempts: dict[str, set[int]] = {}
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                trace_id = entry.get("id")
                if trace_id:
                    attempts.setdefault(trace_id, set()).add(int(entry.get("attempt", 1)))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                pass
    return attempts


def _extract_step_type(step: Any) -> str:
    """Extract a string label for the type of memory step."""
    if isinstance(step, TaskStep):
        return "TaskStep"
    elif isinstance(step, PlanningStep):
        return "PlanningStep"
    elif isinstance(step, ActionStep):
        return "ActionStep"
    elif isinstance(step, FinalAnswerStep):
        return "FinalAnswerStep"
    elif isinstance(step, SystemPromptStep):
        return "SystemPromptStep"
    else:
        return type(step).__name__


def _extract_step_token_usage(step: dict[str, Any]) -> dict[str, Any] | None:
    """Return the token-usage dict for a single memory step, if present.

    Prefers the step-level `token_usage` field (populated for every model
    step in smolagents' `get_full_steps()` output, including planning
    steps), and falls back to the usage embedded in `model_output_message`
    (the format used by older saved traces).

    Args:
        step: A single step dict from agent memory / a saved raw trace.

    Returns:
        A token-usage dict (`input_tokens`/`output_tokens`/`total_tokens`),
        or None when the step reports no usage information.
    """
    usage = step.get("token_usage")
    if not isinstance(usage, dict):
        mom = step.get("model_output_message")
        if isinstance(mom, dict):
            usage = mom.get("usage") or mom.get("token_usage")
    return usage if isinstance(usage, dict) else None


def _token_usage_total(usage: dict[str, Any]) -> int | None:
    """Extract the total token count from a token-usage dict.

    Prefers the explicit `total_tokens` field; otherwise derives it from
    `input_tokens + output_tokens`.

    Args:
        usage: Token-usage dict.

    Returns:
        Total token count, or None if the dict carries no usable numbers.
    """
    total = usage.get("total_tokens")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return int(total)
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if isinstance(input_tokens, (int, float)) and isinstance(output_tokens, (int, float)):
        return int(input_tokens) + int(output_tokens)
    return None


def _count_tokens_from_steps(steps_data: list[dict[str, Any]]) -> int:
    """Count total tokens used across all agent steps.

    Sums the actual token usage reported per step (via `token_usage`, which
    smolagents populates for every model step, including planning steps),
    and only falls back to a rough ~4-chars-per-token estimate for steps
    that carry no usage information at all.

    Args:
        steps_data: List of step dicts from agent memory.

    Returns:
        Total token count (or estimate) across all steps.
    """
    total = 0
    for step in steps_data:
        if not isinstance(step, dict):
            continue

        usage = _extract_step_token_usage(step)
        if usage is not None:
            value = _token_usage_total(usage)
            if value is not None:
                total += value
                continue

        # Fallback: estimate from the model-output content length.
        mom = step.get("model_output_message")
        if mom is None:
            continue
        content = ""
        if isinstance(mom, dict):
            c = mom.get("content", "")
            if isinstance(c, str):
                content = c
            elif isinstance(c, list):
                content = "".join(item.get("text", "") for item in c if isinstance(item, dict))
        elif isinstance(mom, str):
            content = mom

        # Rough estimate: ~4 characters per token.
        total += max(1, len(content) // 4)

    return total


def log_search_tool(env: str = "live") -> None:
    """Log which web-search backend will be used."""
    if env == "local":
        logger.info(
            "🔎 Local mode: web search answered by the local snapshot server (SerpAPI format); "
            "API keys are ignored."
        )
    elif os.getenv("SERPAPI_API_KEY"):
        logger.info(
            "🔎 Using Google Search (SerpAPI). SERPAPI_API_KEY detected. Region set to Brazil "
            "(google.com.br, Portuguese)."
        )
    else:
        logger.info("🔎 Using DuckDuckGo Search (br-pt). No SERPAPI_API_KEY found.")


# `VisitWebpageTool` truncates internally; disabled so the output cap/spill
# wrapper governs (it must see the full page in order to spill it).
_VISIT_MAX_OUTPUT_LENGTH = 10**9
# Wikipedia pages spill only above this size (larger than the global default).
_WIKIPEDIA_OUTPUT_CAP = 50000


def build_default_tools(
    timeout_seconds: int | None = None,
    allowed_tools: list[str] | None = None,
    artifact_store=None,
    output_cap_chars: int | None = None,
    artifact_spill: bool = True,
    env: str = "live",
    local_url: str | None = None,
) -> list[Tool]:
    """Build the standard set of tools for a CodeAgent.

    Includes tools available in smolagents.default_tools:
      - PythonInterpreterTool  (sandboxed Python execution)
      - FinalAnswerTool        (return the final answer)
      - web search tool        (Google Search via SerpAPI when a
                               `SERPAPI_API_KEY` is available, otherwise
                               the free DuckDuckGo search; both biased toward
                               Brazil / Portuguese)
      - VisitWebpageTool       (fetch & convert webpage to Markdown)
      - WikipediaSearchTool    (search the Portuguese Wikipedia; custom wrapper with exact-title
                                guidance, automatic title resolution and an
                                output cap)
      - ArxivSearchTool        (search arXiv preprints; custom wrapper returning
                                paper metadata and abstracts)
      - IbgeMunicipiosTool     (resolve Brazilian municipality names to IBGE codes)
      - IbgeDadosTool          (fetch IBGE census / estimate / GDP values, with
                                full provenance and state-wide rankings)
      - CrossrefSearchTool     (look up a DOI or search Crossref metadata)
      - SearchArtifactTool     (grep-like search inside a spilled output)
      - ReadArtifactTool       (read a line range of a spilled output)
      - ListArtifactsTool      (list the artifacts of the current task)

    Two capabilities are NOT controlled by `allowed_tools` and are always
    available to the CodeAgent:
      - `final_answer`         smolagents always re-adds it internally.
      - Python code execution. Anything inside <code> blocks is executed
        by the agent's built-in executor, even when the `python_interpreter`
        tool is removed.

    Args:
        timeout_seconds: Max execution time per code snippet.
        allowed_tools:   Optional list of tool names to keep.  When `None`,
                         the full tool set is returned.  When provided, only
                         tools whose `name` is listed are kept, enabling
                         tool-necessity ablations (e.g. `[]` for closed-book,
                         `["web_search", "wikipedia_search"]` for search-only).
                         `final_answer` is always retained regardless.
        artifact_store:  When given, oversized tool outputs are spilled to it and
                         the artifact retrieval tools are added.
        output_cap_chars: Cap (characters) applied to every content tool.  `None`
                         uses `artifacts.DEFAULT_TOOL_OUTPUT_MAX_CHARS`.
        artifact_spill:  When False, oversized outputs are truncated in place
                         (no files written, no retrieval tools added).
        env:             `"live"` (default) calls the real services; `"local"` serves
                         every network tool from the local snapshot server.  In local
                         mode the tool set never depends on environment keys: web search
                         is always the SerpAPI-format tool pointed at the server.
        local_url:       Base URL of the local server (required when `env="local"`).

    Returns:
        List of Tool instances.

    Raises:
        ValueError: If `allowed_tools` contains an unknown tool name.
    """
    _patch_smolagents_execution_timeout()

    from .artifacts import DEFAULT_TOOL_OUTPUT_MAX_CHARS, install_output_cap
    from .tools import (
        ArxivSearchTool,
        CrossrefSearchTool,
        IbgeDadosTool,
        IbgeMunicipiosTool,
        ListArtifactsTool,
        ReadArtifactTool,
        RegionWikipediaSearchTool,
        SearchArtifactTool,
    )

    if env not in ("live", "local"):
        raise ValueError(f"env must be 'live' or 'local', got {env!r}")
    if env == "local" and not local_url:
        raise ValueError("env='local' requires local_url (the local server's base URL).")
    base_url = local_url if env == "local" else None

    # Prefer Google Search (SerpAPI) when an API key is available, either
    # exported or loaded from the repo's `.env` file, and fall back to the
    # free DuckDuckGo search otherwise.  Local mode does not look at keys at all:
    # `ddgs` has no endpoint option, so both live backends map onto the server's
    # SerpAPI-format route.
    if env == "local":
        from .tools import RegionGoogleSearchTool

        search_tool: Tool = RegionGoogleSearchTool(
            provider="serpapi",
            region="br",
            google_domain="google.com.br",
            base_url=base_url,
        )
    elif os.getenv("SERPAPI_API_KEY"):
        from .tools import RegionGoogleSearchTool

        search_tool: Tool = RegionGoogleSearchTool(
            provider="serpapi",
            region="br",
            google_domain="google.com.br",
        )
    else:
        from .tools import RegionDuckDuckGoSearchTool

        search_tool: Tool = RegionDuckDuckGoSearchTool(region="br-pt")
    wiki_tool = RegionWikipediaSearchTool(max_chars=None, base_url=base_url)

    if env == "local":
        from .tools import LocalVisitWebpageTool

        visit_tool: Tool = LocalVisitWebpageTool(
            base_url=base_url, max_output_length=_VISIT_MAX_OUTPUT_LENGTH
        )
    else:
        visit_tool = VisitWebpageTool(max_output_length=_VISIT_MAX_OUTPUT_LENGTH)

    tools: list[Tool] = [
        PythonInterpreterTool(timeout_seconds=timeout_seconds or 120),
        FinalAnswerTool(),
        search_tool,
        # Internal truncation is disabled on the two tools that have it, so the
        # output cap below sees the *full* text and can spill it to disk.
        visit_tool,
        wiki_tool,
        ArxivSearchTool(base_url=base_url),
        IbgeMunicipiosTool(base_url=base_url),
        IbgeDadosTool(base_url=base_url),
        CrossrefSearchTool(base_url=base_url),
    ]

    # Cap every content tool's output.  When a store is available, the full
    # text of an oversized output is spilled to disk and the observation points
    # the agent at `search_artifact`/`read_artifact`; otherwise it is truncated
    # in place (the pre-artifact behaviour).
    cap = output_cap_chars if output_cap_chars is not None else DEFAULT_TOOL_OUTPUT_MAX_CHARS
    active_store = artifact_store if artifact_spill else None
    install_output_cap(
        tools,
        active_store,
        default_cap=cap,
        overrides={"wikipedia_search": _WIKIPEDIA_OUTPUT_CAP},
    )
    if artifact_spill and artifact_store is not None:
        tools.extend(
            [
                SearchArtifactTool(artifact_store),
                ReadArtifactTool(artifact_store),
                ListArtifactsTool(artifact_store),
            ]
        )

    # Tool ablations: when `allowed_tools` is given, keep only the named
    # tools so the agent can run in reduced configurations (closed-book,
    # search-only, Python-only, ...).  `final_answer` is never removed:
    # smolagents always re-adds it internally, so keeping it here makes the
    # returned list (and the run config derived from it) describe the agent's
    # real capabilities.  Python code execution is likewise always available
    # via <code> blocks, but it is not part of this tool list (see
    # serialize_tools, which records it explicitly).
    if allowed_tools is not None:
        allowed = set(allowed_tools)
        known = {tool.name for tool in tools}
        unknown = sorted(allowed - known)
        if unknown:
            raise ValueError(
                f"Unknown tool name(s): {', '.join(unknown)}. "
                f"Valid names: {', '.join(sorted(known))}."
            )
        tools = [tool for tool in tools if tool.name in allowed or tool.name == "final_answer"]

    return tools


# Fallback context window when it cannot be inferred from the model.
_DEFAULT_CONTEXT_WINDOW = 32768
# Input tokens kept free on top of `max_new_tokens` to absorb tokenizer drift.
_CONTEXT_TRIM_RESERVE = 512


def _max_position_embeddings(config) -> int | None:
    """Best-effort context window from an HF config object (incl. nested text_config)."""
    if config is None:
        return None
    for container in (getattr(config, "text_config", None), config):
        if container is None:
            continue
        for attr in ("max_position_embeddings", "n_positions", "seq_length", "max_sequence_length"):
            value = getattr(container, attr, None)
            if isinstance(value, int) and 0 < value < 10**9:
                return value
    return None


def _max_position_embeddings_from_file(model_id: str) -> int | None:
    """Read `config.json` next to a local model path (no transformers import needed)."""
    try:
        config_path = Path(model_id) / "config.json"
        if not config_path.is_file():
            return None
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for container in (data.get("text_config"), data):
        if isinstance(container, dict):
            for key in (
                "max_position_embeddings",
                "n_positions",
                "seq_length",
                "max_sequence_length",
            ):
                value = container.get(key)
                if isinstance(value, int) and 0 < value < 10**9:
                    return value
    return None


def resolve_context_window(
    model_type: str,
    model_id: str | None,
    model_max_len: int | None = None,
    model: Any = None,
) -> int:
    """Resolve the model's context window (maximum number of input tokens).

    An explicit `model_max_len` always wins.  Otherwise the window is taken from
    the **model configuration**, in decreasing order of authority:

    1. the vLLM engine's `max_model_len` (what a running server actually enforces),
    2. the loaded model's HF config (`max_position_embeddings`, incl. a nested
       `text_config`),
    3. the checkpoint's `config.json` on disk (local `model_id`),
    4. `transformers.AutoConfig` (Hub id),
    5. the tokenizer's `model_max_length`,
    6. LiteLLM's model-info table,

    and finally :data:`_DEFAULT_CONTEXT_WINDOW`.
    """
    if model_max_len:
        return int(model_max_len)

    model_type = (model_type or "").lower()

    # vLLM engine: the limit the running server enforces on every request.
    with contextlib.suppress(Exception):
        engine = getattr(getattr(model, "model", None), "llm_engine", None)
        value = getattr(getattr(engine, "model_config", None), "max_model_len", None)
        if isinstance(value, int) and value > 0:
            return value

    with contextlib.suppress(Exception):
        value = _max_position_embeddings(getattr(getattr(model, "model", None), "config", None))
        if value:
            return value

    if model_id and model_type in {"vllm", "transformers"}:
        value = _max_position_embeddings_from_file(model_id)
        if value:
            return value
        # A missing local path must not trigger a slow (and futile) Hub lookup.
        model_path = Path(model_id)
        looks_local = model_path.is_absolute() or model_id.startswith((".", "~"))
        if not (looks_local and not model_path.exists()):
            with contextlib.suppress(Exception):
                from transformers import AutoConfig

                value = _max_position_embeddings(
                    AutoConfig.from_pretrained(model_id, trust_remote_code=True)
                )
                if value:
                    return value

    # Tokenizer last of the "model object" sources: it commonly over-estimates
    # the real limit (see the docstring).
    tokenizer = getattr(model, "tokenizer", None) if model is not None else None
    if tokenizer is not None:
        value = getattr(tokenizer, "model_max_length", None)
        if isinstance(value, int) and 0 < value < 10**9:
            return value

    if model_id and model_type == "litellm":
        with contextlib.suppress(Exception):
            import litellm

            info = litellm.get_model_info(model_id)
            for key in ("max_input_tokens", "max_tokens"):
                value = info.get(key)
                if isinstance(value, int) and value > 0:
                    return value

    logger.warning(
        "⚠️  Could not infer the context window for %s/%s; assuming %d tokens.",
        model_type,
        model_id,
        _DEFAULT_CONTEXT_WINDOW,
    )
    return _DEFAULT_CONTEXT_WINDOW


def _message_role(message: Any) -> str:
    """Message role as a plain string ('system', 'assistant', 'tool-response', ...)."""
    role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
    return str(getattr(role, "value", role) or "")


def _message_text(message: Any) -> str:
    """Flatten a ChatMessage/dict into its text content."""
    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text") or item.get("content") or "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        )
    return "" if content is None else str(content)


def _set_message_text(message: Any, text: str) -> None:
    """Replace a ChatMessage/dict text content, preserving non-text blocks."""
    if isinstance(message, dict):
        content = message.get("content")
    else:
        content = getattr(message, "content", None)
    if isinstance(content, list):
        non_text = [
            part
            for part in content
            if isinstance(part, dict) and part.get("type") not in (None, "text")
        ]
        new_content: Any = ([{"type": "text", "text": text}] if text else []) + non_text
    else:
        new_content = text
    if isinstance(message, dict):
        message["content"] = new_content
    else:
        message.content = new_content


def _make_token_counter(model: Any):
    """Return a `str -> int` token counter, using the model tokenizer when available."""
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "encode"):

        def _count(text: str) -> int:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                return max(1, len(text) // 4)

        return _count
    return lambda text: max(1, len(text) // 4)


def _apply_memory_index(messages: list[Any], index_text: str) -> list[Any]:
    """Append the off-loaded-memory index to the task message (idempotent)."""
    if not index_text or len(messages) < 2:
        return messages
    target = messages[1]
    base = _message_text(target)
    if MEMORY_INDEX_MARKER in base:
        base = base.split(MEMORY_INDEX_MARKER)[0].rstrip()
    _set_message_text(target, f"{base}\n\n{index_text}" if base else index_text)
    return messages


# Python builtins that would otherwise be mistaken for tool calls when
# labelling an evicted observation.
_LABEL_STOPWORDS = frozenset(
    {
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "sum",
        "min",
        "max",
        "sorted",
        "list",
        "dict",
        "set",
        "tuple",
        "range",
        "open",
        "round",
        "abs",
        "eval",
        "zip",
        "input",
        "enumerate",
        "map",
        "filter",
        "any",
        "all",
        "isinstance",
        "type",
        "super",
        "getattr",
        "setattr",
        "format",
        "join",
        "split",
        "strip",
        "replace",
        "append",
        "keys",
        "values",
        "items",
        "lower",
        "upper",
        "count",
        "index",
        "startswith",
        "endswith",
    }
)
_CALL_RE = re.compile(r"\b([a-z_][a-z0-9_]{2,})\s*\(")


def _guess_tool_names(text: str, limit: int = 2) -> list[str]:
    """Best-effort list of tool/function names called in a code block."""
    names: list[str] = []
    for match in _CALL_RE.finditer(text or ""):
        name = match.group(1)
        if name in _LABEL_STOPWORDS or name in names:
            continue
        names.append(name)
        if len(names) >= limit:
            break
    return names


def _eviction_label(messages: list[Any], index: int) -> str:
    """Tool names behind an evicted observation, for the memory index (may be "")."""
    role = _message_role(messages[index]) if 0 <= index < len(messages) else ""
    if role not in ("tool-response", "tool") or index <= 0:
        return ""
    return ", ".join(_guess_tool_names(_message_text(messages[index - 1])))


def trim_messages_to_budget(
    messages: list[Any],
    budget_tokens: int,
    count_tokens,
    note: str = "[… observation truncated to fit the model context window]",
    offloader: Any = None,
) -> list[Any]:
    """Shrink a rendered conversation to `budget_tokens` without losing information.

    Observations (tool responses) are truncated oldest-first, then other
    non-essential messages, then assistant turns; only as a last resort are the
    oldest messages dropped entirely.  The system prompt and the original task
    are always preserved, as are the most recent messages.

    When `offloader` (a :class:`memory.MemoryOffloader`) is given, an evicted
    message is not lost: its full text is written to the run's memory file and
    the message is replaced by a short digest plus a pointer to it.  A compact
    index of every off-loaded block is injected into the task message, which the
    trimmer never touches, so the pointers survive even if the messages that
    carried them are dropped.
    """
    if not budget_tokens or budget_tokens <= 0 or not messages:
        return messages

    counts = [count_tokens(_message_text(m)) for m in messages]
    total = sum(counts)
    if total <= budget_tokens:
        return messages

    n = len(messages)
    protect_head = min(2, n)  # system prompt + original task
    protect_tail = min(4, max(0, n - protect_head))
    trimmable = list(range(protect_head, n - protect_tail))

    roles = {i: _message_role(messages[i]) for i in trimmable}
    observations = [i for i in trimmable if roles[i] in ("tool-response", "tool")]
    assistants = [i for i in trimmable if roles[i] == "assistant"]
    others = [i for i in trimmable if i not in observations and i not in assistants]
    order = observations + others + assistants

    can_offload = offloader is not None and getattr(offloader, "enabled", False)
    for index in order:
        if total <= budget_tokens:
            break
        replacement = note
        if can_offload:
            replacement = offloader.offload(
                _message_text(messages[index]),
                fallback=note,
                role=roles[index],
                label=_eviction_label(messages, index),
            )
        new_tokens = count_tokens(replacement)
        freed = counts[index] - new_tokens
        if freed <= 0:
            continue
        _set_message_text(messages[index], replacement)
        counts[index] = new_tokens
        total -= freed

    if total > budget_tokens:
        drop: set[int] = set()
        for index in order:
            if total <= budget_tokens:
                break
            drop.add(index)
            total -= counts[index]
        if drop:
            messages = [m for i, m in enumerate(messages) if i not in drop]

    # The pointers must outlive the messages that carried them.
    if offloader is not None and getattr(offloader, "has_blocks", False):
        messages = _apply_memory_index(messages, offloader.index_text())

    return messages


def install_context_trimmer(
    model: Any,
    context_window: int | None,
    max_new_tokens: int | None,
    reserve_tokens: int = _CONTEXT_TRIM_RESERVE,
    offloader: Any = None,
) -> int | None:
    """Wrap `model.generate` so its input never exceeds the model context window.

    Returns the input-token budget enforced (or the previously-installed budget
    when called again).  Idempotent, so the shared model can safely be passed
    through here once per run.

    When `offloader` is given, the messages removed to fit the budget are
    spilled to the run's memory file instead of being lost; see
    :func:`trim_messages_to_budget`.
    """
    if not context_window:
        return None
    if getattr(model, "_eq_context_trimmer", False):
        return getattr(model, "_eq_context_budget", None)

    budget = int(context_window) - int(max_new_tokens or 0) - int(reserve_tokens)
    if budget <= 0:
        # `max_new_tokens` >= the window: keep at least half of it for the input.
        budget = max(1024, int(context_window) // 2)

    count_tokens = _make_token_counter(model)
    original_generate = model.generate

    @functools.wraps(original_generate)
    def _generate(messages, *args, **kwargs):
        with contextlib.suppress(Exception):  # never let trimming break a run
            messages = trim_messages_to_budget(messages, budget, count_tokens, offloader=offloader)
        return original_generate(messages, *args, **kwargs)

    model.generate = _generate
    model._eq_context_trimmer = True
    model._eq_context_budget = budget
    model._eq_context_offloader = offloader
    return budget


def execute_single_trace(
    row: dict[str, Any],
    model: LiteLLMModel | TransformersModel | VLLMModel,
    prompt_templates: dict[str, Any],
    max_steps: int,
    executor_timeout: int | None,
    attempt: int = 1,
    additional_authorized_imports: list[str] | None = None,
    extra_tools: list[Tool] | None = None,
    enable_planning: bool = False,
    code_block_opening_tag: str = "<code>",
    code_block_closing_tag: str = "</code>",
    tools: list[Tool] | None = None,
    manifest_sha256: str | None = None,
) -> TraceRecord:
    """Create a fresh CodeAgent, run one prompt, and return a TraceRecord.

    Args:
        row:                          Dataset row with 'id', 'prompt', and 'ground_truth'.
        model:                        The model instance.
        prompt_templates:             Prompt template dict (system_prompt + optional
                                      planning/managed_agent/final_answer).
        max_steps:                    Maximum agent steps.
        executor_timeout:             Timeout per code execution (seconds).
        attempt:                      1-based attempt number for this task (used
                                      when a task is run multiple times).
        additional_authorized_imports: Extra imports to allow.
        extra_tools:                  Additional tools beyond defaults.
        enable_planning:              If True, run a single planning step at the
                                      start before executing actions.
        code_block_opening_tag:       Opening tag for code blocks.
        code_block_closing_tag:       Closing tag for code blocks.
        tools:                        Pre-built tool list; when None, the default
                                      tool set is built.
        manifest_sha256:              SHA-256 of the run manifest; recorded in
                                      the trace metadata.

    Returns:
        A populated TraceRecord.
    """
    prompt = str(row["prompt"])
    trace_id = str(row["id"])
    ground_truth = row.get("ground_truth")

    # Build tools
    if tools is None:
        tools = build_default_tools(timeout_seconds=executor_timeout)
    if extra_tools:
        tools.extend(extra_tools)

    # Build authorized imports
    authorized_imports = list(BASE_BUILTIN_MODULES)
    # BASE_BUILTIN_MODULES is a set of standard library modules that are safe to import.
    # These are:
    # - "collections"
    # - "datetime"
    # - "itertools"
    # - "math"
    # - "queue"
    # - "random"
    # - "re"
    # - "stat"
    # - "statistics"
    # - "time"
    # - "unicodedata"
    if additional_authorized_imports:
        authorized_imports.extend(additional_authorized_imports)

    # Build full prompt templates
    # If the prompt_templates dict somehow lacks a system_prompt key,
    # fall back to the smolagents library default.
    _default_sp = prompt_templates.get(
        "system_prompt",
        _load_smolagents_default_prompt().get("system_prompt", ""),
    )
    full_templates: PromptTemplates = {
        **EMPTY_PROMPT_TEMPLATES,
        "system_prompt": _default_sp,
    }
    if "planning" in prompt_templates:
        full_templates["planning"] = prompt_templates["planning"]
    if "managed_agent" in prompt_templates:
        full_templates["managed_agent"] = prompt_templates["managed_agent"]
    if "final_answer" in prompt_templates:
        full_templates["final_answer"] = prompt_templates["final_answer"]

    # Build the agent
    agent = CodeAgent(
        tools=tools,
        model=model,
        prompt_templates=full_templates,
        max_steps=max_steps,
        additional_authorized_imports=authorized_imports,
        executor_kwargs={"timeout_seconds": executor_timeout},
        code_block_tags=(code_block_opening_tag, code_block_closing_tag),
        planning_interval=(max_steps + 1) if enable_planning else None,
        verbosity_level=LogLevel.OFF,  # Suppress Rich console output
    )

    # Redirect stderr to suppress smolagents/vLLM internal print()
    # noise which bypasses Python's logging framework entirely.
    started_at = datetime.now(UTC)
    error_msg: str | None = None
    final_answer: Any = None
    run_token_usage: Any = None
    state: str = TRACE_STATUS_FAIL
    finish_reason: str = FINISH_ERROR
    _stderr_capture = io.StringIO()

    try:
        sys.stderr = _stderr_capture
        result = agent.run(prompt, return_full_result=True)
        final_answer = result.output
        # smolagents sums each step's reported token_usage into the run
        # result; prefer it over re-deriving the total from the step dicts.
        run_token_usage = getattr(result, "token_usage", None)
        state = TRACE_STATUS_SUCCESS if result.state == "success" else TRACE_STATUS_FAIL
        if result.state == "success":
            finish_reason = FINISH_FINAL_ANSWER
        elif result.state == "max_steps_error":
            finish_reason = FINISH_MAX_STEPS
        if state == TRACE_STATUS_FAIL:
            # agent.run() did not raise, but also did not reach "success"
            # (e.g. it exhausted max_steps without a final answer). No
            # exception means error_msg would otherwise stay empty.
            if result.state == "max_steps_error":
                error_msg = (
                    f"Agent stopped: reached max_steps ({max_steps}) without a final answer."
                )
            else:
                error_msg = f"Agent did not finish successfully (state={result.state!r})."
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        # Try to extract any partial result from memory
        try:
            for step in reversed(agent.memory.steps):
                if isinstance(step, FinalAnswerStep):
                    final_answer = step.output
                    break
                elif isinstance(step, ActionStep) and step.is_final_answer:
                    final_answer = step.action_output
                    break
        except Exception:
            pass
    finally:
        sys.stderr = sys.__stderr__
        # Merge any stderr noise into the error message (one-liner, truncated).
        # tqdm/progress bars use carriage returns and flood the buffer, so we
        # split on both \r and \n and drop framework-noise lines; otherwise a
        # failed trace would record the vLLM progress bar instead of the real
        # error.
        stderr_text = _stderr_capture.getvalue().strip()
        if stderr_text:
            stderr_lines = [
                ln.strip()
                for ln in re.split(r"[\r\n]+", stderr_text)
                if ln.strip() and not _STDERR_NOISE_RE.search(ln)
            ]
            if stderr_lines:
                stderr_summary = " | ".join(stderr_lines[-3:])  # last 3 real lines
                error_msg = f"{error_msg} [{stderr_summary}]" if error_msg else stderr_summary

    ended_at = datetime.now(UTC)
    duration = (ended_at - started_at).total_seconds()

    # Extract steps from agent memory, keeping only the non-redundant parts of
    # each step.  smolagents stores the *full* conversation history in every
    # action step's `model_input_messages` (a strict prefix chain), so later
    # steps re-embed every earlier step.  We keep only the messages newly
    # added since the previous action step, and drop messages already recorded
    # elsewhere: the `system` message (== the trace-level `system_prompt`) and
    # the plan re-injected verbatim from the planning step.
    steps_data: list[dict[str, Any]] = []
    num_steps = 0
    try:
        raw_steps = agent.memory.get_full_steps()
        prev_full_messages: list[Any] = []
        plan_text: str | None = None
        for i, step in enumerate(agent.memory.steps):
            step_dict = raw_steps[i] if i < len(raw_steps) else {}
            step_dict["_step_type"] = _extract_step_type(step)

            if isinstance(step, PlanningStep) and isinstance(step_dict.get("plan"), str):
                plan_text = step_dict["plan"]

            if isinstance(step, ActionStep):
                full_messages = step_dict.get("model_input_messages")
                if isinstance(full_messages, list):
                    delta = full_messages
                    if prev_full_messages and full_messages[: len(prev_full_messages)] == (
                        prev_full_messages
                    ):
                        delta = full_messages[len(prev_full_messages) :]
                    step_dict["model_input_messages"] = [
                        m
                        for m in delta
                        if isinstance(m, dict)
                        and m.get("role") != "system"
                        and not (m.get("role") == "assistant" and m.get("content") == plan_text)
                    ]
                    prev_full_messages = full_messages

                # `model_output` duplicates `model_output_message.content`.
                step_dict.pop("model_output", None)

            # The nested `token_usage` duplicates the step-level `token_usage`.
            mom = step_dict.get("model_output_message")
            if isinstance(mom, dict):
                mom.pop("token_usage", None)

            steps_data.append(step_dict)
            # Count only real model action steps.  smolagents also stores
            # bookkeeping entries in memory: TaskStep, PlanningStep (when
            # enabled) and, on max-steps exhaustion, one extra ActionStep with
            # step_number == max_steps + 1.  Excluding those makes num_steps
            # match --max-steps exactly.
            if isinstance(step, ActionStep) and step.step_number <= max_steps:
                num_steps += 1
    except Exception:
        pass

    # Total tokens consumed. Prefer the accurate per-run usage reported by
    # smolagents (RunResult.token_usage) and fall back to summing the saved
    # step dicts (which also carry per-step token_usage), and only then to
    # the char-based estimate.
    if isinstance(run_token_usage, dict):
        total_tokens = _token_usage_total(run_token_usage) or 0
    elif run_token_usage is not None:
        total_tokens = int(getattr(run_token_usage, "total_tokens", 0) or 0)
    else:
        total_tokens = 0
    if not total_tokens:
        total_tokens = _count_tokens_from_steps(steps_data)

    # Evaluate against ground truth.  The answer schema is read from the row
    # (answer_type / answer_aliases / answer_units / answer_precision /
    # answer_rtol / answer_ordered) and auto-inferred from the gold answer
    # when the row carries no schema fields.  The answer is graded whenever one
    # exists (even after a forced max-steps answer) and recorded as
    # `answer_match`; `status` still requires a clean finish.
    answer_match: bool | None = None
    if ground_truth is not None and final_answer is not None:
        try:
            answer_match = grade_answer(final_answer, AnswerSpec.from_row(row))
        except Exception as grade_exc:
            # A grader crash must not discard the whole trace (steps, tokens).
            answer_match = False
            error_msg = error_msg or f"Grading failed: {type(grade_exc).__name__}: {grade_exc}"
    if state == TRACE_STATUS_SUCCESS and final_answer is None:
        # A clean finish without an answer cannot be a success.
        state = TRACE_STATUS_FAIL
        error_msg = "Agent finished without a final answer (final_answer is None)."
    elif state == TRACE_STATUS_SUCCESS and answer_match is False:
        state = TRACE_STATUS_FAIL
        error_msg = f"Answer mismatch: got {final_answer!r}, expected {ground_truth!r}."

    # Last-resort fallback: any other 'fail' path we haven't accounted for
    # above should still carry a non-empty error rather than null.
    if state == TRACE_STATUS_FAIL and not error_msg:
        error_msg = "Trace marked as failed but no error was recorded (unknown error)."

    # Build system prompt string for the trace
    system_prompt_str = full_templates.get("system_prompt", "")

    # Substitute template variables in the system prompt
    with contextlib.suppress(Exception):
        system_prompt_str = populate_template(
            system_prompt_str,
            variables={
                "tools": {t.name: t for t in tools},
                "managed_agents": {},
                "authorized_imports": str(authorized_imports),
                "custom_instructions": "",
                "code_block_opening_tag": code_block_opening_tag,
                "code_block_closing_tag": code_block_closing_tag,
            },
        )

    return TraceRecord(
        id=trace_id,
        prompt=prompt,
        attempt=attempt,
        ground_truth=str(ground_truth) if ground_truth is not None else None,
        status=state,
        finish_reason=finish_reason,
        answer_match=answer_match,
        final_answer=final_answer,
        steps=steps_data,
        system_prompt=system_prompt_str,
        started_at=started_at.isoformat(),
        ended_at=ended_at.isoformat(),
        duration_seconds=duration,
        num_steps=num_steps,
        total_tokens=total_tokens,
        error=error_msg,
        metadata={"manifest_sha256": manifest_sha256},
    )


def _load_raw_trace_token_usage(output_dir: Path) -> dict[str, list[int]]:
    """Load per-trace input/output/total token sums from the saved raw traces.

    Each step's `token_usage` corresponds to a single model generation, with
    `input_tokens` counting the full context sent at that step.  Summing the
    three fields over a trace's steps gives the tokens that trace consumed in
    total, which is what the results report averages over.

    Args:
        output_dir: Base output directory (contains `raw_traces/traces.json`).

    Returns:
        Dict with three equally-sized lists (one value per trace):
        `{"input": [...], "output": [...], "total": [...]}`.  The lists are
        empty when no usable usage information is available.
    """
    traces_path = Path(output_dir) / "raw_traces" / "traces.json"
    empty: dict[str, list[int]] = {"input": [], "output": [], "total": []}
    if not traces_path.exists():
        return empty

    try:
        with open(traces_path, encoding="utf-8") as fh:
            traces = json.load(fh)
    except (OSError, json.JSONDecodeError):
        logger.warning(
            "⚠️  Could not read raw traces from %s. Falling back to metadata token totals.",
            traces_path,
        )
        return empty

    if not isinstance(traces, list):
        return empty

    input_tokens: list[int] = []
    output_tokens: list[int] = []
    total_tokens: list[int] = []
    for trace in traces:
        if not isinstance(trace, dict):
            continue
        steps = trace.get("steps")
        if not isinstance(steps, list):
            continue
        in_sum = out_sum = tot_sum = 0
        for step in steps:
            if not isinstance(step, dict):
                continue
            usage = _extract_step_token_usage(step)
            if usage is None:
                continue
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            if isinstance(in_tok, (int, float)) and not isinstance(in_tok, bool):
                in_sum += int(in_tok)
            if isinstance(out_tok, (int, float)) and not isinstance(out_tok, bool):
                out_sum += int(out_tok)
            value = _token_usage_total(usage)
            if value is not None:
                tot_sum += value
        input_tokens.append(in_sum)
        output_tokens.append(out_sum)
        total_tokens.append(tot_sum)
    return {"input": input_tokens, "output": output_tokens, "total": total_tokens}


def _mean_std_error(values: list[float]) -> tuple[float, float]:
    """Return (sample standard deviation, standard error of the mean).

    Args:
        values: One observation per sample (e.g. one success rate per task).

    Returns:
        A `(std, std_error)` tuple; both are 0.0 for empty/single-element
        inputs.
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return 0.0, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    std = math.sqrt(variance)
    return std, std / math.sqrt(n)


# Instance attributes that capture the configured settings of the tools used
# by the harness (search provider/region, Wikipedia edition (`language`), executor
# timeout, ...).
# Secrets (e.g. `api_key`) and non-serializable internals (e.g. the
# wikipediaapi client) are deliberately excluded.
_TOOL_SETTING_ATTRS = (
    "provider",
    "region",
    "language",
    "google_domain",
    "request_timeout",
    "max_results",
    "timeout_seconds",
    "max_output_length",
    "content_type",
    "abstract_max_chars",
    "max_chars",
    "timeout",
    "mailto",
)


def serialize_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    """Serialize the agent tools and their settings for the results report.

    Produces one entry per tool with its name, the class it comes from, a
    short description and the configured settings (search region, Wikipedia
    edition, executor timeout, ...).  Only whitelisted, JSON-serializable settings are
    captured. API keys and other non-serializable internals are excluded.

    Args:
        tools: The list of tools used by the agent.

    Returns:
        A list of dicts, one per tool.
    """
    serialized: list[dict[str, Any]] = []
    for tool in tools:
        settings: dict[str, Any] = {}
        for attr in _TOOL_SETTING_ATTRS:
            if hasattr(tool, attr) and getattr(tool, attr) is not None:
                settings[attr] = getattr(tool, attr)

        description = getattr(tool, "description", "") or ""
        if description:
            # Keep just the first line, condensed, as a short summary.
            description = " ".join(description.splitlines()[0].split())[:200]

        serialized.append(
            {
                "name": getattr(tool, "name", ""),
                "class": f"{type(tool).__module__}.{type(tool).__name__}",
                "description": description,
                "settings": settings,
            }
        )

    # A CodeAgent always has `final_answer` and a built-in Python executor
    # (anything inside <code> blocks is executed), even when the harness
    # tool list is empty (--no-tools).  Record both explicitly so the
    # serialized tool list always reflects the agent's real capabilities.
    serialized_names = {entry["name"] for entry in serialized}
    if "final_answer" not in serialized_names:
        serialized.append(
            {
                "name": "final_answer",
                "class": "smolagents.default_tools.FinalAnswerTool",
                "description": "Provides the final answer. Always available.",
                "settings": {},
                "always_available": True,
            }
        )
    if "python_interpreter" not in serialized_names:
        serialized.append(
            {
                "name": "python_interpreter",
                "class": "smolagents.agents.CodeAgent (built-in executor)",
                "description": ("Executes any Python code inside <code> blocks. Always available."),
                "settings": {},
                "always_available": True,
            }
        )

    return serialized


def save_run_config(
    output_dir: Path,
    tools: list[Tool],
    model_info: dict[str, Any],
    run: dict[str, Any] | None = None,
    manifest_sha256: str | None = None,
    environment: dict[str, Any] | None = None,
) -> Path:
    """Persist the run configuration to `run_config.json` in *output_dir*.

    Records the model used (id/path plus the model-related arguments), the
    serialized tool list, the comparable run signature (`run`), and the
    SHA-256 of the immutable run manifest.  These are identical for every
    trace of a run, so this is written once per run; :func:`compute_results`
    merges them into the final `results.json`.

    Args:
        output_dir:      Base output directory.
        tools:           The list of tools used by the agent.
        model_info:      Dict describing the model and the model-related
                         arguments (e.g. `model_type`, `model_id`, `dtype`).
        run:             Comparable run signature used to validate resume
                         compatibility.
        manifest_sha256: SHA-256 of the immutable run manifest.
        environment:     Tool environment (`{"env": "live"}` or the local snapshot's
                         URL/sha256/date); omitted from the file when `None`.

    Returns:
        Path to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "run_config.json"
    config: dict[str, Any] = {
        "model": model_info,
        "tools": serialize_tools(tools),
    }
    if run is not None:
        config["run"] = run
    if manifest_sha256 is not None:
        config["manifest_sha256"] = manifest_sha256
    if environment is not None:
        config["environment"] = environment
    _atomic_write_json(filepath, config)
    return filepath


def _load_run_config(output_dir: Path) -> dict[str, Any]:
    """Read the run configuration written by :func:`save_run_config`.

    Returns `{"model": {}, "tools": []}` when the file is absent (e.g. a run
    started before run-config capture was added).

    Args:
        output_dir: Base output directory.

    Returns:
        Dict with `model` and `tools` entries.
    """
    filepath = Path(output_dir) / "run_config.json"
    try:
        with open(filepath, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {
        "model": data.get("model") if isinstance(data.get("model"), dict) else {},
        "tools": data.get("tools") if isinstance(data.get("tools"), list) else [],
        "run": data.get("run") if isinstance(data.get("run"), dict) else {},
        "manifest_sha256": data.get("manifest_sha256"),
        "environment": data.get("environment")
        if isinstance(data.get("environment"), dict)
        else None,
    }


def compute_results(
    output_dir: Path,
    num_tries: int | None = None,
) -> dict[str, Any]:
    """Compute evaluation results summary from metadata.

    Reads `metadata.jsonl` from *output_dir*.  Each task may have several
    recorded attempts (one per `--num-tries` run); the task's success rate
    is the fraction of its attempts whose answer matched the gold, and every
    task contributes one equally-weighted sample to the mean.  This makes the
    reported accuracy robust and allows standard errors (error bars) to be
    computed.

    Token statistics are taken from the saved raw traces' per-step
    `token_usage` when available, falling back to the `metadata.jsonl`
    estimates otherwise.

    Args:
        output_dir: Directory containing `metadata.jsonl`.
        num_tries:  Number of attempts per task used for this run.  When
                    None, it is inferred as the largest attempt index found
                    in the metadata (metadata written before multi-attempt
                    support has no `attempt` field, which defaults to 1).

    Returns:
        A results dict with keys:
        - `num_tries` (int): attempts per task.
        - `num_tasks` (int): number of distinct tasks with ≥1 attempt.
        - `model` (dict): the model used (id/path) and the model-related
          arguments (from `run_config.json`; empty when unavailable).
        - `tools` (list[dict]): the agent tools used and their settings
          (from `run_config.json`; empty when unavailable).
        - `run` (dict): the comparable run signature (from `run_config.json`).
        - `manifest_sha256` (str | None): SHA-256 of the run manifest.
        - `answer_accuracy` (float): **primary metric** — mean over tasks of the
          per-task answer rate, where an attempt counts when its recorded
          answer matches the gold, even if the run did not finish cleanly
          (e.g. a forced answer after max steps).  Older metadata without
          `answer_match` falls back to `status`.
        - `answer_accuracy_std_error` (float): std / sqrt(num_tasks).
        - `pass_at_k` (float): **secondary metric** — mean over tasks of the
          fraction of tasks solved in *any* of their first `k` attempts, with
          `k = min(num_tries, max recorded attempts)`.  Answers "can the model
          solve this task at all?", separating run-to-run variance (pass@k
          high, `answer_accuracy` low) from inability (both low).
        - `pass_at_k_std_error` (float): std / sqrt(num_tasks) of pass@k.
        - `pass_at_k_attempts` (int): the `k` used for `pass_at_k`.
        - `pass_at_k_curve` (dict[str, float]): pass@k for every k from 1 to
          the maximum number of recorded attempts (keys are stringified k).
        - `tasks_solved_at_least_once` (int): tasks with ≥1 correct attempt.
        - `max_steps_attempts` (int): attempts that ran out of the
          `--max-steps` budget without producing any final answer (their
          `finish_reason` is `max_steps`).  They are plain failures: a run that
          does not answer within its budget did not solve the task.  Reported
          separately so a low score can be read as answer discipline (the model
          kept searching) rather than as a retrieval failure.  Metadata
          written before `finish_reason` existed cannot be classified and is
          not counted.
        - `max_steps_rate` (float): `max_steps_attempts / total_examples`, the
          share of attempts that ran out of steps (0.0 when there are no
          attempts).
        - `steps_stats` (dict with avg/min/max)
        - `memory_offload_attempts` (int): attempts where at least one evicted
          message was off-loaded to the run's memory file.
        - `memory_blocks` (int): total number of off-loaded blocks.
        - `memory_chars_spilled` (int): total characters off-loaded (context
          that would otherwise have been deleted).
        - `memory_recalls` (int): total artifact retrievals that returned
          content from an existing artifact (a `read_artifact` with a
          non-empty range, or a `search_artifact` with at least one match),
          i.e. how often the agent actually read something back.  Failed
          lookups, empty results and `list_artifacts` are not counted.
        - `tokens_stats` (dict with `input`/`output`/`total`, each an
          avg/min/max dict): per-trace token sums averaged over all traces.
          Computed from per-step `token_usage` in the raw traces; falls back
          to per-trace `total_tokens` from metadata when raw usage is
          unavailable (input/output are then 0).
        - `total_examples` (int): total attempts recorded.
        - `total_success` (int): successful attempts.
        - `total_fail` (int): failed attempts.
        - `total_answer_correct` (int): attempts whose answer matched the gold.
    """
    metadata_path = output_dir / "metadata.jsonl"
    if not metadata_path.exists():
        logger.warning("metadata.jsonl not found. Cannot compute results.")
        return {}

    # Read every metadata entry, grouped by task id.  Old metadata written
    # before multi-attempt support has no `attempt` field; default it to 1.
    entries_by_id: dict[str, list[dict[str, Any]]] = {}
    with open(metadata_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = entry.get("id")
            if tid:
                entries_by_id.setdefault(tid, []).append(entry)

    if not entries_by_id:
        logger.warning("metadata.jsonl contains no usable entries. Cannot compute results.")
        return {}

    # Determine the number of attempts per task when not given explicitly.
    if num_tries is None:
        num_tries = 1
        for entries in entries_by_id.values():
            for entry in entries:
                with contextlib.suppress(TypeError, ValueError):
                    num_tries = max(num_tries, int(entry.get("attempt", 1)))
    num_tries = max(1, num_tries)

    # Error bars assume one equally-weighted sample per task, which only
    # holds when every task has the same number of recorded attempts.
    attempt_counts = {len(entries) for entries in entries_by_id.values()}
    if len(attempt_counts) > 1:
        logger.warning(
            "⚠️  Tasks have differing numbers of recorded attempts (%s). "
            "Standard errors assume one equally-weighted sample per task.",
            ", ".join(str(c) for c in sorted(attempt_counts)),
        )

    # Token statistics come from the saved raw traces when they carry per-step
    # `token_usage` (input/output/total per generation), summed over each
    # trace's steps.  When unavailable, fall back to the per-trace totals in
    # metadata.jsonl (input/output are then unknown).
    raw_usage = _load_raw_trace_token_usage(output_dir)
    if any(raw_usage["total"]):
        logger.info(
            "📊 Using per-trace token usage from %d trace(s) for token statistics.",
            len(raw_usage["total"]),
        )
    else:
        logger.info(
            "📊 Raw per-step token usage unavailable. Falling back to per-trace totals for token statistics."
        )

    # Aggregate every attempt, then collapse each task to one success-rate
    # sample so all tasks contribute equally to the mean and its error bars.
    all_steps: list[float] = []
    trace_tokens: list[float] = []
    all_durations: list[float] = []
    answer_rates: list[float] = []
    total_attempts = 0
    total_success_attempts = 0
    total_answer_correct = 0
    max_steps_attempts = 0
    memory_offload_attempts = 0
    memory_blocks = 0
    memory_chars_spilled = 0
    memory_recalls = 0

    def _answer_correct(entry: dict[str, Any]) -> bool:
        if "answer_match" in entry:
            return bool(entry["answer_match"])
        return entry.get("status") == TRACE_STATUS_SUCCESS

    for _tid, entries in entries_by_id.items():
        n_attempts = len(entries)
        n_success = sum(1 for e in entries if e.get("status") == TRACE_STATUS_SUCCESS)
        n_correct = sum(1 for e in entries if _answer_correct(e))
        answer_rates.append(n_correct / n_attempts if n_attempts else 0.0)

        total_attempts += n_attempts
        total_success_attempts += n_success
        total_answer_correct += n_correct

        for entry in entries:
            all_steps.append(entry.get("num_steps", 0))
            trace_tokens.append(entry.get("total_tokens", 0))
            all_durations.append(entry.get("duration_seconds", 0.0))
            if entry.get("finish_reason") == FINISH_MAX_STEPS:
                max_steps_attempts += 1
            blocks = int(entry.get("memory_blocks") or 0)
            if blocks:
                memory_offload_attempts += 1
            memory_blocks += blocks
            memory_chars_spilled += int(entry.get("memory_chars_spilled") or 0)
            memory_recalls += int(entry.get("memory_recalls") or 0)

    n_tasks = len(answer_rates)
    answer_accuracy = sum(answer_rates) / n_tasks if n_tasks else 0.0
    _, answer_std_error = _mean_std_error(answer_rates)

    # pass@k
    # `answer_accuracy` is the per-attempt answer-correct rate.  pass@k
    # answers a different question: "was the task solved in *any* of k
    # attempts?" — the right metric when attempts are independent samples and
    # the goal is to know whether the model *can* solve a task at all.  Both
    # are reported so run-to-run variance can be separated from inability.
    ordered_entries = {
        tid: sorted(entries, key=lambda e: e.get("attempt", 1))
        for tid, entries in entries_by_id.items()
    }
    max_attempts = max((len(entries) for entries in ordered_entries.values()), default=0)
    pass_at_k_curve: dict[str, float] = {}
    for k in range(1, max_attempts + 1):
        solved = [
            1.0 if any(_answer_correct(e) for e in entries[:k]) else 0.0
            for entries in ordered_entries.values()
        ]
        pass_at_k_curve[str(k)] = round(sum(solved) / len(solved), 4) if solved else 0.0

    k_used = min(num_tries, max_attempts) if max_attempts else 0
    if max_attempts:
        pass_at_k_values = [
            1.0 if any(_answer_correct(e) for e in entries[:k_used]) else 0.0
            for entries in ordered_entries.values()
        ]
    else:
        pass_at_k_values = []
    pass_at_k = sum(pass_at_k_values) / len(pass_at_k_values) if pass_at_k_values else 0.0
    _, pass_at_k_std_error = _mean_std_error(pass_at_k_values)
    tasks_solved_at_least_once = int(round(sum(pass_at_k_values)))

    # Token statistics: input/output/total per trace from the raw traces when
    # available, else the per-trace cumulative totals from metadata (input and
    # output are then unknown and left empty).
    if any(raw_usage["total"]):
        input_tokens = [float(t) for t in raw_usage["input"]]
        output_tokens = [float(t) for t in raw_usage["output"]]
        total_tokens = [float(t) for t in raw_usage["total"]]
    else:
        input_tokens: list[float] = []
        output_tokens: list[float] = []
        total_tokens = [float(t) for t in trace_tokens]

    def _stats(values: list[float], *, as_int: bool = False) -> dict[str, int | float]:
        if not values:
            return {"avg": 0, "min": 0, "max": 0}
        avg = sum(values) / len(values)
        min_v = min(values)
        max_v = max(values)
        if as_int:
            return {
                "avg": int(round(avg)),
                "min": int(min_v),
                "max": int(max_v),
            }
        return {
            "avg": round(avg, 2),
            "min": min_v,
            "max": max_v,
        }

    run_config = _load_run_config(output_dir)
    environment = {"environment": run_config["environment"]} if run_config["environment"] else {}
    return {
        **environment,
        "num_tries": num_tries,
        "num_tasks": n_tasks,
        "model": run_config["model"],
        "tools": run_config["tools"],
        "run": run_config["run"],
        "manifest_sha256": run_config["manifest_sha256"],
        "answer_accuracy": round(answer_accuracy, 4),
        "answer_accuracy_std_error": round(answer_std_error, 4),
        "pass_at_k": round(pass_at_k, 4),
        "pass_at_k_std_error": round(pass_at_k_std_error, 4),
        "pass_at_k_attempts": k_used,
        "pass_at_k_curve": pass_at_k_curve,
        "tasks_solved_at_least_once": tasks_solved_at_least_once,
        "max_steps_attempts": max_steps_attempts,
        "max_steps_rate": round(max_steps_attempts / total_attempts, 4) if total_attempts else 0.0,
        "steps_stats": _stats(all_steps, as_int=True),
        "tokens_stats": {
            "input": _stats(input_tokens, as_int=True),
            "output": _stats(output_tokens, as_int=True),
            "total": _stats(total_tokens, as_int=True),
        },
        "time_stats": _stats(all_durations),
        "memory_offload_attempts": memory_offload_attempts,
        "memory_blocks": memory_blocks,
        "memory_chars_spilled": memory_chars_spilled,
        "memory_recalls": memory_recalls,
        "total_examples": total_attempts,
        "total_success": total_success_attempts,
        "total_fail": total_attempts - total_success_attempts,
        "total_answer_correct": total_answer_correct,
    }


def save_results_json(results: dict[str, Any], output_dir: Path) -> Path:
    """Save the evaluation results summary as a JSON file.

    Args:
        results:    Results dict from :func:`compute_results`.
        output_dir: Base output directory.

    Returns:
        Path to the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "results.json"
    _atomic_write_json(filepath, results)
    return filepath
