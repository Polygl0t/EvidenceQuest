# Copilot Instructions for EvidenceQuest

This file provides guidance for code agents (e.g. GitHub Copilot) working with this codebase.

## What this project is

**EvidenceQuest — Task Weaving for Evidence-Grounded Agent Challenges** is a Brazilian Portuguese (pt-BR) benchmark of web-agent tasks, plus the evaluation harness that runs models against it.

The distinguishing feature is the **task-construction methodology** ("Task Weaving"): every task is woven from a chain of facts that must be retrieved from long-lived public sources, rather than asked as trivia. See `CONTRIBUTING.md` for the full methodology and the five weaving techniques (`FILTER-AND-INTERSECT`, `EXTRACT-OBSCURE-FACT`, `TEMPORAL-SNAPSHOT`, `RETRIEVE-CALCULATE`, `MULTI-HOP-RETRIEVAL`).

## Core Project Structure

The harness is a Python package (`evidencequest`) using the `src/` layout, installed with `pip install -e .` and run as `python -m evidencequest.run_eval` (or the `evidencequest` console script).

- `src/evidencequest/run_eval.py` — CLI entry point and main evaluation loop.
- `src/evidencequest/utils.py` — Dataset loading, model construction, trace writing/retrieval, and scoring.
- `src/evidencequest/grader.py` — Typed answer grader (`integer`/`float`/`quantity`/`entity`/`date`/`list`/`exact`).
- `src/evidencequest/patches.py` — Compatibility shims for `smolagents` + `vLLM`.
- `src/evidencequest/tools.py` — Custom agent tools: region-aware DuckDuckGo/Google search, Wikipedia search, and arXiv search; the remaining agent tools come from `smolagents.default_tools`.
- `src/evidencequest/prompts/system_prompt.yaml` — the (pt-BR) system-prompt templates for the `CodeAgent`.
- `data/eval.jsonl` — the released Portuguese (pt-BR) benchmark (single dataset, no English twin), one JSON object per line.
- `data/new_data/` — Newly contributed tasks (see `CONTRIBUTING.md`).
- `tools/` — Author-facing authoring tool chain (`scout_sample_sources.py`, `generate_retrieve_calc_question.py`, `add_sample.ipynb`, `generate_trace_reports.py`).
- `leaderboard/` — Leaderboard tables generated from eval JSON files.
- `slurm/` — SLURM job scripts for HPC clusters (`.modules.sh` detects the Marvin/Bender software stack).
- `pyproject.toml` — Package metadata and dependencies.

## Benchmark Language Policy

- **The benchmark is in Portuguese.** Every sample `prompt` must be written in Brazilian Portuguese (pt-BR).
- The agent-side tool chain is Portuguese too: the system prompt, the tools' messages, the Portuguese Wikipedia (`pt.wikipedia.org`) and Brazil-biased web search.

## Sample / Task Authoring

- Every sample carries `id` (= the md5 of the `prompt`), `prompt`, `ground_truth` and a mandatory **`sources`** list of `{"url", "note"}` objects — one per step of the reasoning chain, so reviewers can verify the answer.
- `sources` is documentation only: the evaluation harness reads `prompt`, `ground_truth` and the answer fields, so sources can never affect a score.
- Optional grading fields: `answer_type`, `answer_aliases`, `answer_units`, `answer_precision` (absolute tolerance), `answer_rtol`, `answer_ordered`. The type is inferred from the gold answer when `answer_type` is absent.
- Do not edit `data/eval.jsonl` directly; new tasks go in `data/new_data/{handle}-YYYY-MM-DD.jsonl`.

## Coding Conventions

- Keep PRs brief and focused. Bug fixes can often be a few lines and do not need large comments, docstrings, or new functions in that case. Aim to minimize the diff.
- Follow PEP 8. Style is enforced by pre-commit + Ruff (line length 100, double quotes — see `pyproject.toml`). Run `pre-commit run --all-files` (or `ruff check --fix .` and `ruff format .`) before committing.
- Comment non-obvious logic — this codebase favors clear explanatory comments.
- Keep changes scoped to the affected module; do not touch unrelated files.
- Write dataset prompts (`prompt`) in Brazilian Portuguese (pt-BR); everything else (code, docs, comments) is in English.
- Dependencies are grouped in `pyproject.toml`: the default install is lightweight, with `[vllm]` (vLLM engine) and `[dev]` (pre-commit, pytest, Ruff) as optional extras.

## Model / Agent Notes

- Models are instantiated in `src/evidencequest/utils.py:build_model` for one of three backends: `litellm` (remote API), `transformers` (local Hugging Face), or `vllm` (local vLLM server).
- The agent is a `smolagents` `CodeAgent` with five tools: `web_search` (DuckDuckGo or Google via SerpAPI), `wikipedia_search`, `arxiv_search`, `visit_webpage`, and `python_interpreter` (sandboxed Python execution).
- The agent's Python executor is not a strong security boundary — treat model-generated code as untrusted (see `SECURITY.md`).

## Cluster / Environment Notes

- This codebase primarily runs on the University of Bonn HPC clusters (Marvin, Bender), which have dual AMD/Intel software stacks.
- Source `slurm/.modules.sh` from an sbatch script to load the correct stack; it auto-detects from SLURM partition names. Force it with `LLM_FOUNDRY_STACK=amd` or `LLM_FOUNDRY_STACK=intel` when there is no SLURM context.
- API credentials for `litellm` models are read from a `.env` file (git-ignored) — never commit secrets.

## Testing

- Run the test suite with `pytest tests/` (the `dev` extra provides pytest, Ruff and pre-commit).
- Validate contributed samples with the snippet in `CONTRIBUTING.md` (checks every `data/new_data/*.jsonl` line for the required fields, including `sources`).
