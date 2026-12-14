<div align="center">

# EvidenceQuest 🧭 <br> A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents

<a href="https://huggingface.co/datasets/Polygl0t/EvidenceQuest"><img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md-dark.svg" alt="Dataset on HF" height="24"></a><br>
<a href="https://arxiv.org/abs/2612.16826"><img src="https://img.shields.io/badge/arXiv-2612.16826-b31b1b?logo=arxiv&logoColor=white" alt="arXiv" height="24"></a>

**A Portuguese (pt-BR) benchmark of web-agent tasks, built by *weaving* verifiable evidence chains, graded without an LLM judge, and replayable offline from a frozen snapshot.**

</div>

---

## What is EvidenceQuest?

EvidenceQuest evaluates LLMs that can use tools — search the web, query Wikipedia, read arbitrary pages, query arXiv, look up IBGE statistics and Crossref records, and execute code — on questions that **are hard to answer from parametric knowledge alone**.

Every task is deliberately *composed*, not merely *asked*: the answer depends on a chain of facts that has to be retrieved from long-lived public sources, combined across pages, and often transformed arithmetically. The benchmark is in **Portuguese (pt-BR)**: the tasks themselves are written in Brazilian Portuguese.

### Why another web-agent benchmark?

> **A benchmark should measure an agent's ability to perform a task, rather than inadvertently measure its ability to recall information, exploit evaluator weaknesses, or operate under favorable infrastructure conditions.**

EvidenceQuest is designed around four properties that existing web-agent benchmarks often leave unaddressed:

| Property | The question it answers | How EvidenceQuest addresses it |
| --- | --- | --- |
| **Capability isolation** | Does the benchmark measure agentic capabilities, or can tasks be solved from parametric knowledge without meaningful tool use? | Tasks are [woven](#-the-task-weaving-methodology) from chains of retrieval steps, and the harness ships a closed-book mode (`--no-tools`) so that tool dependence is *measured* (see the `Closed Book` table in the [leaderboard](leaderboard/README.md) and the [closed-book analysis](docs/closed-book-analysis.md)), not assumed. |
| **Evaluation verifiability** | Are outcomes decided by deterministic, inspectable criteria, or by potentially inconsistent LLM judges? | Every answer is short and typed, and a deterministic [grader](src/evidencequest/grader.py) checks it. **No LLM-as-a-judge** is involved, so scores do not depend on a pinned (and eventually retired) commercial model. |
| **Grader reliability** | Has it been shown that the grader separates successful from unsuccessful completions? | Gold answers carry explicit types, aliases and tolerances, and 300 recorded attempts were manually reviewed to check the grader's verdicts on both correct and incorrect answers ([protocol](docs/grader-verification.md). |
| **Environmental reproducibility** | Are results attributable to the model, or confounded by search APIs, page edits and service availability? | A frozen **[local snapshot](#local-mode-deterministic-offline-tools)** of every source serves all network tools offline, so the same model, snapshot and seed give the same observations. No paid search API is needed to reproduce a result, and live-web runs are reported separately for comparison ([live vs. local analysis](docs/live-vs-local-analysis.md)). |

- **Dataset on the Hugging Face Hub:** https://huggingface.co/datasets/Polygl0t/EvidenceQuest
- **Evaluation harness:** this repository
- **Leaderboard (performance comparisons):** [`leaderboard/`](leaderboard/README.md), with results of evaluated models
- **Traces of the recorded runs:** Hugging Face Hub, [`Polygl0t/EvidenceQuest-traces`](https://huggingface.co/datasets/Polygl0t/EvidenceQuest-traces)

Each sample asks one non-trivial question with a single, unambiguous answer. During evaluation a `CodeAgent` (from [smolagents](https://github.com/huggingface/smolagents)) attempts the question, and its final answer is compared against the sample's `ground_truth`. Every answer is short and objectively checkable, so **no LLM-as-a-judge is required**.

> 🧵 The distinguishing feature of this benchmark is not the questions themselves but **how they are made**. See [Task Weaving](#-the-task-weaving-methodology) below.

---

## 🧵 The Task Weaving methodology

**Task Weaving** is the task-construction methodology behind EvidenceQuest. Instead of hunting for trivia, an author starts from a **long-lived, verifiable evidence source**, extracts the facts it contains, and then *weaves* those facts into a chain the agent must reconstruct — one retrieval step per link.

The method has three invariants:

1. **Evidence first.** Every task starts from a source that can be cited and re-checked by a reviewer (Wikipedia, statistical agencies, archival repositories, patents, arXiv).
2. **A chain, not a lookup.** The answer must never be available ready-made on a single page. Each hop gives the input for the next.
3. **Provenance travels with the sample.** Every sample carries a `sources` list documenting *each step of the chain*, so reviewers can verify the answer without redoing the whole research. These sources are **not** used during evaluation.

### The five weaving techniques

| Technique | What it forces the agent to do |
| --- | --- |
| `FILTER-AND-INTERSECT` | Find *which* entity satisfies several independent constraints at once. |
| `EXTRACT-OBSCURE-FACT` | Retrieve a precise, low-salience public fact (buried in a table or an old report). |
| `TEMPORAL-SNAPSHOT` | Recover how information looked **at a specific point in time**, not its current state. |
| `RETRIEVE-CALCULATE` | Retrieve exact values and then compute over them. |
| `MULTI-HOP-RETRIEVAL` | Chain several dependent searches where each answer seeds the next query. |

Tasks built this way remain trivially gradable while being impossible to answer from memory — and because the grader compares a short gold answer, the benchmark stays cheap and reproducible.

👉 **The full methodology, the sample schema and the authoring tool chain live in [CONTRIBUTING.md](CONTRIBUTING.md).**

---

## Requirements

- Python >= 3.10
- CUDA-capable GPU (for local `transformers` / `vLLM` models)

Dependencies are declared in `pyproject.toml`. The default install is lightweight (Transformers, Accelerate, smolagents, datasets, etc.); the vLLM engine (vLLM, FlashInfer, CUDA toolkit) is available as an optional extra.

## Installation

Lightweight install (Transformers + LiteLLM only):

```bash
pip install -e .
```

Full install including the vLLM engine:

```bash
pip install -e ".[vllm]"
```

Deterministic local mode (FastAPI mock server + parquet snapshot; see [Local mode](#local-mode-deterministic-offline-tools)):

```bash
pip install -e ".[local]"
```

For a fully reproducible environment, `uv.lock` pins the whole dependency graph (both extras included):

```bash
uv sync --extra dev     # lightweight harness + dev tools
uv sync --extra vllm    # vLLM engine
uv sync --extra local   # local mode (fastapi, uvicorn, pyarrow)
```

If you plan to use API models through LiteLLM, put your credentials in a `.env` file. It is read automatically at runtime.

Example `.env`:

```env
API_KEY=sk-...
API_BASE=https://api.deepseek.com
MODEL_ID=deepseek/deepseek-v4-flash
SERPAPI_API_KEY=...   # optional: enables Google Search (SerpAPI); omit to use DuckDuckGo
```

## Quick start

> The harness is packaged as `evidencequest`. After `pip install -e .`, run it as `python -m evidencequest.run_eval` or with the equivalent `evidencequest` console script.

#### Remote model (LiteLLM)

```bash
python -m evidencequest.run_eval \
    --model-type litellm \
    --model-id deepseek/deepseek-v4-flash \
    --output-dir results/
```

> **Only if you call a self-hosted LiteLLM gateway (proxy) instead of a provider API:** LiteLLM reads the first `/` segment of `--model-id` as the provider and **strips it** before sending the request, so, for example, `openai/gpt-6-luna` arrives at the gateway as `gpt-6-luna`. If the gateway's allowlist expects the provider-qualified name (e.g. `openai/*`), the run fails with `... not allowed to access model`. To bypass that naming mismatch, repeat the prefix: `--model-id openai/openai/gpt-6-luna` (i.e., one `openai/` is stripped, the gateway receives `openai/gpt-6-luna`) and the problem should go away. Direct provider endpoints (the example above, `api.deepseek.com`) need no such adjustment.

#### Local model (Transformers)

```bash
python -m evidencequest.run_eval \
    --model-type transformers \
    --model-id Qwen/Qwen3-0.6B \
    --output-dir results/
```

#### Local model (vLLM)

```bash
python -m evidencequest.run_eval \
    --model-type vllm \
    --model-id Qwen/Qwen3-8B \
    --dataset data/eval.jsonl \
    --output-dir results/
```

> **Dataset:** the harness defaults to the published EvidenceQuest dataset on the Hub. To evaluate a local copy, point `--dataset` at `data/eval.jsonl`, which is also the bundled fallback.

## Main options

| Option | Default | Description |
| --- | --- | --- |
| `--model-type` | *(required)* | `litellm`, `transformers` or `vllm` |
| `--model-id` | env `MODEL_ID` | Model identifier (HF Hub name, LiteLLM id, or path to a local model) |
| `--dataset` | `Polygl0t/EvidenceQuest` | HF Hub id or path to a local `.jsonl` file |
| `--split` | `test` | Dataset split |
| `--max-steps` | `20` | Maximum number of agent steps per example |
| `--num-tries` | `3` | Independent attempts per task (lets accuracy be reported with a standard error) |
| `--tools` | full tool set | Comma-separated list of tool names the agent may use (tool ablation), e.g. `web_search,wikipedia_search,visit_webpage` |
| `--no-tools` | off | Closed-book mode: the agent gets no tools at all (`final_answer` and `<code>` execution remain available, as the `CodeAgent` always provides them) |
| `--max-new-tokens` | `4096` | Max new tokens **per model call** — one agent step (local models); also reserved out of the context window, see the note below |
| `--model-max-len` | *(inferred)* | Model context window in tokens (input **+** output), passed to vLLM as `max_model_len` and used to size input trimming; when unset it is inferred from the model |
| `--no-context-trimming` | off (trimming on) | Disables trimming of old observations to fit the context window |
| `--tool-output-max-chars` | `20000` | Characters a tool may return before its full output is spilled to a file |
| `--artifact-dir` | `<output-dir>/artifacts` | Where spilled tool outputs are written |
| `--no-artifact-spill` | off (spill on) | Disables spilling; oversized outputs are truncated in place and the artifact tools are not added |
| `--no-memory-offload` | off (off-loading on) | Evicted context is saved to the memory file and replaced by a digest + pointer instead of being deleted |
| `--memory-file-name` | `memory.md` | Name of the memory file inside each attempt's artifact scope |
| `--memory-digest-chars` | `200` | Characters of an evicted message shown inline in the pointer and the memory index; `0` keeps the pointer only |
| `--memory-index-max-chars` | `4000` | Cap on the memory index injected into the task prompt (older entries are compacted) |
| `--system-prompt-file` | `src/evidencequest/prompts/system_prompt.yaml` | YAML file with custom prompt templates |
| `--output-dir` | `./traces/` | Where traces and results are written |
| `--enable-thinking` | off | Enables reasoning mode for local models |
| `--enable-planning` | off | Runs a planning step before agent execution |
| `--checkpoint-folder` | empty | Folder of a previous (incomplete) run to resume; without it a new folder is created |
| `--env` | `live` | Where the network tools get their data: `live` calls the real services; `local` serves every tool from a frozen snapshot through the local mock server ([Local mode](#local-mode-deterministic-offline-tools)) |
| `--local-url` | `http://127.0.0.1:8765` | Base URL of a running `evidencequest-local serve` (with `--env local`) |
| `--local-autostart` | off | With `--env local`: start the server in a background thread on a free port of `127.0.0.1` (single-node runs, nothing else to launch) |
| `--local-data` | `./local_snapshot/`, else Hub download | Snapshot directory used by `--local-autostart` |

Run `python -m evidencequest.run_eval --help` for the complete list.

### Language of the tool chain

The tasks are in Brazilian Portuguese, and so is the agent side: the system prompt (`src/evidencequest/prompts/system_prompt.yaml`), the tools' messages, Wikipedia (`pt.wikipedia.org`) and web search, which is biased toward Brazil (Google: `gl=br`, `hl=pt`, `google.com.br`; DuckDuckGo: region `br-pt`).

## Local mode: deterministic, offline tools

Live runs depend on provider uptime, rate limits, search-ranking changes and page edits, and cluster nodes often have no internet at all. With `--env local`, every network tool — `web_search`, `visit_webpage`, `wikipedia_search`, `arxiv_search`, `ibge_municipios`, `ibge_dados`, `crossref_search` — is answered by a FastAPI server from a frozen, versioned snapshot. The same model + snapshot + seed gives the same observations, byte for byte.

```bash
pip install -e ".[local]"

# single node / SLURM: the server runs in a background thread of the harness
evidencequest --model-type vllm --model-id <model> --env local --local-autostart \
    --local-data local_snapshot

# or run the server once and point any number of runs at it
evidencequest-local serve --data local_snapshot --port 8765
evidencequest --model-type litellm --env local --local-url http://127.0.0.1:8765
```

How it works:

- **Same tools.** Tool names, arguments, output formats and error messages are unchanged; tools that print provenance URLs still print the live ones. Only requests are redirected to the server.
- **Task-agnostic.** One global corpus serves every task. The server never receives a task id and never reads which documents are gold: the snapshot holds the gold sources of every task *plus* 5–10 near-miss confounders per source and the IBGE tables in full (all municipalities, states and periods). Anything outside the snapshot behaves like "nothing found" (empty search, 404 page, missing Wikipedia page, unknown DOI) in the service's native format.
- **Deterministic.** Exact keys (URLs, DOIs, arXiv ids, Wikipedia titles) are canonicalised and looked up; IBGE queries are sliced from the stored bulk tables; free-text queries (web, Wikipedia search, arXiv, Crossref) are ranked with an in-house BM25 (fixed tokeniser, ties broken by document id).
- **Attributable.** `run_config.json`, `run_manifest.json` and `results.json` record `environment` (`env`, server URL, snapshot sha256 and date); the snapshot sha256 and date are part of the run signature, so a checkpoint cannot be resumed against another snapshot.

A snapshot directory contains `snapshot.parquet` (what the server reads), `provenance.parquet` (gold/confounder/bulk roles and answer-leak flags — builder and audits only), `golden.parquet` (raw live responses captured for fidelity checks) and `manifest.json` (schema version, snapshot date, per-file sha256, row counts, library versions). The `evidencequest-local` command manages them:

```bash
evidencequest-local serve     --data PATH [--port 8765] [--host 127.0.0.1]
evidencequest-local download  [--repo-id Polygl0t/EvidenceQuest] [--revision REV] [--dest local_snapshot]
evidencequest-local verify    --data PATH [--tasks --eval data/eval.jsonl --report verify.json]
evidencequest-local inventory [--eval data/eval.jsonl]
evidencequest-local build     --eval data/eval.jsonl --out PATH --contact you@example.org   # author-side, needs network
```

`serve` and `--local-autostart` look for data in this order: `--data`/`--local-data`, then `./local_snapshot/`, then the pinned snapshot on the Hugging Face Hub (checked against `manifest.json`). `verify --tasks` replays every source of every task through the standard tools against the snapshot with all non-loopback network blocked, and reports which tasks are fully derivable from it.

> **Local and live scores are not comparable.** The snapshot is a closed world: a model that would have found the answer on a page outside it is penalised, and search snippets and rankings differ from a real engine.

## Output

Results are written to `--output-dir`:

- `raw_traces/traces.json`: JSON array with the full trace of every example
- `metadata.jsonl`: one summary line per trace (used for resuming)
- `run_config.json`: the model used (id/path) and its arguments, plus the agent tools and their configuration, and the tool `environment` (live, or the local snapshot's URL, sha256 and date)
- `artifacts/`: the full text of any tool output that exceeded `--tool-output-max-chars` (one file per output plus a `manifest.jsonl`), so oversized pages stay retrievable
- `results.json`: final scores. `answer_accuracy` is the **primary metric**: the mean over tasks of each task's answer rate, where an attempt counts whenever its recorded answer matches the gold — including attempts that did not finish cleanly (e.g. a forced answer after max steps) — with a standard error (`answer_accuracy_std_error`) when `--num-tries` is greater than 1. **`pass_at_k`** is the **secondary metric**: the fraction of tasks solved in *any* of their first `k` attempts (`k = min(--num-tries, attempts recorded)`), which separates run-to-run variance from inability (`pass_at_k_curve` gives the full curve for every `k` and `tasks_solved_at_least_once` the raw count). **`max_steps_rate`** (`max_steps_attempts` of `total_examples`) is the share of attempts that used the whole `--max-steps` budget without producing any answer: such attempts are counted as failures, but reporting them separately tells a run that keeps searching (answer discipline) apart from one that searches and answers wrongly (retrieval). The `model` and `tools` fields record the model and the tool configuration used

## Running on SLURM (HPC)

Example job scripts are provided in `slurm/`:

- `run_eval.sh`: full sbatch flow (venv setup, installation, environment and evaluation)
- `slurm/.modules.sh`: auto-detects the Marvin/Bender software stack (the HPC clusters at the University of Bonn). **It does not apply to other clusters.** You will most likely need to adjust the module-loading commands for your own cluster.

For nodes without internet access, set `TOOL_ENV="local"` and `LOCAL_DATA` to a snapshot directory: the job then runs with `--env local --local-autostart` (the snapshot server lives inside the harness process) and its preflight checks the snapshot instead of the network.

Adjust the `#SBATCH` directives and the exported variables in `run_eval.sh` for your cluster and model, then run:

```bash
sbatch slurm/run_eval.sh
```

## Contributing tasks

The benchmark grows through contributed tasks. Because every task is *woven* rather than found, contributing requires more than writing a good question: it requires a citable evidence chain.

The repository ships a small authoring tool chain in [`tools/`](tools/):

| Tool | Purpose |
| --- | --- |
| [`tools/scout_sample_sources.py`](tools/scout_sample_sources.py) | Draws random pages from long-lived archival sources and extracts candidate facts with full provenance. |
| [`tools/generate_retrieve_calc_question.py`](tools/generate_retrieve_calc_question.py) | Builds the arithmetic expression, the `prompt` and the answer for a `RETRIEVE-CALCULATE` task. |
| [`tools/add_sample.ipynb`](tools/add_sample.ipynb) | Authoring notebook: fill in the question, the answer and the sources; it builds, validates and appends the task. |
| [`tools/generate_trace_reports.py`](tools/generate_trace_reports.py) | *(optional)* Renders harness traces as Markdown reports, to study where models fail before proposing new tasks. |
| [`tools/check_connectivity.py`](tools/check_connectivity.py) | Preflight before an eval: calls every network tool (search, page fetch, Wikipedia, arXiv, IBGE, Crossref) with known-answer queries, reports success rate and latency per tool plus DNS/TCP reachability, and exits non-zero if one is unreliable (the IBGE tools query SIDRA first and the agregados API second, so one of the two answering is enough). Run it on the node that will run the eval. |
| [`tools/build_local_snapshot.py`](tools/build_local_snapshot.py) | Builds the [local-mode](#local-mode-deterministic-offline-tools) snapshot from the `sources` of `data/eval.jsonl`: gold sources, confounders, whole IBGE tables, error probes, an answer-leak review (`build_review.md`). Every raw response is cached, so builds resume and can be repeated offline (`--offline`). |
| [`tools/extract_final_answers.py`](tools/extract_final_answers.py) | *(optional)* Flattens a run's traces into `final_answer.json` (answer, status, `finish_reason`, error, `answer_match`) for grader audits. |

Start with **[CONTRIBUTING.md](CONTRIBUTING.md)** — it documents the Task Weaving methodology, the sample schema (including the required `sources` list) and a step-by-step authoring walkthrough.

## Citation

```
@misc{corrêa2026evidencequestwovendeterministicallygraded,
      title={{EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents}},
      author={Nicholas Kluge Corr{\^e}a and Anna H{\"o}pfner and Aniket Sen},
      year={2026},
      eprint={2612.16826},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.16826},
}
```

## License

This project is licensed under the Apache 2.0 License. See the [`LICENSE`](LICENSE) file for details.

## Acknowledgments

Polyglot is a project funded by:

- The German Federal Ministry of Education and Research (BMBF) and the Ministry of Culture and Science of the State of North Rhine-Westphalia (MWK) as part of TRA Sustainable Futures (University of Bonn) and the Excellence Strategy of the federal and state governments.
- The German Federal Ministry of Research, Technology and Space (BMFTR) through the AI Methods Verbundprojekt SciLiTERA.
- The State of North Rhine-Westphalia, through the Lamarr Institute for Machine Learning and Artificial Intelligence.

We also gratefully acknowledge access to the Marvin and Bender clusters, hosted by the University of Bonn and maintained by the university’s High Performance Computing Team. We also appreciate the support team that maintains the Bonn Analysis Facility (BAF) for its constant support and maintenance of the infrastructure we all share.

In addition to these local computing resources, we gratefully acknowledge the Gauss Centre for Supercomputing e.V. (www.gauss-centre.eu) for funding this project by providing computing time on the GCS Supercomputer JUPITER Booster at the Jülich Supercomputing Centre.
