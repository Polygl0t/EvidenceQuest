# Contributing to EvidenceQuest

Thank you for your interest in contributing to EvidenceQuest 🧭.

This guide covers the most valuable kind of contribution to the benchmark: **submitting new tasks**. New tasks extend the benchmark and become the raw material for the next dataset releases. The end of the document also explains how to send code and documentation fixes.

Because EvidenceQuest is a benchmark *about a task-construction methodology*, contributing a task means more than writing a good question — it means documenting the **evidence chain** the task is woven from.

---

## Table of contents

1. [What is EvidenceQuest?](#what-is-evidencequest)
2. [The Task Weaving methodology](#the-task-weaving-methodology)
3. [Before you start](#before-you-start)
4. [The tool chain](#the-tool-chain)
5. [How a sample is structured](#how-a-sample-is-structured)
6. [Verification sources (`sources`)](#verification-sources-sources)
7. [Weaving techniques in detail](#weaving-techniques-in-detail)
8. [Step by step: weaving a task](#step-by-step-weaving-a-task)
9. [Submitting your contribution](#submitting-your-contribution)
10. [Releasing new versions](#releasing-new-versions)
11. [Development environment and style](#development-environment-and-style)
12. [Getting help](#getting-help)

---

## What is EvidenceQuest?

EvidenceQuest evaluates LLMs that can use tools — search the web, query Wikipedia, read pages, query arXiv and execute code — on questions that require more than parametric knowledge (what a model "knows by heart").

- **Dataset on the Hugging Face Hub:** https://huggingface.co/datasets/Polygl0t/EvidenceQuest
- **Evaluation harness:** this repository (see [README.md](README.md))

Each sample asks one non-trivial question with a single, unambiguous answer. During evaluation an agent (smolagents' `CodeAgent`) attempts it, and its final answer is compared against the `ground_truth`.

The benchmark is **in Portuguese (pt-BR)**: every `prompt` is written in Brazilian Portuguese (pt-BR), and so is the agent-side tool chain (system prompt, tool messages, Portuguese Wikipedia, Brazil-biased web search) — see [the README](README.md#language-of-the-tool-chain).

---

## The Task Weaving methodology

**Task Weaving** is the methodology this benchmark is built on. An author does not go looking for trivia. Instead they start from a **long-lived, verifiable evidence source**, extract the facts it holds, and *weave* those facts into a chain that the agent has to reconstruct — one retrieval step per link.

Three invariants define a woven task:

1. **Evidence first.** The task must start from a source a reviewer can cite and re-check: Wikipedia, statistical agencies, archival repositories, patents, arXiv.
2. **A chain, not a lookup.** The answer must never be available ready-made on a single page. Each hop produces the input for the next one.
3. **Provenance travels with the sample.** Every sample carries a `sources` list covering *each step* of the chain, so a reviewer can verify the answer without redoing the research. These sources are **not** used during evaluation.

The payoff is a benchmark that is cheap to grade (short, normalized string/number comparison against a gold answer, no LLM-as-a-judge) and hard to game (the answer cannot be recalled, only retrieved and assembled).

The five techniques used to weave tasks are listed [below](#weaving-techniques-in-detail).

> **Before writing anything, read [`docs/task-hardness-rules.md`](docs/task-hardness-rules.md).** Then read [`docs/parametric-knowledge-and-task-hardness.md`](docs/parametric-knowledge-and-task-hardness.md): it explains why no rule can guarantee closed-book resistance, and why tasks must be probed and iterated on.

---

## Before you start

You only need Python 3.10+ and a fork of the repository.

```bash
# 1. Fork on GitHub, then clone your fork
git clone git@github.com:<your-github-user>/EvidenceQuest.git
cd EvidenceQuest

# 2. Point the original repository as `upstream`, to pull future changes
git remote add upstream https://github.com/Polygl0t/EvidenceQuest.git

# 3. Virtual environment and dependencies (Ruff and pytest come with the `dev` extra)
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 4. Kernel for the authoring notebook (skip if you already have a Python 3 kernel)
pip install ipykernel
```

No credentials are needed to author tasks. `SERPAPI_API_KEY` is only used by the evaluation harness, to swap DuckDuckGo for Google Search.

---

## The tool chain

The contribution flow uses four tools, all under [`tools/`](tools/):

| Tool | What it is for |
|------|----------------|
| [`tools/scout_sample_sources.py`](tools/scout_sample_sources.py) | Draws random pages from the long-lived sources the agent's tools reach (e.g., Wikipedia, arXiv, Crossref, IBGE), extracts candidate facts and records the provenance of each one, with the tool calls that retrieve it. This is the starting point: it hands you the verifiable fact a task is woven from. |
| [`tools/generate_retrieve_calc_question.py`](tools/generate_retrieve_calc_question.py) | Generates the arithmetic expression, assembles the `prompt` and computes the answer for a `RETRIEVE-CALCULATE` task. |
| [`tools/add_sample.ipynb`](tools/add_sample.ipynb) | Authoring notebook: you point it at the output file, fill in the question, the answer and the sources, and it builds the sample (with `id` = md5 of the `prompt`), validates it and **appends it to the `.jsonl`**. |
| [`tools/generate_trace_reports.py`](tools/generate_trace_reports.py) | *(optional)* Renders the traces of a harness run as Markdown reports. Useful for studying where models fail before proposing new tasks. |

The full path is:

```
scout → question → verification → notebook → validation → pull request
```

---

## How a sample is structured

A sample is a single JSON object stored one per line (JSON Lines), with four required fields (`id`, `prompt`, `ground_truth` and `sources`) plus optional answer fields:

| Field              | Description                                                                     |
|--------------------|---------------------------------------------------------------------------------|
| `id`               | Unique identifier of the question — **the md5 of the `prompt`**                  |
| `prompt`           | The question, written in Brazilian Portuguese (pt-BR)                           |
| `ground_truth`     | The expected answer                                                             |
| `sources`          | **Required.** Sources backing the answer — see [Verification sources](#verification-sources-sources) |
| `answer_type`      | *(optional)* One of `integer`, `float`, `quantity`, `entity`, `date`, `list`, `exact` — see [Answer types the grader understands](#answer-types-the-grader-understands) |
| `answer_aliases`   | *(optional)* Accepted alternative answers (used with `entity`)                  |
| `answer_units`     | *(optional)* Accepted alternative units (used with `quantity`)                  |
| `answer_precision` | *(optional)* Absolute tolerance for numeric answers (`float`/`quantity`)        |
| `answer_rtol`      | *(optional)* Relative tolerance for numeric answers (`float`/`quantity`)        |
| `answer_ordered`   | *(optional)* For `list`: `true` requires the same order, `false` ignores it      |

When `answer_type` is absent, the type is inferred automatically from the `ground_truth` (integer, float, date or exact text). Declare the optional fields only when inference is not enough — for example, to require a unit, to accept synonyms, or to set a numeric tolerance.

A complete sample:

```json
{
  "id": "be1ce4e2263ca9000369619e3a4ed547",
  "prompt": "O vencedor do Prêmio Camões de 2016 nasceu em um município do interior do estado de São Paulo. Segundo o Censo Demográfico de 2022 do IBGE, qual era a população residente desse município?",
  "ground_truth": "14542",
  "sources": [
    {"url": "https://pt.wikipedia.org/wiki/Pr%C3%A9mio_Cam%C3%B5es", "note": "tabela de laureados: 2016 = Raduan Nassar"},
    {"url": "https://pt.wikipedia.org/wiki/Raduan_Nassar", "note": "nascido em Pindorama (SP)"},
    {"url": "https://pt.wikipedia.org/wiki/Pindorama_(S%C3%A3o_Paulo)", "note": "14.542 habitantes (IBGE/2022)"},
    {"url": "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93?localidades=N6%5B3538105%5D", "note": "IBGE agregado 4714, variável 93 = 14542"}
  ],
  "answer_type": "integer",
  "answer_aliases": []
}
```

Other examples of the optional fields:

```python
# Number with a unit and a tolerance:
{"answer_type": "quantity", "answer_units": ["m", "metros"], "answer_precision": 0.01}

# Entity with accepted alternative spellings:
{"answer_type": "entity", "answer_aliases": ["Rio de Janeiro", "RJ"]}

# List whose order does not matter:
{"answer_type": "list", "answer_ordered": False}
```

> **Tip:** the `ground_truth` must be **unambiguous and short** — a name, a number, a date or a single fact. Grading normalizes case, accents, whitespace, punctuation and numeric formats (`25.000` and `25,000` are equivalent), but it never does partial matching: long or open-ended answers make evaluation unreliable.

### Answer types the grader understands

The model's final answer is compared with `ground_truth` by the typed grader in [`src/evidencequest/grader.py`](src/evidencequest/grader.py). It normalizes case, accents, whitespace, punctuation and numeric separators before comparing, and supports seven answer types:

| `answer_type` | Use it for                                  | What the grader accepts |
|---------------|---------------------------------------------|-------------------------|
| `integer`     | counts, populations, numeric years          | `14542`, `14.542`, `14,542`, `42.0`, Roman numerals, and a single number inside text (`29 anos`) |
| `float`       | decimals without a unit                     | `3,14`, `3.14`, `3.1e0`, fractions such as `1/2`, and a single number inside text; use `answer_precision` (absolute) and `answer_rtol` (relative) for rounding |
| `quantity`    | a number that carries a unit                | the number must match within tolerance **and** the unit must be listed in `answer_units` (or be the gold unit). No unit conversion is done — `12,5 km` and `12500 m` are different answers unless both are listed |
| `entity`      | a name, place, work or person               | equality after folding case and accents, any entry of `answer_aliases`, and a trailing parenthetical (`São Paulo (SP)`) when the gold has none |
| `date`        | a specific calendar day                     | `12/03/2022`, `12-03-2022`, `2022-03-12`, `12 de março de 2022`; a bare year is compared as text |
| `list`        | several items, e.g. "which municipalities…" | items separated by semicolons or bars (commas then stay inside an item) or by commas/`e`; same items, order ignored unless `answer_ordered` is `true` |
| `exact`       | anything else                               | the whole string after normalization — never a substring or partial match |

#### Only numeric answers are verified at scale

The grader has been tested extensively on **numeric** answers only: every task in the released benchmark ([`data/eval.jsonl`](data/eval.jsonl)) is `integer` (116) or `float` (4), and the 300-sample manual audit in [`docs/grader-verification.md`](docs/grader-verification.md) measured a grader agreement of 0.990 (95% Wilson CI 0.971–0.997) on that population. The other five types are implemented and covered by unit tests, but they have not been put through a large-scale human review on real model answers, so their false-accept and false-reject rates on traces are unknown; a synthetic probe of 50 hand-built cases per type ([`tests/grader_stress_cases.jsonl`](tests/grader_stress_cases.jsonl), report in the same [verification document](docs/grader-verification.md#grader-reliability-on-synthetic-data)) puts `integer`/`float` at 0.94 sensitivity and 0.98 specificity against 0.84 and 1.00 for the five textual types.

Therefore, when you write a task, **either keep the `ground_truth` numeric, or be ready to test the grader on the non-numeric type you choose.** Concretely, for a `quantity`, `entity`, `date`, `list` or `exact` task:

- grade several plausible phrasings of the correct answer (number without the unit, name with a parenthetical qualifier, list in another order, extra words around the value) and confirm they are all **accepted**;
- grade near-misses (a unit off by a factor, a neighbouring entity, the same list with one extra item) and confirm they are all **rejected**;
- report those checks in the pull request, so reviewers know which behaviours were exercised.

If in doubt, prefer a numeric framing of the same fact: an `integer` or `float` ground truth takes the verified path for free, and it usually makes the question less ambiguous too.

---

## Verification sources (`sources`)

**Every sample must ship with a `sources` list**: the sources that back the `ground_truth` and each step of the reasoning chain. They exist so that reviewers can check the answer without redoing the whole research, and they are **not used during evaluation** — the harness reads only `prompt`, `ground_truth` and the answer fields, so including them changes neither the score nor the agent's behaviour.

Each item in the list is an object with two fields:

| Field  | Description                                                                     |
|--------|---------------------------------------------------------------------------------|
| `url`  | Exact URL of the page, document or API endpoint that contains the fact          |
| `note` | What this source proves, in one line (the step of the chain, the value, the date…) |

In the example above, each source answers a different step: *who won the prize*, *where he was born* and *what the population of that municipality is*. Guidelines:

- list **one source per step** of the reasoning chain — the page where the answer appears ready-made is not enough;
- prefer stable, citable sources (Wikipedia, official pages, public APIs, web archives) over volatile search results;
- sources must be **public and reachable** with the agent's tools (`web_search`, `wikipedia_search`, `arxiv_search`, `visit_webpage`, `ibge_municipios`, `ibge_dados`, `crossref_search`);
- the `note` must be short and specific: say which fact the URL proves, do not restate the question;
- include the source used to check every numeric value (for example the IBGE table or the World Bank indicator), with the aggregate, variable and year.

> **Sources also feed the local snapshot.** Besides reviewers, `sources` drive the deterministic [local mode](README.md#local-mode-deterministic-offline-tools): `tools/build_local_snapshot.py` reads every `url` to decide what the offline snapshot must contain (the Wikipedia article, the DOI record, the arXiv paper, the IBGE table and period), and `evidencequest-local verify --tasks` checks that each value written in a `note` can be read back through the standard tools. A step without a source, or a source that does not name the value it proves, cannot be served or checked offline — and the task then fails in local mode. Write the `note` values as the tool shows them (e.g. `7851 habitantes`, `6 autores`, `páginas 477-486`).

---

## Weaving techniques in detail

The goal is to build questions where **zero-shot parametric knowledge is insufficient**, while the answer stays objectively verifiable. The strongest questions do not just ask for obscure facts; they require the model to **retrieve, combine, transform, filter and compute** information.

The techniques below all require the available tools and are the weaving patterns of the methodology.

### 1. `FILTER-AND-INTERSECT` — find the entity that satisfies several conditions

Instead of asking about a known entity, require the model to **discover which entity satisfies several constraints**. This resembles a database query executed against the web.

**Example:**

> Qual município brasileiro tem menos de 20.000 habitantes no censo de 2022, altitude acima de 700 m, uma estação ferroviária inaugurada antes de 1900 e um clube de futebol fundado antes de 1950?

The model has to generate candidate entities, retrieve multiple attributes, filter candidates and check each condition.

**Expected capability:** web search + filtering/reasoning.
**Why it works:** the specific intersection of facts is very unlikely to be memorized.

### 2. `EXTRACT-OBSCURE-FACT` — low-salience facts

Ask for a precise fact that is publicly available but unlikely to be in the LLM's general knowledge. The key is **specificity + low salience**.

Good characteristics: small organizations, municipalities or companies; old reports; specific dates; exact numeric values; information buried in tables or documents; facts that are not repeated across many sites.

**Example:**

> Segundo o relatório anual de 2018 da Empresa X, quantos funcionários a empresa tinha no final de 2017?

**Expected capability:** web search.
**Why it works:** the information is public and verifiable, but unlikely to be memorized.

### 3. `TEMPORAL-SNAPSHOT` — historical or temporal state of the web

Ask about information **as it existed at a specific point in time**, rather than the current or generally known state.

**Example:**

> Qual foi o preço de fechamento da Ação X em 17 de fevereiro de 2019?

**Expected capability:** web search, potentially in archives (web archive).
**Why it works:** LLMs tend to know entities, but not arbitrary **historical snapshots** of information that changes.

**Stronger version:** specify the exact source and date.

> Segundo o site da Empresa X arquivado em 12 de março de 2018, quem era listado como CEO?

### 4. `RETRIEVE-CALCULATE` — web retrieval + arithmetic

Split the task into **retrieve facts → perform a computation → produce the answer**. This is one of the strongest general patterns for benchmarks.

**Example:**

> Encontre as populações e áreas de 2022 dos cinco maiores municípios da Região X. Calcule a densidade populacional média desses cinco municípios, arredondada para duas casas decimais.

**Expected capability:** web search + calculator.
**Why it works:** even if the model knows some of the underlying facts, it still has to retrieve the exact values and run the computation.

> - **Note:** computation must not be requested on its own. Use it only together with information that has to be retrieved — for example, *multiply the age of a given city in 1995 by 6 random integers* (retrieve the founding date → compute the age → multiply).
> - The generator [`tools/generate_retrieve_calc_question.py`](tools/generate_retrieve_calc_question.py) builds the expression and the answer for you; the authoring notebook already ships a ready-made cell that calls it. See the [step-by-step guide](#step-by-step-weaving-a-task).

### 5. `MULTI-HOP-RETRIEVAL` — chained web searches

Require the model to perform several dependent searches, where the answer to one step determines the next. The complete answer **must not exist explicitly on a single page**.

**Example:**

> Quem venceu o Prêmio X de 2007? Em qual cidade o vencedor nasceu? Segundo o censo de 1991, qual era a população dessa cidade?

This requires: finding the prize winner; discovering the birthplace; identifying the relevant city; finding the historical census value.

**Expected capability:** web search + multi-step reasoning.
**Why it works:** the LLM may know each fact in isolation, but the **exact chain of facts** is unlikely to be stored together.

---

## Step by step: weaving a task

### Step 1 — Find verifiable evidence

Use [`tools/scout_sample_sources.py`](tools/scout_sample_sources.py). Given a query, it draws **one random page per source** from the long-lived families the agent's tools can reach, extracts the candidate facts (dates, quantities, proper names) and records the provenance of each one, including the tool calls an agent would use to retrieve it.

```bash
# One random page per source:
python tools/scout_sample_sources.py --query "café no Paraná"

# Statistics and patents only, with a fixed seed:
python tools/scout_sample_sources.py --query "café no Paraná" \
    --sources statistics patents --seed 7

# Bibliometric material (Crossref, Brazilian journals first) and arXiv:
python tools/scout_sample_sources.py --query "dengue em camundongos" --sources crossref arxiv

# A readable review sheet instead of JSON Lines:
python tools/scout_sample_sources.py --query "censo 2022" --format markdown --out seeds/censo.md

# Pin the page that will be snapshotted by the Wayback Machine:
python tools/scout_sample_sources.py --query "censo 2022" --wayback-url https://www.ibge.gov.br/
```

The sources consulted, and the agent tools that reach them, are:

| family             | Source                           | Agent tools |
|--------------------|----------------------------------|-------------|
| `wikipedia`        | `pt.wikipedia.org`               | `wikipedia_search` |
| `arxiv`            | arXiv API (English-only; Portuguese topics often find nothing) | `arxiv_search` |
| `crossref`         | Crossref API, Brazilian journals (SciELO, DOI prefix `10.1590`) first, then all journals | `crossref_search` |
| `statistics`       | IBGE: the agregados API (`servicodados.ibge.gov.br`, every table); when it does not answer, SIDRA (`apisidra.ibge.gov.br`) for the tables behind `ibge_dados` | `ibge_municipios` + `ibge_dados` (otherwise `visit_webpage` on the API URL) |
| `internet_archive` | `archive.org` (Portuguese texts) | `visit_webpage` |
| `wayback`          | snapshot of a Portuguese page (Brazil-biased web search) | `visit_webpage` |
| `patents`          | Google Patents (BR)              | `visit_webpage` |

Each record carries the stable URL of the page, a text excerpt, the candidate facts, a suggested answer type (`answer_type_hint`) and the harness tool calls that retrieve it (`tool_calls`, e.g. `crossref_search(doi='10.1590/…')` or `ibge_dados(indicador='populacao', ano=2022, municipio='Capivari', uf='SP')`). Crossref seeds also list the author count and page count, and IBGE seeds record which API answered (`provenance.api`: `servicodados` or `sidra`). Treat all of it as leads, not as answers:

- **verify every fact against a second source** before writing the sample;
- the `seed_id` identifies the page that was drawn and does **not** replace the sample's `id`, which remains the md5 of the `prompt`;
- a seed whose `tool_calls` is only `visit_webpage(...)` needs the agent to find that page itself — prefer facts the dedicated tools return;
- Google Patents is an undocumented endpoint and may answer `503` when there are many requests in sequence — in that case the script just warns and moves on to the other sources.

Network failures never interrupt the run: every source that cannot be queried becomes a `[warn]` message on stderr, and `--strict` makes the script exit with code 1 if any of them fails. Use `--list-sources` to see the full registry.

### Step 2 — Write the question

Pick one of the [weaving techniques](#weaving-techniques-in-detail) and write the `prompt` **in Brazilian Portuguese (pt-BR)**. The question must require at least one tool:

- `web_search`: web search (Google Search via SerpAPI when `SERPAPI_API_KEY` is set, otherwise DuckDuckGo)
- `wikipedia_search`: Wikipedia search (auto-resolves a near-miss title to the closest article)
- `arxiv_search`: arXiv paper search (preprints in physics, mathematics, computer science, statistics, etc.)
- `ibge_municipios`: resolve a Brazilian municipality name to its IBGE code
- `ibge_dados`: fetch IBGE census / population-estimate / GDP values for a municipality, or a ranked table for a whole state
- `crossref_search`: look up a DOI or search Crossref metadata (title, authors, year,
  volume, page range)
- `visit_webpage`: read the textual content of a web page
- `search_artifact`: grep/ctrl-F inside a tool output that was too large (spilled to a file)
- `read_artifact`: read a line range of a spilled tool output
- `list_artifacts`: list the spilled outputs of the current task

The same three tools also read the **memory file** the harness writes when it has to remove old steps to fit the context window (`<run>/artifacts/<task>-a<n>/memory.md`), so evidence fetched early in a long trace stays reachable.
- `python_interpreter`: execute Python code

Trivia the model gets right zero-shot is useless, and the answer must not be available ready-made on a single page. If the question involves arithmetic, use the generator: run the *Generate a RETRIEVE-CALCULATE prompt* cell of the notebook (or call `make_question` directly) with the values you verified.

Run the **closed-book probe** before moving on: with `web_search`,
`wikipedia_search`, `arxiv_search`, `ibge_municipios`, `ibge_dados`,
`crossref_search` and `visit_webpage` disabled, the question must
*not* be answerable. Failing that probe is the normal way to discover that a hinge
is a household-name fact — see [`docs/task-hardness-rules.md`](docs/task-hardness-rules.md).

### Step 3 — Verify the answer and gather the sources

Confirm the `ground_truth` against a second source and assemble the `sources` list — one entry per step of the chain, each with a `note` explaining what its URL proves (see [Verification sources](#verification-sources-sources)). This is the most time-consuming step; it is also what lets a reviewer approve the sample with confidence.

### Step 4 — Build and append the sample

Open [`tools/add_sample.ipynb`](tools/add_sample.ipynb) and use the cells in order:

1. **Setup** — locates the repository and puts `tools/` on `sys.path`. Run once per session.
2. **Generate a RETRIEVE-CALCULATE prompt** *(optional)* — prints the `prompt` with the expression already substituted, plus the answer. Copy both into the next cell.
3. **Fill me in** — the only cell you edit per sample:
   - `OUTPUT_FILE`: the `.jsonl` that will receive the sample (created if missing);
   - `PROMPT`, `GROUND_TRUTH`, `ANSWER_TYPE` and the remaining answer fields;
   - `SOURCES`: the source list from step 3.
4. **Build and append** — builds the `id` (md5 of the `prompt`), validates the fields and **appends** the sample to the file. If anything is wrong it is not written, and the problems are listed. The same `prompt` is never appended twice.

If you prefer to write by hand, the notebook writes exactly this object:

```python
import hashlib
import json

handle = "johndoe"  # your GitHub handle
data = "2026-09-22"  # today's date (YYYY-MM-DD)
filename = f"data/new_data/{handle}-{data}.jsonl"

prompt = "Qual é a capital do Acre?"
sample = {
    "id": hashlib.md5(prompt.encode("utf-8")).hexdigest(),
    "prompt": prompt,
    "ground_truth": "Rio Branco",
    "sources": [
        {
            "url": "https://pt.wikipedia.org/wiki/Rio_Branco_(Acre)",
            "note": "Rio Branco é a capital do estado do Acre",
        },
        {
            "url": "https://servicodados.ibge.gov.br/api/v1/localidades/municipios/1200401",
            "note": "IBGE: município de Rio Branco (AC), código 1200401",
        },
    ],
}

with open(filename, "a", encoding="utf-8") as f:
    f.write(json.dumps(sample, ensure_ascii=False) + "\n")
```

**Where to save it:** add a new `.jsonl` file under [`data/new_data/`](data/new_data/). **Do not edit `data/eval.jsonl` directly.** We recommend the format `github-handle-YYYY-MM-DD.jsonl`:

- `johndoe-2026-08-14.jsonl`
- `maria-silva-2026-08-15.jsonl`

If the file already exists (for example if you contribute again on the same day), append a short suffix to keep it unique, such as `johndoe-2026-08-14-b.jsonl`.

### Step 5 — Validate the file

Run the last cell of the notebook (*re-check every sample in `OUTPUT_FILE`*). It re-applies the rules below to every sample in the file. Alternatively, run this snippet directly:

```python
import glob
import json
import sys

sys.path.insert(0, "src")  # run from the repository root
from evidencequest.grader import AnswerSpec

for path in glob.glob("data/new_data/*.jsonl"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            assert {"id", "prompt", "ground_truth", "sources"} <= set(sample), sample
            # Sources are required and each one needs url + note.
            assert sample["sources"], sample
            for source in sample["sources"]:
                assert {"url", "note"} <= set(source), sample
                assert source["url"].startswith("http"), sample
                assert source["note"].strip(), sample
            # Raises ValueError on an unknown answer_type or an unparseable
            # answer_precision / answer_rtol / answer_ordered (e.g. "0,005").
            AnswerSpec.from_row(sample)
print("All samples are valid.")
```

### Checklist before the pull request

- [ ] The question **cannot** be answered from memory (insufficient parametric knowledge) — verified with the [closed-book probe](docs/task-hardness-rules.md).
- [ ] The question does not state a fact the answer depends on, nor name the entity to identify.
- [ ] The question requires at least one tool and, preferably, more than one step.
- [ ] The answer exists in a public source and is correct (checked against a second source).
- [ ] The `ground_truth` is short and unambiguous, and the `answer_type` describes how to grade it — for a non-numeric type, the grader was tested on accepted and rejected variants (see [Answer types the grader understands](#answer-types-the-grader-understands)).
- [ ] The `prompt` is written in Brazilian Portuguese (pt-BR).
- [ ] Every sample has `sources` with `url` + `note` for **each** step of the chain.
- [ ] Those sources cover everything the task needs, so the local snapshot can be rebuilt with them (maintainers: rerun `tools/build_local_snapshot.py build` and `evidencequest-local verify --tasks` before a release).
- [ ] The `id` is the md5 of the `prompt` (the notebook does this automatically).
- [ ] The validation snippet in step 5 prints `All samples are valid.`

---

## Submitting your contribution

**Never work directly on `main`.** Create a short, descriptive branch for each change:

```bash
git checkout -b add-samples
```

Make your changes (samples in `data/new_data/`, or code/doc fixes) and keep each PR focused on a single thing. Write commit messages in the **imperative mood** ("Add", not "Added") and explain **what** changed and **why**:

```bash
git add data/new_data/johndoe-2026-09-22.jsonl
git commit -m "Add 10 new samples"
git push -u origin add-samples
```

Then open a pull request on GitHub, with a **short, clear title** and a **description** of what you added and why. If you are fixing an issue, reference it with `Fixes #<issue-number>`.

A maintainer will review your PR and either merge it or suggest changes. If changes are requested, push new commits to your branch — they will show up in the PR automatically.

---

## Releasing new versions

Submitted samples are reviewed by the maintainers. Once accepted they live in `data/new_data/` in this repository. As new benchmark versions are prepared, the approved samples are versioned and pushed to the dataset repository on the Hugging Face Hub:

**https://huggingface.co/datasets/Polygl0t/EvidenceQuest**

You do not need to do anything at this stage. The maintainers take care of versioning and publishing.

---

## Development environment and style

The repository uses [Ruff](https://docs.astral.sh/ruff/) for linting and formatting (configured in `pyproject.toml`, 100-character line length and double quotes). Before committing code changes:

```bash
pre-commit run --all-files
# or, directly:
ruff check --fix .
ruff format .
```

Follow [PEP 8](https://peps.python.org/pep-0008/) for any Python code. For code fixes, prefer small, focused diffs: bug fixes are usually a few lines and do not need long comments, new docstrings or new functions. Write the `prompt` of new samples in Brazilian Portuguese (pt-BR).

---

## Getting help

- Questions, question ideas and sample proposals: open an [issue](https://github.com/Polygl0t/EvidenceQuest/issues).
- Before opening an issue, it is worth running `python tools/scout_sample_sources.py --list-sources` and checking the [Weaving techniques](#weaving-techniques-in-detail) and [Verification sources](#verification-sources-sources) sections.
- This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold it.
