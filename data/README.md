---
dataset_info:
- config_name: data
  features:
  - name: id
    dtype: string
  - name: prompt
    dtype: string
  - name: ground_truth
    dtype: string
  - name: sources
    list:
      - name: url
        dtype: string
      - name: note
        dtype: string
  - name: answer_type
    dtype: string
  - name: answer_aliases
    list: string
  - name: answer_precision
    dtype: float64
  splits:
  - name: test
    num_bytes: 99130
    num_examples: 120
  download_size: 99130
  dataset_size: 99130
configs:
- config_name: data
  default: true
  data_files:
  - split: test
    path: data/test-*
language:
- pt
license: apache-2.0
pretty_name: EvidenceQuest
size_categories:
- n<1K
tags:
- portuguese
- brazilian-portuguese
- evaluation
- agents
- tool-use
- evidence-grounded
task_categories:
- text-generation
---
# EvidenceQuest 🧭

**A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents** — a Brazilian Portuguese (pt-BR) benchmark of web-agent tasks.

## Overview

**EvidenceQuest** contains **120 tasks with a single, unambiguous answer**, all written in **Brazilian Portuguese (pt-BR)**. Every task is *woven*: its answer depends on a chain of facts that has to be retrieved from long-lived public sources, combined across pages, and transformed arithmetically.

The benchmark is designed so that a score measures an agent's ability to perform the task, not its ability to recall information, exploit a judge, or benefit from favorable infrastructure:

- **Capability isolation.** Answers sit at the end of retrieval chains rather than in parametric memory, and a closed-book mode (no tools) measures how much of the benchmark can be solved without retrieval.
- **Evaluation verifiability.** Gold answers are short and typed, and a deterministic grader checks them. No LLM-as-a-judge is involved.
- **Grader reliability.** The grader's verdicts were manually reviewed on correct and incorrect answers (see the [GitHub repository](https://github.com/Polygl0t/EvidenceQuest/blob/main/docs/grader-verification.md)).
- **Environmental reproducibility.** A frozen [local snapshot](#local-snapshot-deterministic-offline-evaluation) serves every tool offline, so results do not depend on search APIs, page edits or service uptime.

Model results are on the [leaderboard](https://github.com/Polygl0t/EvidenceQuest/tree/main/leaderboard), and the traces of the recorded runs are in [`Polygl0t/EvidenceQuest-traces`](https://huggingface.co/datasets/Polygl0t/EvidenceQuest-traces).

## Dataset format

| Field | Description |
|-------|-------------|
| `id` | Unique identifier of the task (the md5 of its `prompt`) |
| `prompt` | The question, in pt-BR, ending with an explicit answer-format instruction |
| `ground_truth` | The expected answer |
| `sources` | The evidence chain behind the answer: 2–8 `{"url", "note"}` objects, one per step of the reasoning |
| `answer_type` | How the grader interprets `ground_truth` (e.g., `integer`, `float`) |
| `answer_aliases` | Accepted alternative answers |
| `answer_precision` | Absolute tolerance for a numeric gold |

The evaluation harness reads `prompt`, `ground_truth` and the `answer_*` fields only. The information in `sources` can never affect a score; it is there for human verification.

## Task Weaving techniques

Each task is built by combining one or more of the five Task Weaving techniques (most tasks combine two or three):

- `MULTI-HOP-RETRIEVAL`: follow a chain of facts across pages
- `TEMPORAL-SNAPSHOT`: a value tied to a specific date or census
- `FILTER-AND-INTERSECT`: identify an entity by ranking or filtering a table
- `RETRIEVE-CALCULATE`: retrieve values and combine them arithmetically
- `EXTRACT-OBSCURE-FACT`: a fact buried in a low-salience field

## Evidence sources

The 414 source entries are spread over four public, long-lived families:

| Source family | Entries | Share | What the tasks take from it |
|---------------|---------|-------|-----------------------------|
| IBGE — SIDRA and `servicodados` APIs (`apisidra.ibge.gov.br`, `servicodados.ibge.gov.br`) | 255 | 62 % | municipal population, territorial area, population density, municipal GDP value added, cattle herds |
| Portuguese Wikipedia (`pt.wikipedia.org`) | 125 | 30 % | identifying people, works and places from described attributes (birthplace, authorship, founding) |
| Crossref (`api.crossref.org`) | 32 | 8 % | bibliographic records of mid-tail articles: author counts, page ranges, publication years |
| arXiv (`arxiv.org`) | 2 | <1 % | the submission dates of preprint / papers |

## Evaluation protocol

A task is attempted by a [smolagents](https://github.com/huggingface/smolagents) `CodeAgent` that can search the web, search Wikipedia, query arXiv, open pages and run Python; the agent's final answer is compared against `ground_truth` with the typed grader described above, which gives an exact per-task success rate. The harness — tool set, system prompts, and everything else — lives in the companion repository: **<https://github.com/Polygl0t/EvidenceQuest>**.

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("Polygl0t/EvidenceQuest", split="test")
print(dataset[0])
#{
#  "id": "2733063f155a06f4fc85eec1dc98288d",
#  "prompt": "O matemático brasileiro nascido em 7 de abril de 1949, conhecido por ter descoberto a superfície mínima que leva o seu sobrenome, nasceu em um município do interior do Paraná. Qual era a população residente no Censo Demográfico de 2000 desse município, segundo o IBGE? Responda apenas com o número inteiro de habitantes, sem separador de milhar e sem outras palavras.",
#  "ground_truth": "7851",
#  "sources": [{"url": "https://pt.wikipedia.org/wiki/Celso_Jos%C3%A9_da_Costa", "note": "Celso José da Costa: nascimento em Congonhinhas (PR), 7 de abril de 1949; descobriu a Superfície Costa"}, {"url": "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000", "note": "Congonhinhas (PR) — IBGE agregado 200, variável 93, período 2000: 7851 habitantes"}],
#  "answer_type": "integer",
#  "answer_aliases": []
#}

```

## Local snapshot (deterministic offline evaluation)

Scores from live tools depend on provider uptime, search-ranking changes and page edits. The harness therefore also has a **local mode** (`--env local`): every network tool (`web_search`, `visit_webpage`, `wikipedia_search`, `arxiv_search`, `crossref_search`, `ibge_municipios`, `ibge_dados`) is answered from a frozen snapshot by a small mock API server, so the same model, snapshot and seed give the same observations, byte for byte. The tools, prompts and output formats are the same as in live mode; only the transport changes.

The snapshot lives in the `local_snapshot/` folder of this repository. It is **not** a dataset split: `load_dataset("Polygl0t/EvidenceQuest")` only loads the 120 tasks, and the harness downloads the snapshot itself.

### Using it

```bash
# Clone the EvidenceQuest repository and navigate into it
git clone https://github.com/Polygl0t/EvidenceQuest.git
cd EvidenceQuest

# Install the local development dependencies
pip install -e ".[local]"

# download local_snapshot/ (checksums verified against manifest.json) into ./local_snapshot
evidencequest-local download --revision 3f8c728516fccc0877a0368cd7a6b30847c40580

# evaluate with the snapshot server running inside the harness
evidencequest --model-type vllm --model-id <model> --env local --local-autostart --local-data local_snapshot
```

Pin `--revision` to the commit of this repository you evaluated against: runs record the snapshot's sha256 and date in `run_config.json`, but only a pinned revision guarantees that someone else downloads the same files.

### Files

| File | Size | Content |
| --- | --- | --- |
| `snapshot.parquet` | 1.7 GB | What the server reads: one row per servable item (columns `doc_id`, `service`, `request_key`, `url`, `lang`, `status`, `content_type`, `body`, `markdown`, `title`, `snippet`, `search_text`, `fetched_at`) |
| `provenance.parquet` | 0.5 MB | For audits only, never read by the server: which tasks and source URLs each item came from, its role (`gold`, `confounder`, `harvested`, `bulk`) and answer-leak flags |
| `golden.parquet` | 0.1 MB | Raw live responses captured at build time for the IBGE source URLs and error probes, used to check that local answers match live ones |
| `manifest.json` | 4 KB | Schema version, snapshot date, sha256 and row count of every file, rows per service, library versions used to render pages, IBGE and web-search build details |
| `verify.md`, `verify.json` | — | Shows if all relevant golden samples have matching local answers |
| `local_build_cache.tar.zst` | 0.9 GB | Every raw response the builder downloaded (can be used to rebuild the snapshot); not needed for evaluation |
| `local_build_cache.sha256` | — | sha256 of the archive |

> **IMPORTANT:** The local snapshot operates in a **closed-world setting. A page not included in the snapshot is treated as non-existent (404), so local evaluations are isolated from live web changes. This makes local results reproducible and independent of the current state of the web, but inherently different from live evaluations.**

### Contents

| Service | Rows | What the rows are |
| --- | ---: | --- |
| `web` | 5,298 | Web pages: raw HTML plus the markdown `visit_webpage` returns, rendered once with the pinned `markdownify` |
| `wikipedia` | 2,043 | Wikipedia articles (pt and en): MediaWiki `info` + plain-text `extracts` + redirects |
| `ibge_sidra` | 555 | Whole SIDRA tables, one row per (table, level, variable, period), for Brazil, the 27 states and the 5,570 municipalities |
| `ibge_agregados` | 552 | The same tables in the `servicodados` agregados JSON layout (see below) |
| `crossref` | 500 | Crossref works |
| `arxiv` | 26 | arXiv Atom entries |
| `ibge_localidades` | 3 | The state and municipality lists |
| **Total** | **8,977** | |

The snapshot was built with [`tools/build_local_snapshot.py`](https://github.com/Polygl0t/EvidenceQuest/blob/main/tools/build_local_snapshot.py) from the `sources` of the 120 tasks. Please check our GitHub repository for the exact sources and the build procedure (<https://github.com/Polygl0t/EvidenceQuest/>).

## Licences and Takedown

EvidenceQuest (the tasks) are released under an [Apache 2.0 license](https://www.apache.org/licenses/LICENSE-2.0). In regards to the local snapshot data, the individual sources retain their original licenses and terms of use.

Wikipedia text is CC BY-SA 4.0 (attribution: the contributors of each article, linked by its `url`); IBGE statistics are open public data; Crossref and arXiv metadata are CC0. Third-party web pages remain under their owners' terms; they are included as captured, with their URLs, only to make the evaluation reproducible. To have a page removed, open a discussion on this dataset or an issue in the [GitHub repository](https://github.com/Polygl0t/EvidenceQuest/issues).

## Contributing

The benchmark grows through contributed tasks. Visit our [GitHub repository](https://github.com/Polygl0t/EvidenceQuest/blob/main/CONTRIBUTING.md) for guidelines on contributing new tasks.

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

## Acknowledgments

Polyglot is a project funded by:

- The German Federal Ministry of Education and Research (BMBF) and the Ministry of Culture and Science of the State of North Rhine-Westphalia (MWK) as part of TRA Sustainable Futures (University of Bonn) and the Excellence Strategy of the federal and state governments.
- The German Federal Ministry of Research, Technology and Space (BMFTR) through the AI Methods Verbundprojekt SciLiTERA.
- The State of North Rhine-Westphalia, through the Lamarr Institute for Machine Learning and Artificial Intelligence.

We also gratefully acknowledge access to the Marvin and Bender clusters, hosted by the University of Bonn and maintained by the university’s High Performance Computing Team. We also appreciate the support team that maintains the Bonn Analysis Facility (BAF) for its constant support and maintenance of the infrastructure we all share.

In addition to these local computing resources, we gratefully acknowledge the Gauss Centre for Supercomputing e.V. (www.gauss-centre.eu) for funding this project by providing computing time on the GCS Supercomputer JUPITER Booster at the Jülich Supercomputing Centre.
