# Deterministic Local Environment

Given that the results of live tools depend on provider uptime, ranking changes and page edits, a deterministic local environment is necessary for (1) reproducible evaluation and (2) reliable benchmarking without external confounders (e.g., the flakiness of live services). For this, we build and use a frozen snapshot served by a local mock API server, implemented in `src/evidencequest/local/` and `tools/build_local_snapshot.py`.

Now, with `--env local`, every tool that touches the outside world (`web_search`, `visit_webpage`, `wikipedia_search`, `arxiv_search`, `ibge_municipios`, `ibge_dados`, `crossref_search`) is served from a frozen, versioned snapshot by a FastAPI mock server.

## Components

| Module | Role |
| --- | --- |
| `local/schema.py` | Column definitions, manifest helpers, constants, the `local` extra check |
| `local/canon.py` | Request canonicalization (URLs, DOIs, arXiv ids, Wikipedia titles) and URL → service classification |
| `local/inventory.py` | Requests and IBGE tables derived from the `sources` of `data/eval.jsonl` |
| `local/store.py` | `SnapshotStore`: opens `manifest.json` + `snapshot.parquet` only, checks the sha256 |
| `local/bm25.py` | In-house BM25 (fixed tokenizer, accent folding, ties broken by `doc_id`) |
| `local/ibge.py` | Slicing of bulk IBGE tables into SIDRA / agregados / localidades responses |
| `local/services.py` | Native responses per service, including each service's "empty" shape |
| `local/server.py` | FastAPI routes (`/serpapi`, `/serper`, `/web/fetch`, `/wikipedia/{lang}/w/api.php`, `/arxiv/api/query`, `/sidra/values`, `/ibge/api/v3`, `/ibge/api/v1`, `/crossref/works`, `/healthz`) |
| `local/runtime.py` | Data resolution (`--data` → `./local_snapshot/` → Hub), background-thread server, `NO_PROXY` handling, a non-loopback network guard |
| `local/verify.py` | Integrity checks and task derivation through the standard tools |
| `local/cli.py` | `evidencequest-local serve / download / verify / build / inventory` |
| `tools/build_local_snapshot.py` | Author-side builder (network), with an on-disk cache of every raw response |

## Client Side

Each tool takes an optional `base_url`, and via this URL we can control whether requests are directed to the local server or to the live endpoints. The local endpoint mimics the live endpoints as closely as possible, ensuring that the behavior of the tools remains consistent regardless of the underlying server.

`run_eval` now adds `--env`, `--local-url`, `--local-autostart` and `--local-data`. The environment is set up before the model is loaded and recorded as `environment` in `run_config.json`, `run_manifest.json` and `results.json`. The run signature gains `env`, `local_snapshot_sha256` and `local_snapshot_date` in local mode so that the provenance of the local snapshot is captured without affecting live runs.

## Snapshot Files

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
