# Live vs. Local Analysis: Is the Local Environment a Good Proxy?

The local environment ([`docs/local-environment.md`](local-environment.md)) serves every external tool from a frozen snapshot through a mock API. It is meant to make EvidenceQuest reproducible and independent of the uptime of external services. Because it is a closed world, it cannot reproduce the live web exactly. This report asks whether **local scores can stand in for live scores**, and whether the local mode helps us tell environment failures apart from model failures.

We ran ten models on the **same 120 tasks**, once in each environment. Decoding and agent settings are identical within each pair (20 steps, the same context window and the same `max_new_tokens`; these differ between models, e.g. 32,768 / 4,096 for `amalia-9b-0626-dpo` and `Tucano3-4B-Instruct`, 262,144 / 8,192 for `lumi-4b`). The system prompt is identical within every pair.

That gives 2,400 attempts (1,200 pairs). Every table and test below comes from [`tools/analyze_live_vs_local.py`](../tools/analyze_live_vs_local.py); trace excerpts were read from each run's `raw_traces/`. Accuracy is the leaderboard's *answer accuracy*: an attempt counts whenever its recorded answer matches the gold (`answer_match`).

## Verdict

**Yes: with ten models, the local mode is still a good proxy for the live benchmark, and it is what lets us tell a broken environment from a weak model.**

- **Aggregate level.** Pooled accuracy is 45.7% live and 48.9% local (+3.2 pp; 95% CI +0.9 to +5.5; McNemar p = 0.006). With ten models this gap is now statistically detectable, but it comes entirely from live runs whose search was degraded (see below). On the five runs with healthy live search, the gap is **0.0 pp** (56.8% in both; CI −3.3 to +3.2; p = 1.00).
- **Ranking.** All four tiers keep the same members (≥ 94%, 65–80%, 28–50%, ≤ 11.7%). Pearson r = 0.99, Spearman ρ = 0.95, Kendall τ = 0.86. Of the 45 model pairs, three swap order and one is tied in one environment. One swap is a one-task difference at the ceiling; the other two are caused by live search failures.
- **One model changes significantly after correcting for ten tests:** `lumi-4b` (0.0% → 11.7%, Holm p = 0.001). Its live run received irrelevant search results for the whole run, so this too is an environment failure. No other model is significant after correction (next smallest Holm p = 0.058).
- **No systematic task bias.** Flips between environments do not pile up on particular tasks more than chance would predict (sign-permutation p = 0.26).
- **The live search was degraded in five of the ten live runs, in three different ways:** transport timeouts, empty result lists, and lists of irrelevant pages. Both of the largest live/local gaps (`qwen3.5-4b`, `lumi-4b`) trace back to these failures, not to a local artifact.
- **Model-side failures reproduce in both environments.** The share of attempts ending at the step limit, the share of steps whose code fails, and the share of repeated actions correlate at r ≥ 0.97 between environments. The local run can therefore confirm that a low score is the model's own (`gemma-3-gaia-pt-br-4b-it`, `amalia-9b-0626-dpo`) or reveal that it is not (`lumi-4b`).

## Per-model results

**Table 1. Accuracy per model (120 tasks each).**

| Model | Live % [95% CI] | Local % [95% CI] | Δ pp | Both ✓ | Live only | Local only | Disagree % | Noise bound % | κ | McNemar p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.8-27b` | 99.2 [95.4, 99.9] | 98.3 [94.1, 99.5] | −0.8 | 118 | 1 | 0 | 0.8 | 2.5 | 0.66 | 1.000 | 1.000 |
| `qwen3.6-35b-a3b` | 94.2 [88.4, 97.1] | 99.2 [95.4, 99.9] | +5.0 | 113 | 0 | 6 | 5.0 | 6.4 | 0.24 | 0.031 | 0.250 |
| `s5-nano` | 79.2 [71.1, 85.5] | 78.3 [70.1, 84.8] | −0.8 | 84 | 11 | 10 | 17.5 | 33.5 | 0.48 | 1.000 | 1.000 |
| `qwen3.5-4b` | 65.0 [56.1, 72.9] | 80.0 [72.0, 86.2] | +15.0 | 67 | 11 | 29 | 33.3 | 39.9 | 0.19 | 0.006 | 0.058 |
| `lfm2.5-24b-a2b` | 50.0 [41.2, 58.8] | 44.2 [35.6, 53.1] | −5.8 | 34 | 26 | 19 | 37.5 | 49.8 | 0.25 | 0.371 | 1.000 |
| `qwen3-4b` | 35.8 [27.8, 44.7] | 38.3 [30.1, 47.3] | +2.5 | 26 | 17 | 20 | 30.8 | 46.7 | 0.34 | 0.743 | 1.000 |
| `Tucano3-4B-Instruct` | 28.3 [21.0, 37.0] | 33.3 [25.5, 42.2] | +5.0 | 26 | 8 | 14 | 18.3 | 42.7 | 0.57 | 0.286 | 1.000 |
| `amalia-9b-0626-dpo` | 5.0 [2.3, 10.5] | 4.2 [1.8, 9.4] | −0.8 | 2 | 4 | 3 | 5.8 | 8.7 | 0.33 | 1.000 | 1.000 |
| `lumi-4b` | 0.0 [0.0, 3.1] | 11.7 [7.1, 18.6] | +11.7 | 0 | 0 | 14 | 11.7 | 11.0 | 0.00 | < 0.001 | 0.001 |
| `gemma-3-gaia-pt-br-4b-it` | 0.0 [0.0, 3.1] | 1.7 [0.5, 5.9] | +1.7 | 0 | 0 | 2 | 1.7 | 1.7 | 0.00 | 0.500 | 1.000 |
| **All** | 45.7 [42.9, 48.5] | 48.9 [46.1, 51.7] | +3.2 | 470 | 78 | 117 | 16.3 | — | — | 0.006 | — |

Column definitions:

- *Both ✓*: tasks solved in both environments.
- *Live only* / *Local only*: tasks solved in one environment and not the other.
- *Disagree*: the share of tasks with different outcomes.
- *Noise bound*: 2p̄(1−p̄), where p̄ is the model's mean accuracy over both runs. This is the largest disagreement that two independent samples of the same model could produce in the *same* environment (by concavity, equality holds only if every task has the same difficulty).
- *McNemar p*: exact two-sided test on the discordant pairs. *Holm p*: the same p-value after Holm correction over the ten models.
- κ is uninformative for models at the floor (it is 0 whenever one run solves nothing).

Seven of the ten models move by 5 pp or less, well inside their confidence intervals. `lumi-4b` is the only model whose disagreement (11.7%) exceeds its noise bound (11.0%). The larger moves have specific causes, discussed next.

## Where the environments disagree

### 1. Live search failed in five of the ten runs

We call a live run *search-degraded* when more than 10% of its `web_search` responses failed or came back empty, or more than 10% of the judged result lists were irrelevant. Five runs qualify, and they show three distinct failure modes:

| Live run (start) | Model | Failure mode | `web_search` failed / empty / irrelevant |
|---|---|---|---|
| 2026-11-09 13:59 | `s5-nano` | timeouts + empty | 33% / 60% / — |
| 2026-11-09 17:35 | `qwen3.5-4b` | timeouts + empty | 42% / 56% / — |
| 2026-11-13 11:55 | `Tucano3-4B-Instruct` | timeouts + empty | 70% / 25% / — |
| 2026-11-14 13:08 | `gemma-3-gaia-pt-br-4b-it` | empty | 0% / 99% / — |
| 2026-11-19 13:57 | `lumi-4b` | irrelevant results | 6% / 9% / 94% |

All timeouts are the same error (`TimeoutException: error sending request for url (https://html.duckduckgo.com/html/)`): 1,097 of them across the live runs. Empty responses (1,015) come back even for simple queries such as "área territorial do Acre". The five healthy live runs saw 0–3% failures, 0–5% empty lists and 0–3% irrelevant lists. Like `s5-nano` before it, `Tucano3-4B-Instruct` shows the outage starting during the run: its first six searching attempts succeed, and nearly every later one fails. In the `gemma-3-gaia-pt-br-4b-it` run, only the first searching attempt gets results.

*Irrelevant* is another failure mode. A result list counts as irrelevant when none of its query's content words occurs in it. It is judged on agent steps with a single `web_search` call and a literal (or literally assigned) query. On healthy runs the check flags 0–4% of lists in either environment, which bounds its false-positive rate.

We call an attempt *broken-search* when every one of its `web_search` calls failed or came back empty, and *irrelevant-search* when most of its judged result lists were irrelevant.

**Table 2. Attempts hit by degraded live search.**

| Model | Kind | Attempts | Live correct | Local correct (same tasks) | McNemar p | Max-steps live / local | Mean time live / local (s) | Other attempts, live vs local |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.5-4b` | broken | 67 | 37 (55%) | 52 (78%) | 0.004 | 27 / 8 | 353 / 77 | 41/53 vs 44/53 |
| `s5-nano` | broken | 65 | 47 (72%) | 48 (74%) | 1.000 | 18 / 15 | 141 / 87 | 48/55 vs 46/55 |
| `Tucano3-4B-Instruct` | broken | 92 | 18 (20%) | 27 (29%) | 0.049 | 70 / 54 | 165 / 89 | 16/28 vs 13/28 |
| `gemma-3-gaia-pt-br-4b-it` | broken | 36 | 0 (0%) | 1 (3%) | 1.000 | 22 / 31 | 197 / 236 | 0/84 vs 1/84 |
| `lumi-4b` | irrelevant | 64 | 0 (0%) | 13 (20%) | < 0.001 | 61 / 41 | 193 / 340 | 0/56 vs 1/56 |

- **`qwen3.5-4b`'s +15.0 pp local advantage comes entirely from the 2026-11-09 outage.** On the 53 attempts with working search, the two environments agree within three tasks (41 vs 44). On the 67 broken-search attempts, the live run loses 15 more tasks. It hits the step limit more than three times as often (27 vs 8), and each attempt takes 4.6× longer because every search waits for a timeout.
- **`s5-nano` comes through the same outage almost unharmed** (47 vs 48 correct). Both models react the same way: the empty-result message steers them to `wikipedia_search`, and their Wikipedia calls jump from 13–28 in the local run to 251–254 in the live run. `s5-nano` then turns that fallback, together with the structured IBGE tools, into answers. `qwen3.5-4b` mostly does not. This is the fallback mechanism already described in [`docs/DuckDuckGo_vs_Google.md`](DuckDuckGo_vs_Google.md).
- **`Tucano3-4B-Instruct` sits in between.** 92 of its 120 attempts had no working search. It falls back to Wikipedia as well (581 calls live, 138 locally) and loses 9 tasks on those attempts (18 vs 27; uncorrected p = 0.049), while it does slightly better live on the 28 attempts with working search (16 vs 13). Overall its +5.0 pp is not significant (p = 0.29).
- **`gemma-3-gaia-pt-br-4b-it` is at the floor either way** (0 vs 1 on its broken-search attempts), so the outage cannot change its score. Its failures are its own (Section 3).

This is the strongest argument for the local mode. A live score depends on the day it was measured: the same model can lose 15 pp because a third-party endpoint went down.

### 2. A silent failure: irrelevant search results (`lumi-4b`)

The `lumi-4b` live run shows a failure mode that transport-level health counters barely register. From its first attempt to its last, DuckDuckGo answered normally (a well-formed "## Resultados da Pesquisa" list), but the results had nothing to do with the query. For the query "parque nacional nascentes rio São Francisco Minas Gerais 1972 municípios", eight consecutive calls returned, among other things, a German nutrition guide, an IPL cricket merchandise store, a blog post about Claude Code account bans, an adult video site, Reddit's front page, an apartment complex in Alabama, a Google support thread and Russian company registries. Each repetition of the same query returned different unrelated pages. Of 940 judged result lists in this run, 94% were irrelevant; the same check flags 0% of the 646 judged lists in `lumi-4b`'s local run.

The model's reaction is to repeat the query. In the local run, the same task takes three steps: one search returns the Serra da Canastra national park, one `ibge_dados` loop fetches the six municipalities' 1991 populations, and the agent answers correctly. Live, it issues the same `web_search` call in all 20 steps and never reaches `ibge_dados`. Across the 64 irrelevant-search attempts, `lumi-4b` makes 1,083 `web_search` calls live against 541 locally and hits the step limit on 61 of them (41 locally). Thirteen of its fourteen local successes are among these attempts.

Without the local run, `lumi-4b`'s 0/120 would read as total model failure. With it, the score splits into a weak model (11.7% locally, 74% step-limit rate, 73% repeated actions) and a broken environment that pushed it to zero. Our 10% failed-or-empty threshold flags this run only by a small margin (15%), and for the wrong reason; the relevance check catches it directly.

### 3. The floor: failures both environments reproduce

`gemma-3-gaia-pt-br-4b-it` and `amalia-9b-0626-dpo` score 0–5.0% in both environments, and they fail the same way in both:

- **`gemma-3-gaia-pt-br-4b-it`** cannot write runnable code: 73% (live) and 76% (local) of its steps fail to parse or execute, mostly with `SyntaxError`. It hits the step limit in 76% / 79% of attempts.
- **`amalia-9b-0626-dpo`** writes code that runs but parses tool output by hand, e.g. `int(pop_data.split(':')[1].strip())`, which raises `ValueError` on the Markdown that the tools return. 93% / 95% of its steps end in an error, and it hits the step limit in 71% / 78% of attempts.

Here the local run does the opposite job from Section 2: it shows that the environment is not to blame. Neither model's failure rate, error type or step-limit rate depends on which environment served the tools.

### 4. The closed-world index sometimes hides a shortcut

The local environment has the opposite failure mode. The snapshot's search index contains only what the builder harvested, so a shortcut that the open web happens to offer can be missing.

- **The clearest case** is still the task asking for the municipality with the largest area in Piauí. It is the only task that three models solve live and not locally, and no new model solves it in either environment. Live, a DuckDuckGo snippet from *Lista de municípios do Brasil por área* names the answer outright ("Piauí ; Maior município, Uruçuí, …"). The local index has no such snippet. The Wikipedia list page returns 403 in both environments, so weaker models keep searching. `qwen3-4b` settles on the wrong municipality (São Raimundo Nonato), and `qwen3.5-4b` and `lfm2.5-24b-a2b` run out of steps. The intended path, `ibge_dados` with only `uf` (a state ranking), works in both environments, and the models that use it solve the task in both.
- **`lfm2.5-24b-a2b` on the ranking family (C) is the only model × family cell with a notable drop:** 15 correct live, 7 local (10 live-only vs 2 local-only; uncorrected p = 0.04). Eight of its ten live-only C tasks end at the step limit locally. On those tasks it issues 66 `web_search` calls locally against 13 live, and 15 `ibge_dados` calls against 30. It searches instead of querying the structured tool. None of the four new models shows a comparable drop on any family.
- **The effect is small and goes both ways.** `lfm2.5-24b-a2b` gains on family B (15 → 22), and the pooled family differences on healthy runs stay within ±8 pp (Table 3).
- **Five tasks are solved by at least three more models locally than live.** All five involve `qwen3.5-4b`, and four each involve `s5-nano` and `lumi-4b`: they are effects of degraded live search, not of the snapshot.

The local mode therefore rewards using the structured tools as intended, a little more than the live web does. We consider this acceptable for a benchmark about weaving evidence from authoritative sources, but it is a real difference.

## Task difficulty and families

The per-task solve counts (0–10 models) correlate at r = 0.66 between environments, and 92 of the 120 tasks are within ±1 solver of each other. On the five healthy runs, 110 of 120 tasks are within ±1 (r = 0.47; the range is only 0–5 solvers). Every task is solved by at least one model locally; one task is unsolved live and solved locally only by `qwen3.6-35b-a3b`. No task is solved by all ten models (the floor models solve almost nothing).

**Table 3. Correct answers per family (live / local).**

| Model | A (27) | B (28) | C (26) | D (12) | E (15) | F (12) |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3.8-27b` | 27 / 27 | 28 / 27 | 26 / 26 | 11 / 11 | 15 / 15 | 12 / 12 |
| `qwen3.6-35b-a3b` | 27 / 27 | 26 / 28 | 25 / 26 | 10 / 11 | 14 / 15 | 11 / 12 |
| `s5-nano` | 25 / 27 | 26 / 27 | 22 / 20 | 7 / 8 | 9 / 8 | 6 / 4 |
| `qwen3.5-4b` | 20 / 23 | 17 / 24 | 17 / 20 | 5 / 8 | 11 / 14 | 8 / 7 |
| `lfm2.5-24b-a2b` | 20 / 16 | 15 / 22 | 15 / 7 | 4 / 4 | 5 / 3 | 1 / 1 |
| `qwen3-4b` | 18 / 20 | 12 / 14 | 8 / 6 | 2 / 2 | 2 / 3 | 1 / 1 |
| `Tucano3-4B-Instruct` | 18 / 19 | 13 / 15 | 1 / 1 | 2 / 4 | 0 / 1 | 0 / 0 |
| `amalia-9b-0626-dpo` | 1 / 2 | 4 / 2 | 1 / 0 | 0 / 0 | 0 / 1 | 0 / 0 |
| `lumi-4b` | 0 / 5 | 0 / 8 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| `gemma-3-gaia-pt-br-4b-it` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |
| **All (% of attempts)** | 57.8 / 61.5 | 50.4 / 60.0 | 44.2 / 41.5 | 34.2 / 40.0 | 37.3 / 40.0 | 32.5 / 30.8 |
| **Healthy runs only (%)** | 68.9 / 68.1 | 60.7 / 66.4 | 57.7 / 50.0 | 45.0 / 46.7 | 48.0 / 49.3 | 41.7 / 43.3 |

The families are those of [`docs/closed-book-analysis.md`](closed-book-analysis.md), assigned by the same classifier to the current `data/eval.jsonl`. The difficulty ordering of the families is preserved: single-value families (A–C) are easier than multi-operand expressions (D–F) in both environments. `Tucano3-4B-Instruct` shows a sharp version of this split in both environments: 31–34 correct on A–B, at most 6 on C–F. The largest family shift is B (+9.6 pp locally), which comes mostly from `lumi-4b` (+8), `qwen3.5-4b` and `lfm2.5-24b-a2b` (+7 each); the first two are degraded live runs. C (−2.7 pp overall, −7.7 pp on healthy runs) comes mostly from `lfm2.5-24b-a2b`, discussed above.

## Do agents behave the same way?

**Table 4. Behaviour and environment health.**

| Model | Env | Max-steps % | Mean steps | Tokens (k) | Time (s) | `web_search` responses | Failed % | Empty % | Irrelevant % | `wikipedia_search` calls | Structured calls / attempt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.8-27b` | live | 1 | 4.3 | 54 | 63 | 75 | 0 | 0 | 0 | 20 | 3.0 |
| | local | 2 | 4.6 | 47 | 39 | 91 | 0 | 0 | 0 | 30 | 3.3 |
| `qwen3.6-35b-a3b` | live | 2 | 5.3 | 62 | 29 | 140 | 0 | 0 | 0 | 24 | 3.1 |
| | local | 0 | 5.0 | 48 | 19 | 92 | 0 | 0 | 0 | 31 | 3.4 |
| `s5-nano` | live | 21 | 9.7 | 148 | 103 | 409 | 33 | 60 | 0 | 254 | 4.5 |
| | local | 19 | 9.6 | 162 | 84 | 412 | 0 | 0 | 4 | 28 | 2.8 |
| `qwen3.5-4b` | live | 24 | 9.6 | 221 | 222 | 385 | 42 | 56 | 0 | 251 | 4.6 |
| | local | 12 | 7.0 | 116 | 95 | 248 | 0 | 0 | 0 | 13 | 3.2 |
| `lfm2.5-24b-a2b` | live | 35 | 12.3 | 194 | 87 | 362 | 3 | 0 | 0 | 15 | 2.3 |
| | local | 41 | 12.8 | 185 | 63 | 523 | 0 | 0 | 0 | 52 | 2.7 |
| `qwen3-4b` | live | 34 | 9.9 | 161 | 101 | 518 | 0 | 0 | 0 | 57 | 12.1 |
| | local | 29 | 9.0 | 140 | 56 | 679 | 0 | 0 | 0 | 51 | 10.4 |
| `Tucano3-4B-Instruct` | live | 66 | 15.1 | 217 | 139 | 1,003 | 70 | 25 | 0 | 581 | 6.7 |
| | local | 57 | 13.5 | 245 | 83 | 1,208 | 0 | 0 | 0 | 138 | 3.2 |
| `amalia-9b-0626-dpo` | live | 71 | 15.1 | 342 | 418 | 712 | 2 | 5 | 3 | 547 | 42.1 |
| | local | 78 | 16.2 | 381 | 403 | 725 | 0 | 0 | 0 | 859 | 55.5 |
| `lumi-4b` | live | 86 | 17.4 | 691 | 609 | 1,231 | 6 | 9 | 94 | 30 | 2.6 |
| | local | 74 | 16.0 | 771 | 686 | 776 | 0 | 0 | 0 | 20 | 4.6 |
| `gemma-3-gaia-pt-br-4b-it` | live | 76 | 15.9 | 390 | 305 | 156 | 0 | 99 | — | 54 | 7.0 |
| | local | 79 | 16.6 | 390 | 296 | 147 | 0 | 0 | 0 | 33 | 5.1 |

*Structured* counts calls to `ibge_dados`, `ibge_municipios`, `crossref_search`, `wikipedia_search` and `arxiv_search`. Tool calls are counted from the generated code, so calls inside loops are undercounted. *Irrelevant* is the share of judged result lists (see Section 1); "—" means no list could be judged.

**Table 5. Model-side failure signatures (live / local).**

| Model | Max-steps % | Steps with code error % | Repeated-action steps % | Harness errors |
|---|---:|---:|---:|---:|
| `qwen3.8-27b` | 1 / 2 | 3 / 3 | 0 / 2 | 0 / 0 |
| `qwen3.6-35b-a3b` | 2 / 0 | 4 / 5 | 1 / 0 | 0 / 0 |
| `s5-nano` | 21 / 19 | 1 / 2 | 0 / 1 | 0 / 0 |
| `qwen3.5-4b` | 24 / 12 | 1 / 1 | 26 / 18 | 1 / 0 |
| `lfm2.5-24b-a2b` | 35 / 41 | 15 / 18 | 17 / 22 | 0 / 0 |
| `qwen3-4b` | 34 / 29 | 34 / 15 | 57 / 55 | 0 / 0 |
| `Tucano3-4B-Instruct` | 66 / 57 | 3 / 2 | 55 / 49 | 0 / 0 |
| `amalia-9b-0626-dpo` | 71 / 78 | 93 / 95 | 69 / 70 | 0 / 2 |
| `lumi-4b` | 86 / 74 | 9 / 15 | 86 / 73 | 5 / 1 |
| `gemma-3-gaia-pt-br-4b-it` | 76 / 79 | 73 / 76 | 38 / 46 | 0 / 0 |

*Repeated-action steps* are steps whose code is identical to an earlier step of the same attempt. *Harness errors* are attempts that ended with `finish_reason: error`.

Apart from the degraded runs, the agents behave very similarly in the two environments:

- **Model-side failure signatures are reproduced.** Across the ten models, the step-limit rate correlates at r = 0.97 between environments, the code-error rate at r = 0.98 and the repeated-action rate at r = 0.98 (Spearman ρ = 0.90–0.94). These are properties of the model, and the local mode preserves them. The largest within-model gaps are in degraded runs (`qwen3.5-4b` step limit, `lumi-4b` repetitions) plus `qwen3-4b`'s code-error rate (34% vs 15%), which does not change its accuracy.
- **The tool mix is nearly identical.** `web_search` is 34% of all calls live and 33% locally, `ibge_dados` 31% vs 33%, and `ibge_municipios` 17% vs 16%. The only large shift is still `wikipedia_search` (1,833 vs 1,255 calls): the three timeout runs account for 1,086 live calls against 179 locally, while `amalia-9b-0626-dpo` goes the other way (547 vs 859) because it loops on Wikipedia in both environments.
- **Live failure modes are reproduced where they are deterministic.** Wikipedia refuses `visit_webpage`'s default client with 403 in both environments (255 live, 275 local), and the local mock reproduces this, so the dead end of fetching a Wikipedia list page exists in both environments. What the local mode does *not* reproduce are transient failures: the 1,097 DuckDuckGo timeouts, the 1,015 empty and 887 irrelevant result lists, the 429/502 responses from third-party sites, and 101 live 403s from IBGE's web pages. Instead it returns 404 for URLs outside the snapshot (280 cases, mostly guessed Wikipedia, IBGE and SciELO URLs) and 400 for 17 malformed SIDRA URLs written by `s5-nano`.
- **Local search never comes back empty.** BM25 always returns a top-k list, even when the results are irrelevant. Live DuckDuckGo returns nothing when a query matches nothing. Agents therefore never see "no results" locally. With a working DuckDuckGo this almost never happened in live runs either (0–5% empty in the five healthy runs).
- **Harness errors are rare and not caused by the environment.** 9 of the 2,400 attempts ended in a harness error. Seven (`lumi-4b` 5 live + 1 local, `qwen3.5-4b` 1 live) crashed before the first step was recorded with `ValueError: Exceeds the limit (4300 digits) for integer string conversion`, on an 8,192-digit integer in the model's output. Two (`amalia-9b-0626-dpo`, local) were rejected by vLLM because the prompt reached 32,769 tokens in a 32,768-token window, which the context trimmer ([`docs/context-management.md`](context-management.md)) should prevent. Both are harness bugs to fix; they are graded as failures and do not affect the comparison.
