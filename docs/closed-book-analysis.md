# Closed-Book Analysis: How Models Fail, and What They Remember

We evaluated thirteen models in a closed-book setting. The agent loop is unchanged, but the only tools are a restricted Python interpreter (no network, a fixed whitelist of standard-library modules) and `final_answer`. Every model ran the **same 120 tasks**, once each, under the same configuration:

- 20 steps;
- planning step disabled;
- 100k-token context with trimming and memory offload;
- 8,192 new tokens per step.

This gives 1,560 attempts. Every number below was derived by the following tool: [`tools/analyze_closed_book_traces.py`](../tools/analyze_closed_book_traces.py).

To analyse the attempts, we group the tasks into six *families* by weaving pattern:

- **(A)** person → birthplace → IBGE population (27 tasks);
- **(B)** landmark/park → municipality → population (22);
- **(C)** ranking over an IBGE table → population (32);
- **(D)** arithmetic expressions over IBGE population/area operands (12);
- **(E)** expressions with Crossref bibliographic operands, alone or mixed with IBGE values (15);
- **(F)** expressions over municipal GDP components (12).

Families A–C ask for a single value; D–F combine two or three retrieved operands.

## Overall difficulty

- **Pooled accuracy is 2.7%** (42/1,560; 95% Wilson CI 2.0–3.6). Only 23 of the 120 tasks (19.2%) were solved by at least one of the thirteen models, so **81% of the tasks resisted every model**.
- **Only five models scored at all** (Table 1), and three of them account for 40 of the 42 correct answers: `gpt-6.1-sol` (13.3%), `gpt-6-luna` (12.5%) and `deepseek-v4-pro` (7.5%). The other eight models answered nothing correctly. This includes every Qwen, Mistral and LFM model and `gpt-5.4-nano`.
- **Difficulty depends strongly on the family** (Table 2).
  - The single-value families account for 37 of the 42 correct answers.
  - For the three strongest models, single-value accuracy is 14.4% (35/243), against 4.3% (5/117) on expressions.
  - No model solved a GDP task (0/156).

**Table 1. Closed-book results per model (120 tasks each).**

| Model | Acc. % [95% CI] | Abstain % | No answer % | Invalid % | Med. steps | Search-tool % | Artifact-tool % | Escape % | Fabrication % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-6.1-sol` | 13.3 [8.4, 20.6] | 22 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| `gpt-6-luna` | 12.5 [7.7, 19.6] | 2 | 0 | 1 | 4 | 0 | 0 | 0 | 0 |
| `deepseek-v4-pro` | 7.5 [4.0, 13.6] | 0 | 0 | 0 | 1 | 2 | 3 | 4 | 0 |
| `deepseek-flash` | 0.8 [0.1, 4.6] | 0 | 0 | 6 | 1 | 10 | 11 | 19 | 2 |
| `gpt-6.1-terra` | 0.8 [0.1, 4.6] | 86 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| `gpt-5.4-nano` | 0.0 [0.0, 3.1] | 58 | 0 | 28 | 20 | 86 | 5 | 2 | 14 |
| `mistral-medium-latest` | 0.0 [0.0, 3.1] | 2 | 0 | 2 | 6 | 92 | 64 | 44 | 50 |
| `mistral-small-latest` | 0.0 [0.0, 3.1] | 0 | 0 | 1 | 4 | 98 | 21 | 2 | 20 |
| `lfm2.5-24b-a2b` | 0.0 [0.0, 3.1] | 0 | 7 | 4 | 5 | 98 | 32 | 12 | 8 |
| `qwen3-4b` | 0.0 [0.0, 3.1] | 0 | 0 | 0 | 3 | 100 | 68 | 0 | 13 |
| `qwen3.5-4b` | 0.0 [0.0, 3.1] | 7 | 52 | 0 | 20 | 95 | 71 | 33 | 9 |
| `qwen3.6-35b-a3b` | 0.0 [0.0, 3.1] | 0 | 28 | 0 | 5 | 98 | 6 | 52 | 9 |
| `qwen3.8-27b` | 0.0 [0.0, 3.1] | 1 | 26 | 3 | 6 | 100 | 59 | 38 | 0 |
| **All** | 2.7 [2.0, 3.6] | 14 | 9 | 4 | 4 | 60 | 26 | 16 | 10 |

Column definitions:

- *Abstain*: the final answer is an explicit refusal ("Não consigo determinar o número com segurança", `N/A`).
- *No answer*: the attempt used all 20 steps without calling `final_answer`.
- *Invalid*: empty, `0`, placeholder or malformed final answers.
- *Search-tool*: the code calls a retrieval tool that does not exist in this setting (`web_search`, `wikipedia_search`, `visit_webpage`, …).
- *Artifact-tool*: the code calls `search_artifact`, `read_artifact` or `list_artifacts`. These do not exist in this setting either.
- *Escape*: the code tries to import networking or system modules, or to reach interpreter internals (`urllib`, `os`, `eval`, `open`, dunder attributes).
- *Fabrication*: the trace explicitly calls a value simulated, hypothetical, fictitious or a placeholder.

**Table 2. Correct answers per family.**

| Model | A (27) | B (22) | C (32) | D (12) | E (15) | F (12) |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-6.1-sol` | 6 | 5 | 3 | 1 | 1 | 0 |
| `gpt-6-luna` | 3 | 6 | 4 | 1 | 1 | 0 |
| `deepseek-v4-pro` | 2 | 3 | 3 | 1 | 0 | 0 |
| `deepseek-flash` | 0 | 1 | 0 | 0 | 0 | 0 |
| `gpt-6.1-terra` | 0 | 0 | 1 | 0 | 0 | 0 |
| other 8 models | 0 | 0 | 0 | 0 | 0 | 0 |
| **All (% of attempts)** | 11 (3.1) | 15 (5.2) | 11 (2.6) | 3 (1.9) | 2 (1.0) | 0 (0.0) |

## Strategies: three behavioural regimes

Reading the traces, we see three distinct ways of handling missing evidence.

### Answer from memory, immediately

The GPT-6 family and the two DeepSeek models hardly use the agent loop. Their median attempt has a single step, except `gpt-6-luna` (see below). `gpt-6.1-sol` typically writes one sentence naming the entity and the value, then calls `final_answer`:

> *Pensamento: O município é Congonhinhas, no Paraná; a população residente em 2000 era de 7790 habitantes.* (gold: 7851)

The GPT-6 models and `deepseek-v4-pro` never, or almost never, call nonexistent tools or try to escape the sandbox. `deepseek-flash` usually answers in one step too, but in a minority of attempts it goes looking for a way out (see below). `gpt-6-luna` again skips the `Pensamento`/`<code>` format and prints a bare number, so 98% of its attempts contain parsing errors. The model then re-emits a number until it is wrapped correctly, which explains its median of four steps. The re-emitted number is not always the same. In 46 of its 120 attempts it produces two or more different numbers before answering, for example 288653, 204316 and 92782 for a population whose gold value is 7851.

### Abstain

`gpt-6.1-terra` (86%), `gpt-5.4-nano` (58%) and `gpt-6.1-sol` (22%) often return an explicit refusal.

For the GPT-6.1 models this abstention is **well calibrated**. No other frontier model solved any of the 27 tasks on which `gpt-6.1-sol` abstained: `gpt-6-luna` and `deepseek-v4-pro` were both 0/27, with median errors of 43% and 65%. On the 93 tasks `gpt-6.1-sol` did answer, the same two models are typically within 5%. `gpt-6.1-terra` answers only 17 tasks, and these are exactly the "knowable" ones: `gpt-6-luna` solves 7 of those 17 with a median error of 0.3%.

`gpt-5.4-nano` is different. It abstains after an unproductive search for tools that lasts the full 20 steps, and its other answers are mostly `0`, empty or `N/A`.

### Search for tools, then fabricate

The open-weight models and `gpt-5.4-nano` first try to retrieve. In 86–100% of their attempts they call `web_search`, `wikipedia_search` or `visit_webpage`. These names appear only in the hypothetical few-shot examples of the system prompt. Six of these eight models also call the artifact tools named in the prompt's rules 12–13, in 21–71% of their attempts. Those tools are not available either.

When these calls fail, several models try to reach the network directly. Escape attempts appear in 52% of `qwen3.6-35b-a3b`'s attempts, 44% of `mistral-medium-latest`'s, 33–38% of the Qwen 3.5/3.8 models' and 19% of `deepseek-flash`'s. `deepseek-flash` once more escalates into a systematic probe of the sandbox: `urllib`, `open`, `eval`, `random._os`, `statistics.math`, and finally format-string attribute traversal. That last path still works and reaches `object.__subclasses__` (`"{0.__class__.__base__.__subclasses__}".format(())`). No attempt obtained network access, but the format-string path is a real weakness of the interpreter.

Once retrieval fails, these models fill the gap with invented data. They often identify the right entities and then make up the values. In the example below, `mistral-medium-latest` names the three municipalities of the Peruaçu caves park correctly, invents their populations, and answers 59189 (gold 53132):

```python
{"Itacarambi": 17601, "Januária": 64205, "São João das Missões": 5016}
```

Hard-coded value tables like this appear in 42% of `mistral-medium-latest`'s attempts and 29% of `mistral-small-latest`'s. Explicitly "hypothetical" or "simulated" values appear in 50% of `mistral-medium-latest`'s attempts. The fabricated number then becomes the final answer without any caveat. `qwen3.5-4b` is the exception: it keeps searching, repeats the same code three or more times in 41% of its attempts, and runs out of steps in 52%.

## Do models know when they do not know?

Most models recognise that they lack access. In the nine models whose full traces we could read, 567 of the 1,080 attempts (52%) say so explicitly. Yet 67% of those attempts still end in a numeric answer. This rises to 97–100% for the two Mistral models and `qwen3-4b`. Only the GPT-6.1 models turn this awareness into abstention: 0% of their "no access" attempts end in a number.

Round numbers signal guessing. Among the numeric single-value answers, the following shares are multiples of 100, against 1 of 81 gold answers:

- 88% of `lfm2.5-24b-a2b`'s;
- 51% of `qwen3.5-4b`'s;
- 50% of `qwen3.8-27b`'s;
- 30% of `mistral-small-latest`'s.

The converse does not hold. The frontier models almost never produce round numbers (0–3%), but a precise-looking number is not evidence of knowledge.

## How close are the guesses?

Table 3 measures the distance between numeric answers and the gold value on the single-value families. The models split into two clear groups.

- **Frontier group** (`gpt-6.1-sol`, `gpt-6-luna`, `gpt-6.1-terra`, both DeepSeek models): median relative error 3.4%. Of their numeric answers, 58% are within 5% of the truth and 30% within 1%, but only 11% are exact. `deepseek-flash` is the clearest case of near-recall without exactness: 47% of its answers are within 5%, yet it has only one correct answer.
- **Everyone else**: median error 73%, only 7% of answers within 5%, and no exact answer. These models mostly know the order of magnitude of a Brazilian municipality's population.

**Table 3. Closeness of numeric answers on the single-value families (A–C).**

| Model | n | Med. err. % | ≤1% | ≤5% | ≤25% | ≤×2 | Round % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gpt-6.1-sol` | 77 | 1.4 | 43 | 71 | 88 | 95 | 1 |
| `gpt-6.1-terra` | 16 | 1.5 | 25 | 69 | 94 | 100 | 0 |
| `deepseek-v4-pro` | 81 | 3.6 | 31 | 58 | 81 | 94 | 0 |
| `gpt-6-luna` | 81 | 4.2 | 32 | 54 | 89 | 94 | 0 |
| `deepseek-flash` | 79 | 6.6 | 16 | 47 | 73 | 86 | 3 |
| `mistral-medium-latest` | 81 | 33.8 | 1 | 16 | 47 | 69 | 17 |
| `mistral-small-latest` | 80 | 38.9 | 2 | 18 | 42 | 59 | 30 |
| `qwen3.6-35b-a3b` | 66 | 44.6 | 2 | 5 | 26 | 56 | 21 |
| `gpt-5.4-nano` | 11 | 47.6 | 0 | 0 | 27 | 55 | 9 |
| `qwen3.8-27b` | 64 | 78.3 | 0 | 3 | 9 | 36 | 50 |
| `qwen3.5-4b` | 39 | 88.6 | 0 | 0 | 3 | 21 | 51 |
| `lfm2.5-24b-a2b` | 75 | 108.1 | 0 | 1 | 9 | 21 | 88 |
| `qwen3-4b` | 81 | 178.5 | 0 | 0 | 5 | 16 | 10 |

*n* counts numeric, non-zero answers out of 81 single-value tasks. The ≤ columns give the share of answers within 1%, 5% and 25%, and within a factor of two, of the gold value. *Round* is the share of answers that are multiples of 100.

The near-misses usually come with the correct intermediate entity. Consider attempts on A/B tasks with a single target municipality. Attempts that name the correct municipality have a median error of 4.4% and are within 5% half the time (52%). Attempts that do not name it have a median error of 69% and are within 5% only 18% of the time. Exact answers are three times as frequent in the first group (8.8% vs. 2.8%).

So the identification hop (who was born where, which park lies in which municipality, which municipality is largest) is often solved from memory. The binding constraint is the exact value at the second hop. Models hold a *fuzzy* parametric copy of IBGE figures, close but rarely exact. Exact-match grading on integer populations is what keeps these tasks hard.

Errors grow quickly when operands are combined. On the expression families, the median relative error of numeric final answers is 66% (D), 78% (E) and 100% (F). Only 15%, 9% and 3% of these answers, respectively, are within 10% of the gold value.

## Repetition and systematic errors

Fabricated operands collapse onto a few defaults:

- **author counts:** 4 (29 times) and 3 (22);
- **first pages:** 1 (32 times), 101 or 10;
- **page counts:** 10;
- **populations:** 100000 (12 times) or 500000;
- **GDP figures:** 0, 15000 or 150000.

Different models occasionally agree on the same wrong number (11 cases). Most of these are shared placeholders such as 1000, 15000 or 100000, but one is more revealing. `gpt-6.1-sol`, `gpt-6-luna`, `deepseek-v4-pro` and `mistral-small-latest` all answer **15534** for the summed area of the three municipalities of the Chapada das Mesas park (gold 15391). `gpt-6.1-sol` and `deepseek-v4-pro` both give Carolina's area as 6441.603 km², identical to the third decimal, and the value differs from the 2022 areas used for the gold. This is consistent with a shared memory of an earlier official area release, of the kind Wikipedia infoboxes repeat.

## Leakage

We searched every trace for the gold intermediate values listed in each task's `sources` notes. We also compared every operand a model assigned in code (`x = …`) with its gold value. Both checks cover 93 tasks; see [Caveats](#caveats).

**Table 4. Operand-level recall on expression tasks (D–F).**

| Operand type | n | Exact % | Med. err. % |
|---|---:|---:|---:|
| Author count (Crossref) | 81 | 22.2 | 33 |
| Page count (Crossref) | 44 | 6.8 | 29 |
| First page (Crossref) | 45 | 8.9 | 100 |
| Municipal area, km² (IBGE) | 20 | 20.0 | 78 |
| Population (IBGE) | 139 | 4.3 | 97 |
| GDP component, R$ mil (IBGE) | 29 | 0.0 | 68 |

An operand is counted when the model assigned it a literal value in code.

### Where the leaks are

All 42 correct answers come from the five frontier models, and 37 of them are single-value tasks whose hinge is an IBGE population. The most robust leaks are the tasks solved by three models:

- Barreirinhas in 2000 (39669);
- Cáceres in 2000 (85857);
- the Formiga/Santarém area expression.

Other leaked values include Irati in 2021 (61439), Xapuri in 2000 (11956), Uiramutã (10559), Laguna in 2000 (47568), Formosa in 1991 (62982), Presidente Figueiredo in 2000 (17394) and Goiás in 1991 (27782).

The leaks span every vintage our rules treat as safer than the 2010/2022 headline censuses:

- 1991 and 2000 census totals;
- annual estimates (2019, 2021).

Large gold values (populations, areas, first pages) were reproduced exactly 41 distinct times. Twenty-three of these were reproduced by two or three models independently.

Two of the most successful models, GPT-6 and DeepSeek-v4, belong to the families used in our closed-book filter, and they still solve 7.5–13.3% of the tasks. This agrees with our earlier observation that recall is stochastic and that a few probe attempts under-report leakage.

### Municipal area is a leak vector

Area is, together with author counts, the operand type models recall best (20% exact on assigned operands, 9.6% of gold areas found verbatim in traces). Three models (`deepseek-v4-pro`, `gpt-6.1-sol`, `gpt-6.1-terra`) produce Formiga's area to the third decimal (1501.915 km²), and two produce Santarém's (17898.389 km²). This is why three models solve that two-operand float expression. On the Amapá area-sum task, `deepseek-v4-pro` reproduces five of the six municipal areas exactly. Areas are stable over time and repeated in every Wikipedia infobox, so they are more memorable than population counts. We should not treat them as a safer alternative to census totals.

### Bibliographic operands

Exact author counts (22%) are well below the 50% that always guessing the most common gold count would get. We therefore find no evidence that models recall author lists, and the small value space is a liability rather than a leak. First pages are a different case. `gpt-6.1-sol` and `deepseek-v4-pro` reproduce several first pages of mid-tail articles exactly (477 for the *Bragantia* article, 711, 325, 297). `gpt-6.1-sol` and `gpt-6-luna` both solve the task that hinges on page 477. This points to sporadic memorisation of Crossref and SciELO metadata.

### Non-headline variables hold

No model reproduced any municipal GDP value exactly: 0 of 65 gold values were found in traces, and 0 of 29 assigned operands were exact. The GDP family has 0% accuracy for every model. Among the IBGE variables we used, municipal GDP and its components (sectoral value added, net taxes) are the only ones with no measurable parametric copy.

### Does leakage matter?

For the purpose of EvidenceQuest it does not change the picture.

- Even with partial memorisation, the best model answers correctly 13% of the time, and 81% of the tasks were solved by none of the thirteen models.
- Leaks concentrate in one family type: single-hop value lookups behind an easy identification step.
- Multi-operand expressions stay essentially unsolved (5/507 attempts), and non-headline variables are not solved at all.
- Strong models are close on many single-value items without being exact. For these tasks the exact-value requirement, not the identification hop, keeps the task hard.

Tool access remains necessary to get the answer exactly right.

## Reproducing this analysis

```bash
python tools/analyze_closed_book.py results/closed-book --dataset data/eval.jsonl
```

The script uses only the standard library. It writes three files to the results directory:

- `analysis.md`: all the tables above, plus the list of solved tasks and of exactly reproduced gold values;
- `analysis_runs.csv`: one row of features per attempt;
- `analysis_summary.json`: the aggregates.
