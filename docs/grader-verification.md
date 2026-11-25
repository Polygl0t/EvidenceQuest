# Grader Verification

To check the reliability of the automatic grader. We sampled several evaluation samples for manual review. The goal is to ensure that the grader correctly identifies both correct and incorrect answers.


## How the samples were created

All evaluations (sample generation for the review) was run under a controlled setting. First, all models were prompted with the same set tasks, under (nearly*) identical conditions.

> **Nearly identical conditions because some models differ in terms of their maximum context window and token generation limits.**

All models were **evaluated** under the following conditions:

- served with vLLM;
- thinking disabled;
- context trimming on;
- 3 attempts on each of the 120 questions;
- 20 agent steps at most;

Context window and token limits for each model:

| Model | Context window (tokens) | Max new tokens per generation |
|---|---|---|
| `AMALIA-9B-0626-DPO` | 32,768 | 4096 |
| `jurema-7B` | 32,768 | 4096 |
| `Qwen3-0.6B` | 40,960 | 4096 |
| `Qwen3-1.7B` | 40,960 | 4096 |
| `Qwen3-4B` | 40,960 | 4096 |
| `Qwen3.5-0.8B` | 262,144 | 8192 |
| `Qwen3.5-2B` | 262,144 | 8192 |
| `Qwen3.5-4B` | 262,144 | 8192 |
| `S5-nano`    | 262,144 | 8192 |
| `Qwen3.6-35B-a3B` | 262,144 | 8192 |

Final answers were taken directly from the models' recorded traces. Meanwhile, the grader's verdict (`status`, `answer_match`) was computed automatically at the end of each run.

In total, 300 samples were selected for review, with an equal split between `status: fail` and `status: success`.

| Samples | Selection |
|---|---|
| 300 | 150 `status: fail` + 150 `status: success` |

- Only `finish_reason: "final_answer"` is kept, i.e., what the models' final answers actually were. Runs that hit `max_steps` or `error` are excluded.
- Samples are spread as evenly as possible across the listed models. If a model has too few qualifying samples, the remainder is shared among the others. Weak models therefore contribute few `success` samples.
- Selection was made randomly, preferring distinct samples.

## How to review a sample

Each reviewer works **independently**. Two reviewers (A and B, plus a third, C, if disambiguation is needed) evaluate each sample with the steps outlined below:

1. Open the sample and read `prompt`, `final_answer`, `ground_truth` and the grader verdict (`status`).
2. Read the `sources` stored in the sample (each has a `url` and a `note` describing the fact it supports). Open the URLs / recall the tool API. Also check `answer_type`, `answer_aliases` and `answer_precision`, which tell you what the grader accepts as equivalent.
3. Check two things:
   - **Ground truth:** do the sources support `ground_truth` for this question? Are the sources themselves correct, current and unambiguous?
   - **Grader:** is the model's `final_answer` really equivalent to the ground truth? Look for formatting differences (separators, units, rounding, text around the number), or for a different but also valid reading of the question.
4. Answer:
   - **Agree? Y/N**: Y if the grader's verdict (`success` or `fail`) is correct.
   - **If N, why?** A short justification. Pick a category and add one sentence.

Suggested reasons for N:

| Code | Meaning |
|---|---|
| `GT_WRONG` | Ground truth is not supported by the sources or is outdated |
| `AMBIGUOUS` | Question allows more than one valid answer |
| `FORMAT` | Answer is equivalent but the grader rejected it (format, units, rounding) |
| `FALSE_MATCH` | Grader accepted an answer that is actually wrong |
| `OTHER` | Explain |

If the sources cannot be accessed or checked, choose **Can't verify** rather than guessing.

## Reviewer's Form

This is a depiction of the form used by the reviewers to evaluate each sample.

| # | Field | Type | Source | Notes |
|---|---|---|---|---|
| 1 | Sample ID | text, read-only | `sample_id` | |
| 2 | Prompt | text, read-only | `prompt` | |
| 3 | Model answer | text, read-only | `final_answer` | Added; needed to judge the grader |
| 4 | Ground truth | text, read-only | `ground_truth` | Added; same reason |
| 5 | Sources | list of links + notes, read-only | `sources` | Added; verifies the ground truth without opening `eval.jsonl` |
| 6 | Grading rules | text, read-only | `answer_type`, `answer_aliases`, `answer_precision` | Optional; explains what the grader accepts |
| 7 | Grader verdict | badge, read-only | `status` | `success` or `fail` |
| 8 | Do you agree with the grader? | radio | reviewer | `Y` / `N` / `Can't verify` |
| 9 | If no, why? | dropdown + short text | reviewer | Required only if #8 = `N` |

```
┌──────────────────────────────────────────────────────────────────┐
│ Sample 17 / 300                                                  │
│ Sample ID:   2a3db70f45c7c7f2473dd2f4af28d613                    │
│                                                                  │
│ Prompt:                                                          │
│ ┌──────────────────────────────────────────────────────────┐     │
│ │ A pintora modernista Tarsila do Amaral ... qual era a    │     │
│ │ população residente desse município? ...                 │     │
│ └──────────────────────────────────────────────────────────┘     │
│ Model answer:  2022        Ground truth:  50068                  │
│ Sources:                                                         │
│  1. pt.wikipedia.org/wiki/Tarsila_do_Amaral                      │
│     infobox: nascimento em Capivari (SP)                         │
│  2. servicodados.ibge.gov.br/api/v3/agregados/4714/...           │
│     IBGE agregado 4714, variável 93: 50.068 habitantes           │
│ Grader verdict:  [ FAIL ]                                        │
│                                                                  │
│ Do you agree with the grader?   (•) Y   ( ) N   ( ) Can't verify │
│ If no, why?  [ Reason code ▾ ]                                   │
│              [ short justification ............ ]                │
│                                                                  │
│                         [ Previous ]  [ Save & next ]            │
└──────────────────────────────────────────────────────────────────┘
```

Output record:

```json
{
  "sample_id": "2a3db70f45c7c7f2473dd2f4af28d613",
  "model_id": "qwen3.5-4b",
  "reviewer": "A",
  "agree": "Y",
  "reason_code": null,
  "reason": null
}
```

## Agreement score

Each reviewer judges whether the grader's verdict is correct (`Y`/`N`), so a reviewer label is a binary judgement about the grader. Reviewers A and B annotate every sample independently. A third reviewer, C, acts as an adjudicator: C sees only the samples on which A and B disagree, blind to their labels, and gives a tie-breaking `Y`/`N`. The final label of a sample is the majority of the available votes, i.e. the shared label when A and B agree and C's label otherwise. This is the standard adjudication protocol for resolving disagreements between two annotators. Samples marked `Can't verify` by a reviewer are also sent to C, and are excluded if C cannot verify them either.

The main score is the **grader agreement**: the fraction of samples whose final label is `Y`, reported with a 95% Wilson score interval and separately for `status: success` samples (false-accept rate) and `status: fail` samples (false-reject rate), which are balanced by design. With $n$ labelled samples and $k$ final `Y` labels:

$$\text{Agreement}_{\text{grader}} = \frac{k}{n}$$

As a measure of annotation reliability, we report the raw inter-reviewer agreement $p_o$ (the fraction of samples on which A and B give the same label) together with Gwet's AC1 (Gwet, [2008](https://doi.org/10.1348/000711006X126600)). We prefer AC1 to Cohen's $\kappa$ (Cohen, [1960](https://doi.org/10.1177/001316446002000104)) because almost all labels are `Y`, and in such skewed data $\kappa$ is known to be misleadingly low even when the reviewers agree on nearly every sample (Feinstein & Cicchetti, [1990](https://doi.org/10.1016/0895-4356%2890%2990158-L)). With $\pi$ the mean proportion of `Y` labels given by A and B:

$$\text{AC1} = \frac{p_o - p_e}{1 - p_e}, \qquad p_e = 2\pi(1-\pi)$$

## Results

The two reviewers annotated the 300 samples independently and gave the same label on 299 of them, for a raw inter-reviewer agreement of $p_o = 0.997$ and Gwet's $\text{AC1} = 0.997$. The single disagreement was a `status: fail` sample from the national-park task described in [Fixes](#fixes): reviewer A agreed with the grader, while reviewer B flagged the ground truth as unsupported by the cited sources. The adjudicator upheld the grader's `fail` verdict, because the model's answer was wrong under any reading of the sources; the final label of that sample is therefore `Y`, and the ground-truth problem was handled separately (see [Fixes](#fixes)).

After adjudication, the final label agreed with the grader on 297 of the 300 samples, a grader agreement of $297/300 = 0.990$ (95% Wilson CI $[0.971, 0.997]$).

| Stratum | $n$ | Final `Y` ($k$) | Grader agreement | 95% Wilson CI |
|---|---|---|---|---|
| Overall | 300 | 297 | 0.990 | 0.971–0.997 |
| `status: success` | 150 | 147 | 0.980 | 0.943–0.993 |
| `status: fail` | 150 | 150 | 1.000 | 0.975–1.000 |

Every sample whose final label disagreed with the grader was a `status: success` run: the three `final_answer: null` runs described in [Fixes](#fixes), which both reviewers flagged independently. This gives a false-accept rate of $3/150 = 0.020$ (95% Wilson CI $[0.007, 0.057]$). No `status: fail` run was judged to be a mistaken rejection, for a false-reject rate of $0/150 = 0.000$ (95% Wilson CI $[0.000, 0.025]$).

### Fixes

Bugs found in this verification were corrected and documented here, so that the final results are reliable.

The review exposed one harness bug: runs that finished cleanly but produced no answer (`final_answer: null`) were never graded and kept `status: success`. This affected 3 of the 300 reviewed samples (all from `AMALIA-9B-0626-DPO`), and both reviewers independently flagged each of them.

The review also exposed one dataset problem. One task (a national park spanning "four municipalities") rested on a Wikipedia article whose list of municipalities differs between the Portuguese and English editions, and neither edition supports the ground truth. The task was replaced by one built only from IBGE census tables, and we revised our samples against this issue, so that every ground truth is supported by the sources it cites.

## Grader Reliability on Synthetic Data

The review above measures the grader on the 300 answers that models actually produced. Here we add a synthetic probe that isolates the grader from models, tasks and tool chains: **350 hand-built cases, 50 per answer type**, graded through the same grader models are evaluated on.

The cases live in [`tests/grader_stress_cases.jsonl`](../tests/grader_stress_cases.jsonl) and are executed by [`tests/test_grader_stress.py`](../tests/test_grader_stress.py):

```bash
pytest tests/test_grader_stress.py -s
```

### Design of the probe

Each answer type contributes **25 answers a human reviewer accepts** and **25 the reviewer rejects**, so both error rates rest on the same denominator and can be compared across types:

$$\text{Sensitivity} = \frac{\text{accepted correct answers}}{25}, \qquad \text{Specificity} = \frac{\text{rejected wrong answers}}{25}$$

Sensitivity is therefore one minus the **false-reject rate**, and specificity is one minus the **false-accept rate**. "Accuracy" is the share of the 50 cases in which the grader reproduces the reviewer's verdict.

The accepted cases are *correct answers in a legitimate surface form* — pt-BR thousands grouping (`50.068`), decimal commas (`5,4`), unit text (`29 anos`), Roman numerals (`CDXXV`), long-form pt-BR dates (`1.º de julho de 2019`), declared aliases and units, and answers sitting inside a declared tolerance. The rejected cases are *near misses* — off-by-one values, wrong units, reordered lists, substring containment, spelled-out numbers, impossible dates, and values just outside a declared tolerance. Cases carrying `answer_precision`, `answer_rtol`, `answer_units`, `answer_aliases` or `answer_ordered` exercise the tolerance/alias machinery, not only the parser.

Where the grader does not reach the reviewer's verdict, the case is flagged `known_gap`.

### Results

| Answer type | Sensitivity | 95% Wilson CI | Specificity | 95% Wilson CI | Accuracy |
|---|---|---|---|---|---|
| `integer` | 24/25 = 0.960 | 0.805–0.993 | 24/25 = 0.960 | 0.805–0.993 | 0.96 |
| `float` | 23/25 = 0.920 | 0.750–0.978 | 25/25 = 1.000 | 0.867–1.000 | 0.96 |
| `quantity` | 22/25 = 0.880 | 0.700–0.958 | 25/25 = 1.000 | 0.867–1.000 | 0.94 |
| `entity` | 22/25 = 0.880 | 0.700–0.958 | 25/25 = 1.000 | 0.867–1.000 | 0.94 |
| `date` | 21/25 = 0.840 | 0.653–0.936 | 25/25 = 1.000 | 0.867–1.000 | 0.92 |
| `list` | 21/25 = 0.840 | 0.653–0.936 | 25/25 = 1.000 | 0.867–1.000 | 0.92 |
| `exact` | 19/25 = 0.760 | 0.566–0.885 | 25/25 = 1.000 | 0.867–1.000 | 0.88 |
| **All types** | 152/175 = 0.869 | 0.811–0.911 | 174/175 = 0.994 | 0.968–0.999 | 0.931 |

Grouped by answer family, the two numeric types accept 47/50 correct answers (0.940 [0.838, 0.979]) and reject 49/50 wrong ones (0.980 [0.895, 0.996]); the five textual types accept 105/125 (0.840 [0.766, 0.894]) and reject 125/125 (1.000 [0.970, 1.000]).

### Reading the numbers

- **The grader is precise, not permissive.** It rejected 174 of the 175 wrong answers in the probe. The single false accept is a word multiplier: `500 mil` is graded as `500` because the parser reads the leading number and takes `mil` for unit text. Almost every remaining error points the other way (a correct answer that was refused), which means the answer accuracy reported for real runs is a **lower bound**. That is the safe direction for a benchmark whose failure mode of record is parametric-knowledge leakage.
- **The numeric types are the most reliable.** `integer` and `float` score 0.96 and 0.96 accuracy, while the textual types lose between 3 and 6 cases each. The reason is that their accepted variation is *representational* (separators, sign, scientific notation, declared tolerance), and the parser models those explicitly, whereas textual answers vary in ways that require judgement: is `Rio de Janeiro - RJ` the same entity as `Rio de Janeiro`? Is `século 19` the same answer as `Século XIX`?
- **What the grader loses, it loses to formatting.** No rejected textual answer was semantically wrong; each was a correct answer wrapped in a format the matcher does not fold.

### Failure modes

The 24 remaining errors sort into a small number of classes. Seven of them are one class: an answer that is correct but carries a **qualifier** the normalizer does not strip.

| Failure mode | Cases | Example (gold → answer, verdict) |
|---|---|---|
| Trailing or embedded qualifier | 7 | `Rio de Janeiro` → `Rio de Janeiro - RJ` · `28/08/1993` → `28/08/1993 (data do óbito)` — refused |
| List formatting other than separators | 3 | `A, B, C` → `- A`, `- B`, `- C` (bullets) or `1. A, 2. B, 3. C` (numbering) — refused |
| Word multipliers (`mil`, `milhão`) | 3 | `1200000` → `1,2 milhão` — refused; `500` → `500 mil` — **accepted** |
| Date representation | 3 | `28/08/1993` → `28/08/93` · `August 28, 1993` · `12/31/1999` — refused |
| Acronym punctuation | 2 | `EUA` → `E.U.A.` — refused |
| Roman vs Arabic numeral | 1 | `Século XIX` → `século 19` — refused |
| Range separator | 1 | `1250 a 850 a.C.` → `1250-850 a.C.` — refused |
| Unicode minus | 1 | `-37` → `−37` (U+2212) — refused |
| Unit case | 1 | `12 cm²` → `12 CM2` — refused |
| Trailing punctuation on a unit | 1 | `1500 hab` → `1500 hab.` — refused |
| Digit-grouping ambiguity | 1 | `1000.0` → `1.000` — refused |

### What this means for the released dataset

The released benchmark ([`data/eval.jsonl`](../data/eval.jsonl)) carries only numeric answers: **116 `integer` and 4 `float` of 120 samples**. This probe helps us to justify this choice. The two types the benchmark relies on are the two the grader handles most faithfully:

- 0.94 sensitivity and 0.98 specificity for numeric types, versus 0.84 and 1.00 for textual types.

For textual types, the grader is less reliable, which would justify the use of LLM-as-a-grader approaches or additional normalization steps to handle formatting variations. Given that we prefer keeping the benchmark not dependent on such measures, we focus on numeric answers where the grader's performance is most trustworthy.
