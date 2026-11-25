# Why it is hard to write tasks that resist closed-book answering

EvidenceQuest tasks are meant to measure **retrieval**: finding, joining and computing over facts that live in public sources. A task that a model can solve *without* any tool measures **parametric recall** instead, and tells us nothing about agentic search. This document explains why such leaks are close to impossible to predict, how we handle them, and what we keep as a record of the process. It complements [`task-hardness-rules.md`](task-hardness-rules.md) (the rules) and [`../CONTRIBUTING.md`](../CONTRIBUTING.md) (the methodology), and is backed by the larger ten-model study in [`closed-book-analysis.md`](closed-book-analysis.md).

## The core problem: we cannot know what the model remembers

> **Working assumption: all of the internet is potentially known to the model.**

Every source we weave tasks from — IBGE/SIDRA tables, Wikipedia, Crossref, arXiv — is public, long-lived and heavily mirrored, which is exactly why it is a good evidence source *and* exactly why it is in the training data. We have no way of inspecting the weights, and our intuition about "what is obscure" is a poor predictor:

- **Fame is a weak proxy.** Closed-book runs reproduced the 2022 Census population of mid-size and small municipalities, the 2010 Census figure of
  towns such as Assaré or Monteiro, and even the 2000 Census figure of the municipality that holds the Serra da Barriga. Other facts we expected to be
  common (famous-company founding years) leaked as predicted; the surprise is how far the tail goes.
- **Recall is stochastic.** Several tasks were solved in 1 of 5 attempts. A single probe attempt systematically *under*-reports leakage, so a task that
  "survived" one run is not known to be safe.
- **Derived values are free once the operands are recalled.** Arithmetic is deterministic: if the model remembers `x` and `y`, the expression adds no difficulty. Likewise a chain of hops collapses into a single recall when each hop is individually known (rule 10).
- **Small value spaces are guessable.** A count of authors, a one-digit page count or a year range can be hit by chance even with no knowledge.
- **The target moves.** Each model generation memorises more of the web. A task that survives one model may fall to the next, and different models know different things.
- **Identification does not help if the entity is known.** "Where was X born?" followed by a lookup is a two-step recall for a model that knows both X and the town.

The consequence is uncomfortable but simple: *there is no authoring-time test that guarantees a task is closed-book-resistant.* Only measurement does.

## What the evidence shows

We ran multiple closed-book experiments to measure how often tasks could be solved without any retrieval tools, using different models (GPT 6, GLM 5.3, DeepSeek v4), and different number of attempts per task (2-5 per task). We noticed that even with these precautions, some tasks still leaked, highlighting the inherent difficulty of creating closed-book-resistant tasks.  However, the hardness rules clearly work *on average* (87% of tasks resisted closed-book leakage).

Two things stand out. First, older and dated values (2000 and 2010 censuses, annual estimates), which mostly survived earlier probes, are *not* immune. Second, the leaks cluster on **one-variable lookups that occur behind an easy identification step**; most of the samples that never fell are multi-step or involve more complex reasoning. A typical hard task might chain a ranking over a whole table with a second lookup of a non-headline value.

## How we iterate

The only method that has worked is a loop of measure, remove, rebuild, measure:

```mermaid
flowchart LR
    A[Write task] --> B[Closed-book probe on frontier models, >= 2 attempts]
    B -->|solved at least once| C[Move to data/rejected/]
    C --> D[Rebuild a harder variant]
    D --> B
    B -->|never solved| E[Candidate for data/eval.jsonl]
```

## Levers that make a task more resistant

**None of these is a guarantee**; they raise the cost of recall and the number of independent facts that have to be memorised at once.

| Lever | How it was applied |
| --- | --- |
| **More hops and sources** (2 → 4–7) | Every sample chains rankings, lookups and joins across several tables or sites; each sample carries four to seven `sources`. |
| **Interdependent steps** | The first lookup selects the entity the next lookup needs (rank the municipalities of a state in the 2022 census table → read a different table for that municipality). |
| **Non-headline variables** | Municipal GDP (IBGE table 5938) and its sectoral value-added components (agriculture, industry, services, public administration) and net taxes, instead of population totals. They are huge value spaces that are almost never quoted in text. |
| **Mathematical expressions** | Every task combines two or three retrieved values in a hand-built expression that depends on every operand (perturbation test) and is unique dataset-wide. |
| **Cross-domain joins** | A Crossref bibliographic record (first page of a mid-tail journal article) is woven with an IBGE value; a Wikipedia/Wikidata birthplace is woven with an economic series. Facts that are never stored together cannot be recalled together. |
| **Aggregates over sets** | Sums over the two or three highest/lowest municipalities of a state, and filters ("fewer than 3,000 inhabitants, largest area") that need the whole table. |
| **People and places described by attributes** | The prompt never names the person or the municipality. Persons were deliberately mid-tail (Wikidata sitelink count 8–22). |
| **Large, unguessable value spaces** | Values in thousands or millions of reais, 3–4-digit page numbers, populations. No count in single digits is used as an operand. |
| **Verifiable by construction** | Each operand is fetched live, re-derived on a second pass with the cache bypassed, and stored with a `sources` note (and the retrieval date for revisable series). |

## Trade-offs and caveats

- **Adversarial filtering bias.** Removing what *model A* recalled makes the benchmark harder for model A (and close relatives) than for unrelated models. When comparing models, remember which models participated in the filter, and prefer filtering on several families.
- **Difficulty for agents rises too.** More hops and sources also make the tool-using setting harder and costlier (more steps, more failure points). This is intended, but a task must remain *solvable with the tools*: keep the ground truth derivable from stable, reachable sources.
- **Revisable sources.** IBGE republishes municipal GDP and estimates; a value can change after we record it. Notes carry the retrieval date and we prefer years that are already consolidated. Re-verify before every release.
- **Ambiguity risk.** Every extra hop is another place for a prompt to become ambiguous (ties in a ranking, a municipality renamed, a biography that
  disagrees across sources). Rankings must have a margin to the next candidate, and person/place claims should be checked against more than one source.

## Future direction: local files, and mixing both worlds

A way to sidestep parametric knowledge entirely is to give the agent **local files** that contain the needed information, in the spirit of
[GDPval](https://openai.com/index/gdpval/), where models must open and read files to gather the information for real-world work tasks. A model cannot
recall what was never in its training data.

That approach only fixes *one* half of the problem. Opening and reading files is a much easier operation than navigating databases and web sources — and we assume that grepping through folders and files is effectively solved at the frontier. How much of an advantage that is depends on the tools available and on the encoding (JSON, CSV, plain text, PDFs, scanned images...).

Future versions of the benchmark should therefore **balance parametric and non-parametric requirements**: tasks where the evidence is scattered over a sea of local files and folders, local databases *and* web sources, and where the agent has to decide where to look. Local, private material removes the recall shortcut; the web and databases keep the retrieval problem hard.
