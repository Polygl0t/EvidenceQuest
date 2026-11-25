# DuckDuckGo vs Google in Agentic Evaluation

In this report we compare the performance of the same agent model on the same benchmark tasks, but with two different web search backends: DuckDuckGo and Google. The goal is to expose the performance gap caused by the search engine quality, rather than the agent's reasoning capabilities. For this experiment, we used the same agent configuration, prompt, and toolset, changing only the search provider. For model, we used [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), which is a large language model capable of reasoning and tool use.

## Headline numbers

To start, here are the overall metrics for both runs (an earlier version of the benchmark was used, mainly using facts from Wikipedia pages):

| Metric              | DuckDuckGo          | Google              |
|---------------------|---------------------|---------------------|
| Overall accuracy    | **75%** (75/100)    | **90%** (90/100)    |
| Avg. steps / task   | 7                   | 4                   |
| Avg. tokens / task  | 10,122              | 6,290               |
| Avg. time / task    | 42.4 s              | 27.0 s              |
| Web searches issued | 649                 | 207                 |

## Samples

Here are some examples of the discrepancy between the two runs. The agent is the same; only the search provider changed.

### 1. DDG produces irrelevant results that mislead the agent

Let us use the task *"Who adopted Jett Williams in 1954?"* as an example. Here are the search results returned by each engine:

> **Query:** `"Jett Williams adoption 1954"`
> - **DuckDuckGo returned:** *Jett (TV series)*, *Joan Jett*, **Jett from the video game VALORANT**, a Jordanian web company. Nothing about the country singer.
> - **Google returned:** *Jett Williams* Wikipedia, *Country Artist Jett Williams*, etc. All relevant.

With good results (Google) the model answered correctly (`Lillie Williams Stone`); with bad results (DDG) the model was not able to recover the full name (`Lillian Williams`).

Other egregious DDG examples pulled straight from the traces:
- `"Who is the oldest member of BTS"` -> **Warburton Toll Bridge action group** (Facebook)
- `"list of South Korean Prime Ministers and their clans"` -> a **paper on epilepsy drugs**
- `"George Eliot novel ... Virginia Woolf 'grown-up people'"` -> a **Windows `SynTP.sys` crash thread**
- `"former Prime Minister of Burkina Faso Canadian mining company"` -> **Merriam‑Webster definition of "FORMER"**
- `"standard molar heat capacity SO2 ... Shomate equation"` -> **empty result**; same query on Google returned the NIST WebBook.

### 2. Search results are frequently empty or useless on DDG

|                                                                  | DDG                 | Google       |
|------------------------------------------------------------------|---------------------|--------------|
| Searches returning **no results at all** (empty observation)     | **186 / 649 (29%)** | 2 / 207 (1%) |
| Results that were clearly irrelevant (dictionary/bank/off-topic) | 117 / 649 (18%)     | 2 / 207 (1%) |

### 3. The agent collapses *only* when it has to search

|                                    | DDG       | Google    |
|------------------------------------|-----------|-----------|
| Success rate, **no** search needed | 97.5%     | 95.5%     |
| Success rate, **search** needed    | **55.3%** | **85.1%** |

When the model can rely on its own knowledge (math, most science), both runs perform almost identically (inside a small standard deviation of 1–2%).

### 4. Bad results cause retry loops and step exhaustion

- Failed DDG tasks used **10.1 searches on average** (successful ones: 1.6); Google failures used 1.8. The agent keeps re-searching because it never gets what it needs, sometimes re-issuing 6–7 near-identical queries.
- **27 of 44 DDG failures hit the 20-step ceiling**, vs only **1 of 17** for Google.
- DDG's higher steps/tokens/time are downstream effects of the faulty retrieval process.

## Wikipedia tool (`wikipedia_search`): works reliably, and it's what cushions the DDG run

The harness exposes a dedicated `wikipedia_search(query=...)` tool. It is **used, it works, and it is efficient when queried correctly**. But it is an exact-title matcher, not a semantic search.

### Usage: heavily leaned on in the DDG run

|                          | DDG      | Google   |
|--------------------------|----------|----------|
| `wikipedia_search` calls | **265**  | 114      |
| Tasks that used it       | 51 / 100 | 29 / 100 |

It is invoked ~2.3× more in the DDG run, a direct consequence of the faulty web search: the agent automatically falls back to Wikipedia when `web_search` fails or returns empty.

### Reliability: never empty, no rate limiting

- **0 empty observations** in both runs (vs 29% for DDG `web_search`).
- ~10,000 chars of article body per successful call (min 115, max ~70 KB), returned as `✅ **Wikipedia Page:** <title>` + full content.
- No `429`s, no exceptions, no scraping instability.

### The one inefficiency: it matches article *titles*, not sentences

~41% of calls return *"No Wikipedia page found for '<query>'. Try a different query."* because the agent frequently phrases queries as descriptive sentences that don't match a title:

| Miss (sentence query)                       | Hit (exact title)                               |
|---------------------------------------------|-------------------------------------------------|
| `"Even Worse tracklist"` -> not found       | `"Even Worse"` -> full article                  |
| `"Jacinda Ardern Birth"` -> not found       | `"Jacinda Ardern"` -> full article              |
| `"Tiffany fifth studio album"` -> not found | `"Tiffany Darwish discography"` -> full article |

This mismatch is **equally prevalent in both runs (~41% vs ~42%)**, so it is a model-usage trait, not run-specific. It burns steps but is recoverable. The agent usually stumbles onto the right title and gets the full article in one call.

### `wikipedia_search` saved DDG runs

Concrete mechanism seen in the traces: `web_search` empty/irrelevant -> `wikipedia_search(<exact title>)` returns content -> task solved:

- *Emma Stone highest-paid actress*: 3 empty `web_search` -> `wikipedia_search("Margot Robbie")` -> **solved**
- *USS Enterprise registry number*: 2 empty `web_search` -> `wikipedia_search("USS Enterprise")`, `wikipedia_search("Brown University")` -> **solved**
- *Oldest female NZ PM*: 3 empty `web_search` -> `wikipedia_search("Jenny Shipley")`, `wikipedia_search("Jacinda Ardern")` -> **solved**

By comparison, only **2** Google-run successes needed Wikipedia after web search. So Wikipedia substantially limited the DDG damage. Without this fallback, the DDG scores would be even lower.

### Efficiency trade-off

Each successful call injects ~10 KB (up to 70 KB) of article text into the context; 265 calls in the DDG run account for a large share of its higher token count (avg 10,122 vs 6,290). But it is still far more productive than a `web_search` loop that returns nothing. One correct-title Wikipedia call routinely replaces 5–7 empty searches and usually ends the task in 1–2 steps.

## Conclusion

**There is a significant gap in the quality of the search engine.** The DuckDuckGo backend used here (a) returns nothing ~29% of the time, (b) frequently returns topically unrelated results even when it does return something, and (c) is non-discriminating (same generic result regardless of query). Meanwhile, the Google backend returns relevant results almost every time, and the agent is able to solve tasks with far fewer steps and tokens. What attenuates the DDG damage is the fallback Wikipedia tool, which is reliable and efficient when queried correctly.

---

## Harness changes (changelog)

### 2026-08-25: Tooling changes to mitigate the DuckDuckGo inefficiency

To reduce the retry loops and step exhaustion described above, the harness tools were changed:

- **`RegionDuckDuckGoSearchTool`** (`src/evidencequest/tools.py`): the empty-result message now also tells the agent to fall back to `wikipedia_search` with the exact article title, instead of only suggesting a broader query.
- **`RegionWikipediaSearchTool`** (new in `src/evidencequest/tools.py`, now used by `evidencequest.utils.build_default_tools` in all branches):
  - The tool description explains that `query` is matched against Wikipedia **article titles**, so the agent should pass a short, title-like query (e.g. `"Ayrton Senna"`) rather than a sentence.
  - When the exact title does not exist, the tool no longer dead-ends with "No Wikipedia page found": it runs a Wikipedia `opensearch` query and returns the closest matching titles so the agent can retry with one of them (10 s timeout, degrading gracefully when offline).

These changes target the two quantified failure modes in this report: the **29% empty-result rate** on DuckDuckGo (now nudging the agent toward Wikipedia) and the **~41% Wikipedia title-miss rate** (now fixed at the tool contract and auto-recovered via title suggestions).

These changes bring the overall search the miss rate for `RegionWikipediaSearchTool` down significantly, improving the efficiency and reliability of the agent's web searches when using both DuckDuckGo and Wikipedia as search backends. However, this still does not beat the `RegionGoogleSearchTool` in terms of raw success rate, though it comes closer while remaining free to use.

### 2026-09-10: New tools for improved search efficiency

The failures documented above are a property of the search backend, not of the agent's prompting: no rewording of the query fixes it. The response was therefore not to tune the query, but to stop routing *every* lookup through a general web search. Each of the four source families the benchmark actually cites is now fronted by a structured tool — four of them added for this purpose (`arxiv_search`, `ibge_municipios`, `ibge_dados`, `crossref_search`, alongside the existing `wikipedia_search`) — so that **every task in [`data/eval.jsonl`](../data/eval.jsonl) can be answered without a `web_search` call**, while `web_search` stays in the tool set as the general-purpose alternative the model may still reach for.

| Tool | What it does | What the agent gets back |
|---|---|---|
| `arxiv_search` | arXiv search, or a single paper by arXiv ID (field syntax `ti:`/`au:`/`cat:` works best). | Title, authors, date, ID, categories, journal ref/DOI, abstract (≤ 1 200 chars). |
| `ibge_municipios` | Municipality name alone → 7-digit IBGE code; `uf` disambiguates repeated names. | Candidates with state and code, plus the `ibge_dados` call to make next. |
| `ibge_dados` | IBGE statistics by name: population, estimates, area, density, GDP/VAB. | Value, unit, period and the IBGE source URL; `uf` alone returns a state ranking. |
| `crossref_search` | Crossref record by DOI, or a bibliographic search. | Title, full author list **with its count**, year, venue, volume, page range (with its length), DOI/URL. |

`web_search` remains part of `build_default_tools` — Google via SerpAPI when `SERPAPI_API_KEY` is set, DuckDuckGo otherwise — because the four structured families do not cover everything an agent may need: news, legislation, local pages, and the institutional background behind a municipality. The design is deliberately redundant. The structured path is the efficient one, the general search is the escape hatch. A run therefore no longer collapses when the search backend misbehaves.

### 2026-11-08: Local Mode

To bypass reliance on external search backends, a local mode was introduced. In this mode, the agent can operate with locally cached data and pre-downloaded resources, reducing the dependency on live web searches and improving robustness in environments with limited or unreliable internet access.

See more on the local mode in [`docs/local-environment.md`](docs/local-environment.md).
