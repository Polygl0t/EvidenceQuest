# How EvidenceQuest Manages Context

This document explains **how the harness manages the model's context during a run**. The context machinery exists precisely to keep a run alive when the conversation outgrows the context window (a common scenario in agentic setups).

It complements [`parametric-knowledge-and-task-hardness.md`](parametric-knowledge-and-task-hardness.md) (what the tasks measure) and [`task-hardness-rules.md`](task-hardness-rules.md) (how they are written).

---

## How context management works

### From the model's window to an input budget

Every model call must fit the **whole rendered conversation** (system prompt + task + history) into the model's context window *minus* the tokens the model may generate. The harness computes this once per run:

$$\text{budget} = \text{context\_window} - \texttt{max\_new\_tokens} - 512$$

The 512-token reserve (`_CONTEXT_TRIM_RESERVE`) absorbs tokenizer drift between the harness's own count and the server's. Getting `context_window` right is very important, because **a wrong window silently disables every protection below**.

`utils.resolve_context_window` resolves it in decreasing order of authority:

| # | source | why this rank |
|---|---|---|
| 1 | explicit `--model-max-len` | operator override; always wins |
| 2 | the vLLM engine's `max_model_len` | the limit a running server actually enforces |
| 3 | the loaded model's HF config (`max_position_embeddings`, incl. a nested `text_config`) | the checkpoint's own truth |
| 4 | the checkpoint's `config.json` on disk | same, without loading the model |
| 5 | `transformers.AutoConfig` | Hugging Face id |
| 6 | the **tokenizer's** `model_max_length` | **last of the model sources**: it commonly over-advertises |
| 7 | LiteLLM's model-info table | non-vLLM backends |
| – | 32 768 | fallback (with a warning) |

### Trimming: what is dropped, and in what order

`install_context_trimmer` wraps `model.generate` (idempotently, once per run), so the check runs **before every model call**. `trim_messages_to_budget` then:

* **protects the head and the tail** — the system prompt and the original task, plus the last four messages, are never touched;
* evicts the middle **oldest-first and by role**: tool observations → other messages → assistant turns, replacing each evicted message with a one-line stub (or with an off-loaded pointer, below);
* only as a last resort, **drops** the oldest survivors outright;

### Off-loaded memory

Dropping the oldest observations destroys exactly the facts a multi-hop task needs. So an evicted message is not thrown away: `memory.MemoryOffloader` writes its **full text** into `<scope>/memory.md`, replaces it in the conversation by a short digest plus a `[bloco N]` pointer, and keeps a compact **index** of all blocks. That index is injected into the *task* message — which the trimmer never touches — so the pointers outlive the messages that carried them. Texts shorter than 800 chars are never off-loaded (the pointer would cost more than it saves), the digest is capped at 200 chars and the index at 4 000.

The block is retrieved with the ordinary artifact tools, e.g. `search_artifact(pattern="[bloco 3]")`; the scope and the off-loader are reset at the start of every attempt.

### Artifact spill

Any output longer than `--tool-output-max-chars` (20 000) is written to the per-attempt artifact scope and the observation is replaced by a preview plus a banner naming the file **and the exact `search_artifact` / `read_artifact` calls** that read it back.

### The whole pipeline

```mermaid
flowchart TD
    A["rendered messages<br/>system + task + history"] --> B{"total tokens ≤ budget?"}
    B -- yes --> Z["model.generate()"]
    B -- no --> C["evict oldest-first<br/>observations → others → assistant turns"]
    C --> D["MemoryOffloader.offload()<br/>full text → memory.md<br/>message → '[bloco N]' digest"]
    D --> E["block index injected into the task message<br/>marker: eq-memory-index"]
    E --> F{"still over budget?"}
    F -- yes --> G["drop oldest survivors"]
    F -- no --> Z
    G --> Z
```

### The task loop, and what it records

Each of the tasks is run `num_tries` times. Per attempt the harness

1. creates a per-attempt **artifact scope** (`<run>/artifacts/<trace-id>-a<n>/`) and resets the memory off-loader;
2. renders the system prompt (`prompts/system_prompt.yaml`) + the task message and lets the `smolagents` `CodeAgent` loop: one *planning* step, then up to `--max-steps` (20) *action* steps, each emitting a `<code>…</code>` block executed in a sandbox whose tools are our retrievers (`ibge_municipios`, `ibge_dados`, `crossref_search`, `web_search`, `wikipedia_search`, `visit_webpage`, `arxiv_search`) plus the artifact readers;
3. records every step (`ActionStep` / `PlanningStep`), its token usage, error and observations into `raw_traces/`, one `metadata.jsonl` row per task (status, finish reason, steps, tokens, memory stats) and finally `results.json`.

## Final Notes

We have extensively measured whether a poor score comes from the harness mishandling the context or from the model itself (which have led to this final design). Across several controlled runs, we find that our context management is robust (i.e., preserves the relevant information correctly), and failures are primarily model-side. Every task from EvidenceQuest is reachable with the shipped tools, verified exhaustively at authoring time and by live replay of the failing chains.
