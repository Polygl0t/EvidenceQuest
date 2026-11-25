"""Generate one Markdown report per trace from the harness' raw traces.

Reads the consolidated `raw_traces/traces.json` written by
`utils.OutputManager` (a JSON array, one object per trace) and renders each
trace into a self-contained Markdown file that is easier to inspect than the
raw JSON.

Usage:
    # Point at a harness output directory (contains raw_traces/traces.json):
    python tools/generate_trace_reports.py results/some-model-20260101-000000

    # Point at the traces file directly:
    python tools/generate_trace_reports.py results/some-model-20260101-000000/raw_traces/traces.json

    # Choose where the reports go:
    python tools/generate_trace_reports.py traces.json -o reports/

Reports are written to `--output-dir` (default: `<output_dir>/markdown_reports`).
Each trace becomes one file named after its id (`<id>.md`); when the same id
has several attempts, they are disambiguated as `<id>-attempt-<n>.md`.
"""

import argparse
import json
import re
from pathlib import Path

# Icons used in the report for every tool the agent can call: the tools from
# `smolagents.default_tools` plus the custom EvidenceQuest tools.
TOOL_ICONS = {
    "python_interpreter": "🐍",
    "final_answer": "🏁",
    "web_search": "🔍",
    "visit_webpage": "🌐",
    "wikipedia_search": "📚",
    "arxiv_search": "📜",
    "ibge_municipios": "📍",
    "ibge_dados": "📊",
    "crossref_search": "🎓",
    "search_artifact": "🔦",
    "read_artifact": "📄",
    "list_artifacts": "🗂️",
}

# A tool call as it appears inside a code action, e.g. `ibge_dados(...)`.
# Longer names come first so a prefix can never win the alternation.
_TOOL_CALL_RE = re.compile(r"\b(" + "|".join(sorted(TOOL_ICONS, key=len, reverse=True)) + r")\s*\(")

# smolagents labels the reasoning section of a model output with one of these.
_THOUGHT_PREFIX_RE = re.compile(r"^\s*(?:Thought|Pensamento)\s*:\s*")

# Caps that keep a step title (and the flowchart node) readable.
_MAX_TOOL_ARGS_CHARS = 160
_MAX_FLOW_TOOLS = 3


def _resolve_traces_file(path: Path) -> Path:
    """Return the path to the traces JSON file for `path`.

    Accepts either the file itself or a harness output directory containing
    `raw_traces/traces.json`.
    """
    path = Path(path)
    if path.is_dir():
        candidate = path / "raw_traces" / "traces.json"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"No raw_traces/traces.json under directory: {path}")
    return path


def _default_output_dir(traces_file: Path) -> Path:
    """Default report directory: `<output_dir>/markdown_reports`."""
    parent = traces_file.parent
    if parent.name == "raw_traces":
        return parent.parent / "markdown_reports"
    return parent / "markdown_reports"


def _inline(value) -> str:
    """Render a value as inline code, sanitizing backticks and newlines."""
    text = "" if value is None else str(value)
    text = text.replace("`", "'").replace("\n", " ")
    return f"`{text}`" if text else "`(empty)`"


def _quote(text) -> str:
    """Render text as a Markdown blockquote."""
    if text is None:
        return "> *(none)*"
    lines = str(text).splitlines() or [""]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def _code_block(text, lang: str = "") -> str:
    """Render text as a fenced code block, escaping fence collisions."""
    text = "" if text is None else str(text)
    fence = "```"
    while fence in text:
        fence += "`"
    return f"{fence}{lang}\n{text.rstrip()}\n{fence}"


def _collapsible(summary: str, body: str) -> str:
    """Wrap content in a Markdown `<details>` block."""
    return f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"


def _recorded_tool_calls(step: dict) -> list[tuple[str, object]]:
    """`(name, arguments)` pairs recorded by smolagents in `step["tool_calls"]`."""
    calls = []
    for call in step.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if isinstance(function, dict):
            name, arguments = function.get("name"), function.get("arguments")
        else:
            name, arguments = call.get("name"), call.get("arguments")
        if name:
            calls.append((name, arguments))
    return calls


def _code_tool_calls(step: dict) -> list[tuple[str, None]]:
    """Tool calls found inside a code action, in invocation order."""
    code = step.get("code_action")
    if not isinstance(code, str):
        return []
    return [(name, None) for name in _TOOL_CALL_RE.findall(code)]


def _tool_calls(step: dict) -> list[tuple[str, object]]:
    """Every tool call of an action step, in invocation order.

    A `CodeAgent` runs each tool from inside the sandboxed interpreter, so
    smolagents records a single `python_interpreter` call in `tool_calls` while
    the tools the model actually invoked appear only in `code_action`.  Both
    sources are merged so no call is hidden; the interpreter wrapper is dropped
    whenever the code names the tools itself, since the code block already
    shows it.  For a `ToolCallingAgent` the recorded calls are the tool calls.
    """
    code_calls = _code_tool_calls(step)
    code_names = {name for name, _ in code_calls}
    has_code = bool(step.get("code_action"))
    calls = list(code_calls)
    for name, arguments in _recorded_tool_calls(step):
        if name in code_names:
            continue
        if name == "python_interpreter":
            if code_calls:
                continue
            if has_code:
                # The code block below already shows what the interpreter ran.
                arguments = None
        calls.append((name, arguments))
    if calls:
        return calls
    if step.get("is_final_answer"):
        return [("final_answer", None)]
    if has_code:
        return [("python_interpreter", None)]
    return []


def _group_calls(calls: list[tuple[str, object]]) -> list[tuple[str, int, object]]:
    """Collapse repeated calls into `(name, count, first available arguments)`."""
    order: list[str] = []
    counts: dict[str, int] = {}
    arguments: dict[str, object] = {}
    for name, argument in calls:
        if name not in counts:
            order.append(name)
            counts[name] = 0
            arguments[name] = argument
        counts[name] += 1
        if arguments[name] in (None, "") and argument not in (None, ""):
            arguments[name] = argument
    return [(name, counts[name], arguments[name]) for name in order]


def _call_label(name: str, count: int = 1) -> str:
    """`<icon> <tool name>`, with a multiplicity marker for repeated calls."""
    label = f"{TOOL_ICONS.get(name, '🔧')} {name}"
    return f"{label} ×{count}" if count > 1 else label


def _call_entry(call: tuple[str, int, object]) -> str:
    """Render one grouped call as a Markdown list item, with its arguments."""
    name, count, arguments = call
    entry = f"- {_call_label(name, count)}"
    if arguments not in (None, ""):
        if isinstance(arguments, (dict, list)):
            text = json.dumps(arguments, ensure_ascii=False)
        else:
            text = str(arguments)
        if len(text) > _MAX_TOOL_ARGS_CHARS:
            text = text[:_MAX_TOOL_ARGS_CHARS].rstrip() + "…"
        entry += f" — {_inline(text)}"
    return entry


def _flow_label(step: dict) -> str:
    """Short flowchart node label listing the tools invoked in a step."""
    groups = _group_calls(_tool_calls(step))
    number = step.get("step_number")
    if not groups:
        return f"🔧 Step {number}"
    parts = [_call_label(name, count) for name, count, _ in groups[:_MAX_FLOW_TOOLS]]
    if len(groups) > _MAX_FLOW_TOOLS:
        parts.append(f"({len(groups) - _MAX_FLOW_TOOLS} more)")
    return f"Step {number} · " + " + ".join(parts)


def _extract_thought(content) -> str:
    """Strip the reasoning text out of a model output, dropping code blocks."""
    if not isinstance(content, str):
        return ""
    text = re.sub(r"<code>.*?</code>", "", content, flags=re.DOTALL)
    text = _THOUGHT_PREFIX_RE.sub("", text, count=1)
    return text.strip()


def _sum_tokens(trace: dict) -> tuple[int, int, int]:
    """Return `(input, output, total)` tokens for a trace, summed over steps."""
    in_tok = out_tok = 0
    for step in trace.get("steps") or []:
        usage = step.get("token_usage")
        if not isinstance(usage, dict):
            continue
        value = usage.get("input_tokens")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            in_tok += int(value)
        value = usage.get("output_tokens")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out_tok += int(value)
    total = in_tok + out_tok
    if not total:
        total = trace.get("total_tokens") or 0
    return in_tok, out_tok, total


def _usage_total(usage: dict) -> int:
    """Total tokens of a step's `token_usage` dict."""
    total = usage.get("total_tokens")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return int(total)
    in_tok = usage.get("input_tokens")
    out_tok = usage.get("output_tokens")
    if isinstance(in_tok, (int, float)) and isinstance(out_tok, (int, float)):
        return int(in_tok) + int(out_tok)
    return 0


def _mermaid_flow(trace: dict) -> str:
    """Build a left-to-right flowchart summarizing the trace."""
    steps = trace.get("steps") or []
    labels = ["🚀 Start"]
    if any(s.get("_step_type") == "PlanningStep" for s in steps):
        labels.append("🗺️ Plan")
    for step in steps:
        if step.get("_step_type") != "ActionStep":
            continue
        if step.get("is_final_answer"):
            labels.append("🏁 Final answer")
        else:
            labels.append(_flow_label(step))
    labels.append("✅ SUCCESS" if trace.get("status") == "success" else "❌ FAIL")
    # Quotes would terminate a Mermaid node label early.
    labels = [label.replace('"', "'") for label in labels]
    flow = " --> ".join(f'n{i}["{label}"]' for i, label in enumerate(labels))
    return f"```mermaid\nflowchart LR\n    {flow}\n```"


def _render_planning(step: dict) -> str:
    """Render a PlanningStep."""
    lines = ["### 🗺️ Planning"]
    plan = step.get("plan")
    if plan:
        lines.append(_collapsible("Plan", _quote(plan)))
    else:
        lines.append("> *(no plan)*")
    return "\n\n".join(lines)


def _render_action(step: dict) -> str:
    """Render an ActionStep (reasoning, code, tool calls, observation)."""
    step_number = step.get("step_number")
    groups = _group_calls(_tool_calls(step))
    label = " · ".join(_call_label(name, count) for name, count, _ in groups)
    title = f"### Step {step_number}" + (f" · {label}" if label else "")
    lines = [title]

    content = (step.get("model_output_message") or {}).get("content")
    thought = _extract_thought(content)
    if thought:
        lines.append("**Thought**\n\n" + _quote(thought))

    code = step.get("code_action")
    if groups:
        # A lone interpreter entry would only repeat the code block rendered below.
        interpreter_only = bool(code) and [name for name, _, _ in groups] == ["python_interpreter"]
        if not interpreter_only:
            lines.append("**Tool calls**\n\n" + "\n".join(_call_entry(group) for group in groups))

    if code:
        lines.append("**Code**\n\n" + _collapsible("Python code", _code_block(code, "python")))

    observation = step.get("observations")
    error = step.get("error")
    if step.get("is_final_answer"):
        lines.append("**Final answer**\n\n" + _inline(step.get("action_output")))
    elif observation:
        lines.append("**Observation**\n\n" + _collapsible("Output", _code_block(observation)))
    if error and isinstance(error, dict):
        message = f"{error.get('type', '')}: {error.get('message', '')}".strip(" :")
        lines.append("**Error**\n\n" + _quote(message))

    usage = step.get("token_usage")
    if isinstance(usage, dict):
        lines.append(
            f"**Tokens:** in {usage.get('input_tokens', 0):,} · "
            f"out {usage.get('output_tokens', 0):,} · total {_usage_total(usage):,}"
        )
    timing = step.get("timing")
    if isinstance(timing, dict) and timing.get("duration") is not None:
        lines.append(f"**Duration:** {timing['duration']:.2f}s")
    return "\n\n".join(lines)


def render_trace(trace: dict) -> str:
    """Render a single trace dict as Markdown."""
    trace_id = trace.get("id", "unknown")
    attempt = trace.get("attempt", 1)
    ok = trace.get("status") == "success"
    in_tok, out_tok, total_tok = _sum_tokens(trace)

    lines = [
        f"# Trace `{trace_id}` — attempt {attempt}",
        "",
        f"**Status:** {'✅ success' if ok else '❌ fail'} · "
        f"**Duration:** {trace.get('duration_seconds', 0):.2f}s",
        f"**Tokens:** in {in_tok:,} · out {out_tok:,} · total {total_tok:,}",
        "",
        "## Task",
        "",
        _quote(trace.get("prompt")),
        "",
        "## Ground truth",
        "",
        _inline(trace.get("ground_truth")),
        "",
        "## Final answer",
        "",
        _inline(trace.get("final_answer")),
    ]
    if not ok and trace.get("error"):
        lines += ["", "## Error", "", _quote(trace["error"])]
    lines += ["", "## Execution flow", "", _mermaid_flow(trace), "", "## Steps"]

    for step in trace.get("steps") or []:
        step_type = step.get("_step_type")
        if step_type == "TaskStep":
            # The task is already shown in the "Task" section.
            continue
        lines.append("")
        if step_type == "PlanningStep":
            lines.append(_render_planning(step))
        elif step_type == "ActionStep":
            lines.append(_render_action(step))
        elif step_type == "FinalAnswerStep":
            lines.append("### 🏁 Final answer\n\n" + _inline(step.get("output")))
        # SystemPromptStep carries nothing worth repeating in the report.
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "traces",
        help="Traces JSON file, or a harness output directory containing raw_traces/traces.json.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help="Directory for the Markdown reports (default: <output_dir>/markdown_reports).",
    )
    args = parser.parse_args()

    traces_file = _resolve_traces_file(Path(args.traces))
    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir(traces_file)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(traces_file, encoding="utf-8") as fh:
        traces = json.load(fh)
    if not isinstance(traces, list):
        raise SystemExit(
            f"Expected a JSON array of traces in {traces_file}, got {type(traces).__name__}."
        )

    # Count attempts per id so filenames stay unique for multi-attempt runs.
    attempts_by_id: dict[str, int] = {}
    for trace in traces:
        if isinstance(trace, dict):
            trace_id = str(trace.get("id"))
            attempts_by_id[trace_id] = attempts_by_id.get(trace_id, 0) + 1

    written = 0
    for trace in traces:
        if not isinstance(trace, dict):
            continue
        trace_id = str(trace.get("id", "unknown"))
        attempt = trace.get("attempt", 1)
        if attempts_by_id.get(trace_id, 1) > 1:
            filename = f"{trace_id}-attempt-{attempt}.md"
        else:
            filename = f"{trace_id}.md"
        filename = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)

        (output_dir / filename).write_text(render_trace(trace), encoding="utf-8")
        written += 1

    print(f"Wrote {written} report(s) to {output_dir.resolve()}/")


if __name__ == "__main__":
    main()
