#!/usr/bin/env python3
"""Generate the EvidenceQuest leaderboard README from the eval JSON files.

Usage:
    python leaderboard/create_leaderboard.py
"""

import json
from pathlib import Path

LEADERBOARD_DIR = Path(__file__).resolve().parent
EVALS_DIR = LEADERBOARD_DIR / "evals"
README_PATH = LEADERBOARD_DIR / "README.md"

# (folder in `evals/`, section title, description). The order is the display
# order: the main result (pass@3 on local tools) comes first.
SECTIONS = [
    (
        "pass@3-local",
        "Pass@3 Local",
        "Three tries per task, with the agent's tools served from a local, frozen snapshot of "
        "the web sources. **Main result.**",
    ),
    (
        "pass@1-live",
        "Pass@1 Live",
        "One try per task, with the agent's tools calling the live web.",
    ),
    (
        "closed-book",
        "Closed Book",
        "One try per task with no tools (`--no-tools`): the model can only answer from its own "
        "knowledge.",
    ),
]

# Folders compared in the "Think ON/OFF" table (hybrid models, same task set).
THINK_ON_DIR = "pass@1-local-think-on"
THINK_OFF_DIR = "pass@1-local-think-off"


def format_pct(value: float) -> str:
    """Format a rate in the 0.0-1.0 range as a percentage string."""
    return f"{value * 100:.2f}%"


def format_count(value: float) -> str:
    """Format an integer-valued count with thousands separators."""
    return f"{int(round(value)):,}"


def format_delta(value: float) -> str:
    """Format a signed difference between two rates, in percentage points."""
    return f"{value * 100:+.2f} pp"


def load_models(evals_dir: Path) -> list[dict]:
    """Load the model results of one eval folder, best answer accuracy first.

    Args:
        evals_dir: Directory containing the eval JSON files.

    Returns:
        A list of dicts with the metrics shown on the leaderboard.
    """
    models = []
    for path in sorted(evals_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        models.append(
            {
                "name": path.stem,
                "answer": data["answer_accuracy"],
                "answer_se": data["answer_accuracy_std_error"],
                "pass_at_k": data["pass_at_k"],
                "pass_at_k_se": data["pass_at_k_std_error"],
                "solved": data["tasks_solved_at_least_once"],
                "avg_tokens": data["tokens_stats"]["total"]["avg"],
                "max_steps_rate": data.get("max_steps_rate"),
                "num_tasks": data.get("num_tasks", 0),
                "num_tries": data.get("num_tries", 0),
            }
        )

    # Sorted by answer accuracy, best first (name breaks ties).
    models.sort(key=lambda model: (-model["answer"], model["name"].lower()))
    return models


def _markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Render rows as a Markdown table whose first column is left-aligned."""
    separator = "| " + " | ".join(["---", *["---:"] * (len(headers) - 1)]) + " |"
    return [
        "| " + " | ".join(headers) + " |",
        separator,
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def build_table(models: list[dict]) -> list[str]:
    """Build the Markdown leaderboard table of one section."""
    k = max(model["num_tries"] for model in models)
    # With a single try, pass@1 is the answer accuracy: skip the redundant columns.
    with_pass_k = k > 1
    with_max_steps = all(model["max_steps_rate"] is not None for model in models)

    headers = ["Model", "Answer accuracy", "Answer accuracy SE"]
    if with_pass_k:
        headers += [f"Pass@{k}", f"Pass@{k} SE", "Tasks solved (≥ 1)"]
    if with_max_steps:
        headers.append("Max steps")
    headers.append("Avg tokens")

    rows = []
    for model in models:
        row = [model["name"], format_pct(model["answer"]), format_pct(model["answer_se"])]
        if with_pass_k:
            row += [
                format_pct(model["pass_at_k"]),
                format_pct(model["pass_at_k_se"]),
                format_count(model["solved"]),
            ]
        if with_max_steps:
            row.append(format_pct(model["max_steps_rate"]))
        row.append(format_count(model["avg_tokens"]))
        rows.append(row)
    return _markdown_table(headers, rows)


def build_think_table(on_models: list[dict], off_models: list[dict]) -> list[str]:
    """Build the Think ON vs. OFF comparison table.

    Only models present in both folders (same file name) are compared.
    """
    off_by_name = {model["name"]: model for model in off_models}
    pairs = [(on, off_by_name[on["name"]]) for on in on_models if on["name"] in off_by_name]
    # Best thinking-ON accuracy first (name breaks ties).
    pairs.sort(key=lambda pair: (-pair[0]["answer"], pair[0]["name"].lower()))

    def steps(model: dict) -> str:
        return "n/a" if model["max_steps_rate"] is None else format_pct(model["max_steps_rate"])

    headers = [
        "Model",
        "Think OFF accuracy",
        "Think ON accuracy",
        "Δ accuracy",
        "Think OFF max steps",
        "Think ON max steps",
        "Think OFF avg tokens",
        "Think ON avg tokens",
    ]
    rows = [
        [
            on["name"],
            f"{format_pct(off['answer'])} ± {format_pct(off['answer_se'])}",
            f"{format_pct(on['answer'])} ± {format_pct(on['answer_se'])}",
            format_delta(on["answer"] - off["answer"]),
            steps(off),
            steps(on),
            format_count(off["avg_tokens"]),
            format_count(on["avg_tokens"]),
        ]
        for on, off in pairs
    ]
    return _markdown_table(headers, rows) if rows else []


def build_legend(num_tasks: int) -> list[str]:
    """Build the legend explaining every leaderboard column."""
    return [
        "### Legend",
        "",
        f"Every model was evaluated on the same {num_tasks} tasks.",
        "",
        "- **Model:** Identifier of the evaluated model.",
        "- **Answer accuracy:** Mean over tasks of the "
        "per-task answer rate. For each task, an attempt counts whenever its "
        "recorded final answer matches the gold answer, even if the run did not "
        "finish cleanly (e.g. a forced answer after reaching `max_steps`); the "
        "column averages those rates over all tasks.",
        "- **Answer accuracy SE:** Standard error of *Answer accuracy* across "
        "tasks (`std / √num_tasks`): the uncertainty of that average.",
        "- **Pass@3:** *Secondary metric* (Pass@3 table only). Share of tasks "
        "solved in at least one of their 3 attempts.",
        "- **Pass@3 SE:** Standard error of *Pass@3* across tasks (`std / √num_tasks`).",
        "- **Tasks solved (≥ 1):** Number of tasks solved at least once out of "
        f"the {num_tasks} evaluated; equals *Pass@3* × {num_tasks} (up to rounding).",
        "- **Max steps:** Share of attempts that ran out of the "
        "`--max-steps` budget without producing an answer.",
        "- **Avg tokens:** Mean total tokens per attempt (prompt + generated), "
        "averaged over all recorded traces.",
        "- **Think OFF / ON accuracy:** *Answer accuracy* (± its SE) of the same "
        "hybrid model with thinking disabled / enabled; **Δ accuracy** is ON minus "
        "OFF, in percentage points.",
        "",
    ]


def main() -> None:
    lines = [
        "# EvidenceQuest Leaderboard 🏆",
        "",
        "Performance of models evaluated on [EvidenceQuest](../README.md).",
        "",
    ]

    num_tasks = 0
    n_results = 0
    for folder, title, description in SECTIONS:
        models = load_models(EVALS_DIR / folder)
        lines += [f"## {title}", "", description, ""]
        if models:
            lines += [*build_table(models), ""]
            num_tasks = max(num_tasks, *(model["num_tasks"] for model in models))
            n_results += len(models)
        else:
            lines += ["_No models evaluated yet._", ""]

    on_models = load_models(EVALS_DIR / THINK_ON_DIR)
    off_models = load_models(EVALS_DIR / THINK_OFF_DIR)
    lines += [
        "## Pass@1 Local — Think ON vs. OFF",
        "",
        "One try per task on local tools, comparing hybrid models (the same model "
        "with thinking enabled vs. disabled). Sorted by Think ON accuracy.",
        "",
    ]
    think_table = build_think_table(on_models, off_models)
    lines += [*think_table, ""] if think_table else ["_No models evaluated yet._", ""]

    lines += build_legend(num_tasks)
    lines += [
        "> Regenerated with `python create_leaderboard.py`.",
        "",
    ]

    README_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {README_PATH} with {n_results} result(s) and the Think ON/OFF table.")


if __name__ == "__main__":
    main()
