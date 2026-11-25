"""Analyse the pass@3 leaderboard runs: resolution, scaling, stability, replay determinism and label audit.

Usage:
    python tools/analyze_pass_at_3.py [results/pass@3] [--dataset data/eval.jsonl]
        [--report results/pass@3/analysis.md] [--summary-json results/pass@3/analysis_summary.json]

Accuracy is the leaderboard's *answer accuracy*: an attempt counts when its recorded answer matches
the gold answer (`answer_match`). The report measures, per model:

- answer accuracy, pass@3 (solved in at least one attempt) and pass^3 (solved in all three);
- accuracy per attempt, and accuracy on single-value (A–C) vs. expression (D–F) families;
- pairwise separability (paired task bootstrap of the accuracy difference, 95% CI excluding 0);
- item discrimination (correlation of each task's solve rate with model accuracy);
- replay determinism (tasks whose three attempts issued identical tool-call sequences);
- label audit: tasks where strong models converge on the same wrong answer.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_closed_book_traces import task_family
from analyze_live_vs_local import table

ROOT = Path(__file__).resolve().parents[1]
GOT = re.compile(r"got '?([^,']+?)'?, expected")


def model_name(run_dir: Path) -> str:
    return re.sub(r"-\d{8}-\d{6}$", "", run_dir.name)


def pearson(a, b) -> float:
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else float("nan")


def load(run_dir: Path) -> dict:
    hits: dict[str, list[bool]] = defaultdict(list)
    wrong: dict[str, list[str]] = defaultdict(list)
    for line in (run_dir / "metadata.jsonl").read_text().split("\n"):
        if not line:
            continue
        m = json.loads(line)
        hits[m["id"]].append(bool(m.get("answer_match")))
        g = GOT.search(m.get("error") or "")
        if g:
            wrong[m["id"]].append(g.group(1).strip())
    seqs: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    cp = run_dir / "raw_traces" / "tool_calls.jsonl"
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").split("\n"):
            if line:
                c = json.loads(line)
                seqs[c["id"]][c["attempt"]].append((c.get("arguments"), c.get("response")))
    identical = sum(
        1 for v in seqs.values() if len(v) >= 3 and all(v[a] == v[1] for a in list(v)[1:])
    )
    cfg = json.loads((run_dir / "run_config.json").read_text())
    return {
        "hits": dict(hits),
        "wrong": dict(wrong),
        "identical_replays": identical,
        "replay_tasks": len(seqs),
        "backend": cfg.get("model", {}).get("model_type"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(ROOT / "results" / "pass@3"))
    ap.add_argument("--dataset", default=str(ROOT / "data" / "eval.jsonl"))
    ap.add_argument("--report")
    ap.add_argument("--summary-json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = Path(args.results)
    report = Path(args.report) if args.report else res / "analysis.md"
    summary_path = Path(args.summary_json) if args.summary_json else res / "analysis_summary.json"

    tasks = {}
    for line in Path(args.dataset).read_text(encoding="utf-8").split("\n"):
        if line:
            d = json.loads(line)
            tasks[d["id"]] = d
    fam = {i: task_family(d["prompt"]) for i, d in tasks.items()}
    ids = sorted(tasks)

    runs = {
        model_name(p): load(p)
        for p in sorted(res.iterdir())
        if p.is_dir() and (p / "metadata.jsonl").exists()
    }
    rate = {m: [statistics.mean(r["hits"].get(i, [False])) for i in ids] for m, r in runs.items()}
    acc = {m: statistics.mean(v) for m, v in rate.items()}
    order = sorted(runs, key=lambda m: -acc[m])
    out, summary = ["# Pass@3: analysis output\n"], {"models": {}}

    rows = []
    for m in order:
        h = runs[m]["hits"]
        rec = {
            "backend": runs[m]["backend"],
            "accuracy": acc[m],
            "pass_at_3": statistics.mean(any(h.get(i, [])) for i in ids),
            "pass_hat_3": statistics.mean(all(h.get(i, [False])) for i in ids),
            "per_attempt": [
                statistics.mean(h[i][a] for i in ids if len(h.get(i, [])) > a) for a in range(3)
            ],
            "single_value": statistics.mean(
                r for i, r in zip(ids, rate[m], strict=True) if fam[i] in "ABC"
            ),
            "expressions": statistics.mean(
                r for i, r in zip(ids, rate[m], strict=True) if fam[i] in "DEF"
            ),
            "identical_replays": runs[m]["identical_replays"],
            "replay_tasks": runs[m]["replay_tasks"],
        }
        summary["models"][m] = rec
        rows.append(
            [
                f"`{m}`",
                rec["backend"],
                f"{100 * rec['accuracy']:.1f}",
                f"{100 * rec['pass_at_3']:.1f}",
                f"{100 * rec['pass_hat_3']:.1f}",
                " / ".join(f"{100 * x:.1f}" for x in rec["per_attempt"]),
                f"{100 * rec['single_value']:.0f} / {100 * rec['expressions']:.0f}",
                f"{rec['identical_replays']}/{rec['replay_tasks']}",
            ]
        )
    out.append("## Per-model results\n")
    out.append(
        table(
            [
                "Model",
                "Backend",
                "Accuracy %",
                "Pass@3 %",
                "Pass^3 %",
                "Per attempt %",
                "Single / expr. %",
                "Identical replays",
            ],
            rows,
        )
        + "\n"
    )

    rng = random.Random(args.seed)
    n = len(ids)
    boots = [[rng.randrange(n) for _ in range(n)] for _ in range(2000)]
    sep = {}
    for a, b in itertools.combinations(order, 2):
        d = [x - y for x, y in zip(rate[a], rate[b], strict=True)]
        if not any(d):
            sep[(a, b)] = False
            continue
        bs = sorted(sum(d[i] for i in s) / n for s in boots)
        sep[(a, b)] = bs[49] > 0 or bs[1949] < 0
    summary["separable_pairs"] = [sum(sep.values()), len(sep)]
    out.append("## Resolution\n")
    out.append(
        f"- Separable model pairs (paired task bootstrap, 95%): {sum(sep.values())}/{len(sep)}."
    )
    tiers, cur = [], [order[0]]
    for a, b in itertools.pairwise(order):
        if sep[(a, b)]:
            tiers.append(cur)
            cur = []
        cur.append(b)
    tiers.append(cur)
    summary["tiers"] = tiers
    for k, t in enumerate(tiers, 1):
        out.append(
            f"- Tier {k} ({100 * acc[t[-1]]:.1f}–{100 * acc[t[0]]:.1f}%): {', '.join(f'`{m}`' for m in t)}"
        )
    disc = [pearson([rate[m][k] for m in order], [acc[m] for m in order]) for k in range(n)]
    disc = [x for x in disc if x == x]
    solvers = [sum(rate[m][k] > 0 for m in order) for k in range(n)]
    summary["discrimination"] = {
        "median": statistics.median(disc),
        "min": min(disc),
        "n": len(disc),
        "unsolved_by_all": sum(s == 0 for s in solvers),
    }
    out.append(
        f"- Item discrimination over {len(disc)} solvable tasks: median r = {statistics.median(disc):.2f}, "
        f"min r = {min(disc):.2f}; tasks unsolved by every model: {sum(s == 0 for s in solvers)}.\n"
    )

    out.append("## Label audit: consensus on a wrong answer\n")
    strong = [m for m in order if acc[m] >= 0.7]
    audit = []
    for i in ids:
        c = Counter(v for m in strong for v in runs[m]["wrong"].get(i, []))
        if c:
            val, k = c.most_common(1)[0]
            models = sum(val in runs[m]["wrong"].get(i, []) for m in strong)
            if models >= len(strong) // 2:
                audit.append((i, val, k, models, tasks[i].get("ground_truth")))
    summary["label_audit"] = [
        {"id": i, "consensus": v, "attempts": k, "models": mo, "gold": g}
        for i, v, k, mo, g in audit
    ]
    if audit:
        out.append(
            table(
                ["Task", "Gold", "Consensus answer", "Attempts", f"Models (of {len(strong)})"],
                [[f"`{i}`", g, v, k, mo] for i, v, k, mo, g in audit],
            )
            + "\n"
        )
    else:
        out.append("None.\n")

    report.write_text("\n".join(out), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {report} and {summary_path}")


if __name__ == "__main__":
    main()
