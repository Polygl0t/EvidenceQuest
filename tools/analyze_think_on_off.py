"""Compare EvidenceQuest runs with reasoning ("thinking") enabled and disabled.

Usage:
    python tools/analyze_think_on_off.py [results/think-on-vs-think-off]
        [--report results/think-on-vs-think-off/analysis.md]
        [--summary-json results/think-on-vs-think-off/analysis_summary.json]
        [--max-trace-mb 400]

Runs in `off/` and `on/` are paired by model name. Tucano3 has no hybrid checkpoint, so each
`Tucano3-<size>-Instruct` (off) is paired with its sibling `Tucano3-<size>-Think` (on).

The report measures, per pair:

- accuracy (Wilson intervals), exact McNemar test and Holm correction;
- per-step generation budget, output tokens, wall-clock time and step-limit rate;
- "no-code" action steps, i.e. steps whose output held no executable `<code>` block
  (number of agent steps minus the number of logged tool calls);
- from `raw_traces/traces.json` (when present and smaller than `--max-trace-mb`): why the on-run
  steps held no code (reasoning cut by the token budget, reasoning stopped early, or reasoning
  closed but `<code>` opener missing), how often the planning step was lost inside the reasoning,
  how often an unparsed output already held the ground truth, and how many steps needed more
  than half of a doubled budget.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_closed_book_traces import wilson
from analyze_live_vs_local import holm, mcnemar, table

ROOT = Path(__file__).resolve().parents[1]
CAP_SLACK = 8  # a step "hit the budget" if it produced at least budget - 8 output tokens


def base_name(run_dir: Path) -> str:
    return re.sub(r"-\d{8}-\d{6}$", "", run_dir.name)


def pair_key(name: str) -> str:
    return re.sub(r"-(Instruct|Think)$", "", name)


def load_run(run_dir: Path) -> dict:
    meta = {}
    for line in (run_dir / "metadata.jsonl").read_text().split("\n"):
        if line:
            m = json.loads(line)
            meta[m["id"]] = m
    by_trace = Counter()
    cp = run_dir / "raw_traces" / "tool_calls.jsonl"
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").split("\n"):
            if line:
                by_trace[json.loads(line)["id"]] += 1
    # raw traces are keyed by `trace_id` when a record's task id was re-assigned
    logged = Counter({tid: by_trace[m.get("trace_id", tid)] for tid, m in meta.items()})
    cfg = json.loads((run_dir / "run_config.json").read_text())
    res = json.loads((run_dir / "results.json").read_text())
    model = cfg.get("model", {})
    return {
        "dir": run_dir,
        "name": base_name(run_dir),
        "meta": meta,
        "logged": logged,
        "budget": model.get("max_new_tokens"),
        "context": model.get("context_window"),
        "thinking_flag": model.get("enable_thinking"),
        "out_tokens": res["tokens_stats"]["output"]["avg"],
        "in_tokens": res["tokens_stats"]["input"]["avg"],
        "time": res["time_stats"]["avg"],
    }


def _text(step: dict) -> str:
    c = (step.get("model_output_message") or {}).get("content") or ""
    if isinstance(c, list):
        c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    return c


def _digits(s: str) -> str:
    return re.sub(r"[^\d]", "", s)


def trace_stats(run: dict, max_mb: float) -> dict | None:
    path = run["dir"] / "raw_traces" / "traces.json"
    if not path.exists() or path.stat().st_size > max_mb * 2**20:
        return None
    cap = run["budget"]
    half = cap // 2
    s = Counter()
    # grading comes from metadata.jsonl, which is authoritative over the raw trace
    status = {m.get("trace_id", tid): m.get("status") for tid, m in run["meta"].items()}
    for att in json.loads(path.read_text(encoding="utf-8")):
        gt = _digits(str(att.get("ground_truth", "")))
        truth_seen = False
        needed_half = False
        for step in att["steps"]:
            kind = step.get("_step_type")
            out = (step.get("token_usage") or {}).get("output_tokens") or 0
            txt = _text(step)
            if kind == "PlanningStep":
                s["plan"] += 1
                if "</think>" not in txt:
                    s["plan_lost"] += 1
                continue
            if kind != "ActionStep":
                continue
            s["action"] += 1
            s["action_out"] += out
            if out > half:
                s["steps_over_half"] += 1
                needed_half = True
            if out >= cap - CAP_SLACK:
                s["cap_hit"] += 1
            err = step.get("error")
            msg = err.get("message", "") if isinstance(err, dict) else str(err or "")
            if step.get("code_action") or "code parsing" not in msg:
                continue
            if "</think>" in txt:
                s["nocode_missing_tag"] += 1
                after = txt.split("</think>", 1)[1]
                if gt and len(gt) >= 3 and gt in _digits(after):
                    truth_seen = True
            elif out >= cap - CAP_SLACK:
                s["nocode_cap"] += 1
            else:
                s["nocode_stopped"] += 1
        ok = status.get(att.get("id"), att.get("status")) == "success"
        s["truth_unsubmitted"] += truth_seen and not ok
        s["success_needed_half"] += ok and needed_half
        s["success"] += ok
    return dict(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(ROOT / "results" / "think-on-vs-think-off"))
    ap.add_argument("--report")
    ap.add_argument("--summary-json")
    ap.add_argument("--max-trace-mb", type=float, default=400.0)
    args = ap.parse_args()
    res = Path(args.results)
    report = Path(args.report) if args.report else res / "analysis.md"
    summary_path = Path(args.summary_json) if args.summary_json else res / "analysis_summary.json"

    runs: dict[str, dict[str, dict]] = {}
    for env in ("off", "on"):
        for rd in sorted(p for p in (res / env).iterdir() if (p / "metadata.jsonl").exists()):
            r = load_run(rd)
            runs.setdefault(pair_key(r["name"]), {})[env] = r
    pairs = sorted(
        (k for k in runs if {"off", "on"} <= runs[k].keys()),
        key=lambda k: -sum(m["status"] == "success" for m in runs[k]["off"]["meta"].values()),
    )
    out, summary = ["# Thinking on vs. off: analysis output\n"], {"pairs": {}}

    rows, pvals = [], {}
    for k in pairs:
        off, on = runs[k]["off"], runs[k]["on"]
        ids = sorted(off["meta"])
        a = [off["meta"][i]["status"] == "success" for i in ids]
        b = [on["meta"].get(i, {}).get("status") == "success" for i in ids]
        n = len(ids)
        lo = sum(x and not y for x, y in zip(a, b, strict=True))
        hi = sum(y and not x for x, y in zip(a, b, strict=True))
        p = mcnemar(lo, hi)
        pvals[k] = p

        def run_stats(r: dict) -> dict:
            m = list(r["meta"].values())
            steps = sum(x["num_steps"] or 0 for x in m)
            return {
                "acc": sum(x["status"] == "success" for x in m),
                "max_steps": sum(x["finish_reason"] == "max_steps" for x in m),
                "steps": steps,
                "nocode": steps - sum(r["logged"].values()),
                "out_tokens": r["out_tokens"],
                "in_tokens": r["in_tokens"],
                "time": r["time"],
                "budget": r["budget"],
                "context": r["context"],
            }

        so, sn = run_stats(off), run_stats(on)
        summary["pairs"][k] = {
            "off": so,
            "on": sn,
            "off_only": lo,
            "on_only": hi,
            "mcnemar_p": p,
            "off_name": off["name"],
            "on_name": on["name"],
            "traces_on": trace_stats(on, args.max_trace_mb),
        }
        rows.append((k, n, so, sn, lo, hi, p))
    adj = holm(pvals)

    out.append("## Accuracy\n")
    t = []
    for k, n, so, sn, lo, hi, p in rows:
        wo, wn = wilson(so["acc"], n), wilson(sn["acc"], n)
        summary["pairs"][k]["mcnemar_p_holm"] = adj[k]
        t.append(
            [
                f"`{k}`",
                f"{so['context']:,}",
                f"{so['budget']:,} / {sn['budget']:,}",
                f"{100 * so['acc'] / n:.1f} [{100 * wo[0]:.1f}, {100 * wo[1]:.1f}]",
                f"{100 * sn['acc'] / n:.1f} [{100 * wn[0]:.1f}, {100 * wn[1]:.1f}]",
                f"{100 * (sn['acc'] - so['acc']) / n:+.1f}",
                f"{lo} / {hi}",
                f"{p:.3f}",
                f"{adj[k]:.3f}",
            ]
        )
    out.append(
        table(
            [
                "Pair",
                "Context",
                "Budget/step off / on",
                "Off % [95% CI]",
                "On % [95% CI]",
                "Δ pp",
                "Off only / on only",
                "McNemar p",
                "Holm p",
            ],
            t,
        )
        + "\n"
    )

    hybrid = [k for k in pairs if not k.startswith("Tucano3")]
    for label, ks in (("hybrid models", hybrid), ("all pairs", pairs)):
        n = 120 * len(ks)
        a = sum(summary["pairs"][k]["off"]["acc"] for k in ks)
        b = sum(summary["pairs"][k]["on"]["acc"] for k in ks)
        lo = sum(summary["pairs"][k]["off_only"] for k in ks)
        hi = sum(summary["pairs"][k]["on_only"] for k in ks)
        summary.setdefault("pooled", {})[label] = {
            "off": a,
            "on": b,
            "n": n,
            "off_only": lo,
            "on_only": hi,
            "mcnemar_p": mcnemar(lo, hi),
        }
        out.append(
            f"- Pooled, {label} ({len(ks)}): off {100 * a / n:.1f}%, on {100 * b / n:.1f}% "
            f"({100 * (b - a) / n:+.1f} pp); off only {lo}, on only {hi}; McNemar p = {mcnemar(lo, hi):.2g}."
        )
    out.append("")

    out.append("## Cost and step health\n")
    t = []
    for k, n, so, sn, *_ in rows:
        t.append(
            [
                f"`{k}`",
                f"{so['out_tokens'] / 1000:.1f}k / {sn['out_tokens'] / 1000:.1f}k",
                f"{so['in_tokens'] / 1000:.0f}k / {sn['in_tokens'] / 1000:.0f}k",
                f"{so['time']:.0f} / {sn['time']:.0f}",
                f"{100 * so['max_steps'] / n:.0f} / {100 * sn['max_steps'] / n:.0f}",
                f"{100 * so['nocode'] / so['steps']:.0f} / {100 * sn['nocode'] / sn['steps']:.0f}",
            ]
        )
    out.append(
        table(
            [
                "Pair",
                "Output tokens/attempt off / on",
                "Input tokens/attempt off / on",
                "Time/attempt (s) off / on",
                "Max-steps % off / on",
                "No-code steps % off / on",
            ],
            t,
        )
        + "\n"
    )

    out.append("## Tasks whose on-attempt had no no-code step\n")
    t, tot = [], Counter()
    for k, *_ in rows:
        off, on = runs[k]["off"], runs[k]["on"]
        clean = [i for i, m in on["meta"].items() if (m["num_steps"] or 0) == on["logged"][i]]
        a = [off["meta"][i]["status"] == "success" for i in clean]
        b = [on["meta"][i]["status"] == "success" for i in clean]
        lo = sum(x and not y for x, y in zip(a, b, strict=True))
        hi = sum(y and not x for x, y in zip(a, b, strict=True))
        summary["pairs"][k]["clean"] = {"n": len(clean), "off": sum(a), "on": sum(b)}
        if not k.startswith("Tucano3"):
            tot.update(n=len(clean), off=sum(a), on=sum(b), lo=lo, hi=hi)
        t.append([f"`{k}`", len(clean), sum(a), sum(b), f"{mcnemar(lo, hi):.3f}"])
    out.append(table(["Pair", "Tasks", "Off correct", "On correct", "McNemar p"], t) + "\n")
    summary["clean_hybrid"] = dict(tot)
    out.append(
        f"- Hybrid models: {tot['n']} tasks, off {tot['off']}, on {tot['on']}; "
        f"McNemar p = {mcnemar(tot['lo'], tot['hi']):.3f}.\n"
    )

    out.append("## Why thinking steps hold no code (on runs, from traces)\n")
    t = []
    for k, *_ in rows:
        s = summary["pairs"][k]["traces_on"]
        if not s:
            t.append([f"`{k}`"] + ["(trace not read)"] + [""] * 6)
            continue
        nc = s.get("nocode_cap", 0) + s.get("nocode_stopped", 0) + s.get("nocode_missing_tag", 0)
        t.append(
            [
                f"`{k}`",
                s["action"],
                nc,
                s.get("nocode_cap", 0),
                s.get("nocode_stopped", 0),
                s.get("nocode_missing_tag", 0),
                f"{s.get('plan_lost', 0)}/{s['plan']}",
                s.get("truth_unsubmitted", 0),
            ]
        )
    out.append(
        table(
            [
                "Pair",
                "Action steps",
                "No-code steps",
                "Budget exhausted",
                "Stopped in reasoning",
                "Closed, no `<code>`",
                "Plans lost in reasoning",
                "Failed attempts with truth in unparsed output",
            ],
            t,
        )
        + "\n"
    )

    out.append("## Did the doubled budget get used? (on runs, from traces)\n")
    for k, _n, so, sn, *_ in rows:
        s = summary["pairs"][k]["traces_on"]
        if sn["budget"] > so["budget"] and s:
            out.append(
                f"- `{k}`: {s.get('steps_over_half', 0)}/{s['action']} action steps used more than "
                f"{sn['budget'] // 2:,} tokens; {s.get('success_needed_half', 0)}/{s['success']} "
                f"successful attempts had such a step; {s.get('cap_hit', 0)} steps still hit {sn['budget']:,}."
            )
    out.append("")

    report.write_text("\n".join(out), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    print(f"wrote {report} and {summary_path}")


if __name__ == "__main__":
    main()
