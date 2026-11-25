"""Compare paired live and local EvidenceQuest runs: accuracy, ranking, task agreement and behaviour.

Usage:
    python tools/analyze_live_vs_local.py [results/live-vs-Local] [--dataset data/eval.jsonl]
        [--report results/live-vs-Local/analysis.md] [--summary-json results/live-vs-Local/analysis_summary.json]

The report measures:

- per-model accuracy (Wilson intervals), paired discordance, Cohen's kappa and an exact McNemar test;
- an upper bound on the disagreement that sampling noise alone can produce;
- pooled accuracy with a paired task bootstrap, and rank agreement (Pearson, Spearman, Kendall);
- accuracy per task family (same families as `analyze_closed_book_traces.py`);
- per-task solve counts and a sign-permutation test of whether flips concentrate on the same tasks;
- web-search health (results / empty / transport failure / irrelevant), page-fetch errors and tool mix;
- "broken-search" attempts, where every `web_search` call failed or came back empty;
- "irrelevant-search" attempts, where `web_search` answered but most judged result lists share
  no content word with their query;
- model-side failure signatures (step errors, repeated actions, harness errors) and their
  live/local correlation.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_closed_book_traces import FAMILIES, task_family, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENVS = ("live", "local")
STRUCTURED = (
    "ibge_dados",
    "ibge_municipios",
    "crossref_search",
    "wikipedia_search",
    "arxiv_search",
)
TOOLS = (
    "web_search",
    "visit_webpage",
    *STRUCTURED,
    "search_artifact",
    "read_artifact",
    "list_artifacts",
)
WS_OK = "## Resultados da Pesquisa"
WS_NONE = re.compile(r"Nenhum resultado encontrado para")
WS_FAIL = re.compile(r"Nenhum resultado encontrado para '.*?' \(a busca falhou", re.S)
FETCH_ERR = re.compile(
    r"Error fetching the webpage|The request timed out|An unexpected error occurred"
)
FETCH_CODE = re.compile(r"Error fetching the webpage: (\d{3})")
BROKEN_RATE = (
    0.10  # a run is "search-degraded" if more than 10% of web_search responses failed or were empty
)
# Relevance check for web_search results. A call is judged only when the step's code holds exactly
# one `web_search` call with a literal query and the observation holds exactly one result list.
# The list is "irrelevant" when none of the query's content words occurs in it.
WS_QUERY = re.compile(r"""web_search\(\s*(?:query\s*=\s*)?(['"])(.*?)\1""")
WS_CALL = re.compile(r"\bweb_search\s*\(")
WS_VAR = re.compile(r"\bweb_search\(\s*(?:query\s*=\s*)?([A-Za-z_]\w*)\s*\)")
STOPWORDS = {
    "para",
    "com",
    "sem",
    "dos",
    "das",
    "del",
    "de",
    "da",
    "do",
    "em",
    "no",
    "na",
    "nos",
    "nas",
    "por",
    "que",
    "qual",
    "quais",
    "como",
    "uma",
    "um",
    "the",
    "and",
    "of",
    "populacao",
    "municipio",
    "municipios",
    "censo",
    "ibge",
}


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _content_words(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", _fold(s)) if len(t) > 3 and t not in STOPWORDS}


def judge_search(code: str, resp: str) -> str | None:
    """Return "relevant", "irrelevant" or None (not judged) for one agent step."""
    if len(WS_CALL.findall(code)) != 1 or resp.count(WS_OK) != 1:
        return None
    queries = [q for _, q in WS_QUERY.findall(code)]
    if not queries:  # query passed through a variable: `q = "..."; web_search(query=q)`
        var = WS_VAR.search(code)
        if var:
            queries = [
                q
                for _, q in re.findall(
                    r"^\s*" + re.escape(var.group(1)) + r"\s*=\s*(['\"])(.*?)\1", code, re.M
                )
            ]
    if len(queries) != 1:
        return None
    q = _content_words(queries[0])
    if len(q) < 2:
        return None
    body = _content_words(resp.split(WS_OK, 1)[1][:6000])
    return "relevant" if q & body else "irrelevant"


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for j, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - j) * pvals[k]))
        out[k] = running
    return out


def model_name(run_dir: Path) -> str:
    return re.sub(r"-\d{8}-\d{6}$", "", run_dir.name)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def pearson(a, b) -> float:
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def kendall(a, b) -> tuple[float, int, int]:
    c = d = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            s = (a[i] - a[j]) * (b[i] - b[j])
            c += s > 0
            d += s < 0
    return ((c - d) / (c + d) if c + d else float("nan"), c, d)


def load_run(run_dir: Path) -> dict:
    meta = {}
    for line in (run_dir / "metadata.jsonl").read_text().split("\n"):
        if line:
            m = json.loads(line)
            meta[m["id"]] = m
    calls: dict[str, list] = {}
    cp = run_dir / "raw_traces" / "tool_calls.jsonl"
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").split("\n"):
            if line:
                c = json.loads(line)
                calls.setdefault(c["id"], []).append(c)
    cfg = json.loads((run_dir / "run_config.json").read_text())
    run = cfg.get("run", cfg)
    feats = {}
    for tid, m in meta.items():
        f = Counter(
            dict.fromkeys(
                (
                    "ws_ok",
                    "ws_fail",
                    "ws_empty",
                    "ws_relevant",
                    "ws_irrelevant",
                    "fetch_err",
                    "n_steps_logged",
                    "step_errors",
                    "repeated_steps",
                    *("call_" + t for t in TOOLS),
                ),
                0,
            )
        )
        seen_code: set[str] = set()
        # raw traces are keyed by `trace_id` when a record's task id was re-assigned
        for c in calls.get(m.get("trace_id", tid), []):
            code = c.get("arguments") or ""
            resp = c.get("response") or ""
            f["n_steps_logged"] += 1
            f["step_errors"] += bool(c.get("error"))
            f["repeated_steps"] += code.strip() in seen_code
            seen_code.add(code.strip())
            verdict = judge_search(code, resp)
            if verdict:
                f["ws_" + verdict] += 1
            for t in TOOLS:
                f["call_" + t] += len(re.findall(r"\b" + t + r"\s*\(", code))
            fail = len(WS_FAIL.findall(resp))
            f["ws_ok"] += resp.count(WS_OK)
            f["ws_fail"] += fail
            f["ws_empty"] += len(WS_NONE.findall(resp)) - fail
            f["fetch_err"] += len(FETCH_ERR.findall(resp))
            for code_ in FETCH_CODE.findall(resp):
                f["fetch_" + code_] += 1
        f["ws_resp"] = f["ws_ok"] + f["ws_fail"] + f["ws_empty"]
        feats[tid] = {
            **f,
            "ok": m.get("status") == "success",
            "finish": m.get("finish_reason"),
            "steps": m.get("num_steps") or 0,
            "tokens": m.get("total_tokens") or 0,
            "dur": m.get("duration_seconds") or 0.0,
            "broken_search": f["ws_ok"] == 0 and f["ws_resp"] > 0,
            # most judged result lists of the attempt were irrelevant
            "irrelevant_search": f["ws_irrelevant"] > f["ws_relevant"],
        }
    tools = {t["name"]: t["class"].rsplit(".", 1)[-1] for t in run.get("tools", [])}
    return {
        "dir": run_dir.name,
        "feats": feats,
        "prompt_hash": run.get("prompt_hash", ""),
        "dataset_hash": run.get("dataset_hash", ""),
        "search_tool": tools.get("web_search"),
        "fetch_tool": tools.get("visit_webpage"),
        "snapshot": run.get("local_snapshot_date"),
        "max_new_tokens": run.get("max_new_tokens"),
        "context_window": run.get("context_window"),
        "temperature": run.get("temperature"),
        "seed": run.get("seed"),
    }


def table(headers, rows) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|",
    ]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def pct(k, n, d=1):
    return "n/a" if not n else f"{100 * k / n:.{d}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(ROOT / "results" / "live-vs-Local"))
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
    fam = {tid: task_family(d["prompt"]) for tid, d in tasks.items()}
    ids = sorted(tasks)

    runs: dict[str, dict[str, dict]] = {}
    for env in ENVS:
        for rd in sorted(p for p in (res / env).iterdir() if (p / "metadata.jsonl").exists()):
            runs.setdefault(model_name(rd), {})[env] = load_run(rd)
    models = [m for m in runs if all(e in runs[m] for e in ENVS)]
    models.sort(key=lambda m: sum(f["ok"] for f in runs[m]["live"]["feats"].values()))
    F = {(e, m): runs[m][e]["feats"] for m in models for e in ENVS}
    ok = lambda e, m, i: int(F[(e, m)][i]["ok"])  # noqa: E731
    out, summary = [], {"models": models, "per_model": {}}

    out.append("# Live vs. local: analysis output\n")
    out.append("## Configuration check\n")
    rows = []
    for m in models:
        L, C = runs[m]["live"], runs[m]["local"]
        same = lambda k, L=L, C=C: (  # noqa: E731
            "same" if L[k] == C[k] else f"{L[k]} / {C[k]}"
        )
        rows.append(
            [
                f"`{m}`",
                L["dir"],
                C["dir"],
                f"{L['search_tool']} / {C['search_tool']}",
                "same"
                if L["prompt_hash"] == C["prompt_hash"]
                else f"{L['prompt_hash'][:8]} / {C['prompt_hash'][:8]}",
                same("dataset_hash"),
                same("max_new_tokens"),
                same("context_window"),
                f"{L['temperature']}/{L['seed']}",
                C["snapshot"],
            ]
        )
    out.append(
        table(
            [
                "Model",
                "Live run",
                "Local run",
                "web_search (live / local)",
                "Prompt",
                "Dataset",
                "Max new tok.",
                "Context",
                "Temp./seed",
                "Snapshot",
            ],
            rows,
        )
        + "\n"
    )

    out.append("## Table 1. Accuracy per model\n")
    rows = []
    for m in models:
        a = [ok("live", m, i) for i in ids]
        b = [ok("local", m, i) for i in ids]
        n = len(ids)
        la, ca = sum(a), sum(b)
        both = sum(x and y for x, y in zip(a, b, strict=True))
        lo = sum(x and not y for x, y in zip(a, b, strict=True))
        co = sum(y and not x for x, y in zip(a, b, strict=True))
        dis = lo + co
        p = (la + ca) / (2 * n)
        wl, wc = wilson(la, n), wilson(ca, n)
        rec = {
            "live": la,
            "local": ca,
            "n": n,
            "both": both,
            "live_only": lo,
            "local_only": co,
            "agreement": 1 - dis / n,
            "kappa": kappa(a, b),
            "mcnemar_p": mcnemar(lo, co),
            "noise_bound": 2 * p * (1 - p),
        }
        summary["per_model"][m] = rec
        rows.append(
            [
                f"`{m}`",
                f"{100 * la / n:.1f} [{100 * wl[0]:.1f}, {100 * wl[1]:.1f}]",
                f"{100 * ca / n:.1f} [{100 * wc[0]:.1f}, {100 * wc[1]:.1f}]",
                f"{100 * (ca - la) / n:+.1f}",
                both,
                lo,
                co,
                f"{100 * dis / n:.1f}",
                f"{100 * rec['noise_bound']:.1f}",
                f"{rec['kappa']:.2f}",
                f"{rec['mcnemar_p']:.3f}",
            ]
        )
    adj = holm({m: summary["per_model"][m]["mcnemar_p"] for m in models})
    for m, row in zip(models, rows, strict=True):
        summary["per_model"][m]["mcnemar_p_holm"] = adj[m]
        row.append(f"{adj[m]:.3f}")
    out.append(
        table(
            [
                "Model",
                "Live % [95% CI]",
                "Local % [95% CI]",
                "Δ pp",
                "Both",
                "Live only",
                "Local only",
                "Disagree %",
                "Noise bound %",
                "κ",
                "McNemar p",
                "Holm p",
            ],
            rows,
        )
        + "\n"
    )

    degraded = []
    for m in models:
        f = F[("live", m)].values()
        resp = sum(x["ws_resp"] for x in f)
        bad = sum(x["ws_fail"] + x["ws_empty"] for x in f)
        judged = sum(x["ws_relevant"] + x["ws_irrelevant"] for x in f)
        irr = sum(x["ws_irrelevant"] for x in f)
        if (resp and bad / resp > BROKEN_RATE) or (judged and irr / judged > BROKEN_RATE):
            degraded.append(m)
    clean = [m for m in models if m not in degraded]
    summary["degraded_live_runs"] = degraded

    def pooled(ms, label):
        n = len(ids) * len(ms)
        la = sum(ok("live", m, i) for m in ms for i in ids)
        ca = sum(ok("local", m, i) for m in ms for i in ids)
        b = sum(ok("live", m, i) and not ok("local", m, i) for m in ms for i in ids)
        c = sum(ok("local", m, i) and not ok("live", m, i) for m in ms for i in ids)
        rng = random.Random(args.seed)
        ds = []
        for _ in range(5000):
            s = [rng.choice(ids) for _ in ids]
            ds.append(sum(ok("local", m, i) - ok("live", m, i) for m in ms for i in s) / n)
        ds.sort()
        lo_ci, hi_ci = ds[int(0.025 * len(ds)) - 1], ds[int(0.975 * len(ds)) - 1]
        summary.setdefault("pooled", {})[label] = {
            "models": ms,
            "live": la,
            "local": ca,
            "n": n,
            "live_only": b,
            "local_only": c,
            "mcnemar_p": mcnemar(b, c),
            "delta_ci95": [lo_ci, hi_ci],
        }
        return [
            label,
            len(ms),
            f"{la}/{n} ({pct(la, n)})",
            f"{ca}/{n} ({pct(ca, n)})",
            f"{100 * (ca - la) / n:+.1f}",
            f"[{100 * lo_ci:+.1f}, {100 * hi_ci:+.1f}]",
            b,
            c,
            f"{mcnemar(b, c):.3f}",
        ]

    out.append("## Pooled accuracy\n")
    out.append(
        table(
            [
                "Subset",
                "Models",
                "Live",
                "Local",
                "Δ pp",
                "Δ 95% CI (task bootstrap)",
                "Live only",
                "Local only",
                "McNemar p",
            ],
            [pooled(models, "all models"), pooled(clean, "healthy live search only")],
        )
        + "\n"
    )
    out.append(
        f"Degraded live runs (>{int(100 * BROKEN_RATE)}% of web_search responses failed or empty, "
        f"or >{int(100 * BROKEN_RATE)}% of judged result lists irrelevant): "
        f"{', '.join('`' + m + '`' for m in degraded) or 'none'}.\n"
    )

    la = [sum(ok("live", m, i) for i in ids) for m in models]
    ca = [sum(ok("local", m, i) for i in ids) for m in models]
    kt = kendall(la, ca)
    summary["ranking"] = {
        "pearson": pearson(la, ca),
        "spearman": pearson(ranks(la), ranks(ca)),
        "kendall": kt[0],
        "concordant": kt[1],
        "discordant": kt[2],
        "live_order": [m for _, m in sorted(zip(la, models, strict=True), reverse=True)],
        "local_order": [m for _, m in sorted(zip(ca, models, strict=True), reverse=True)],
        "mean_abs_diff_pp": 100
        * statistics.mean(abs(x - y) for x, y in zip(la, ca, strict=True))
        / len(ids),
    }
    r = summary["ranking"]
    out.append("## Ranking agreement\n")
    out.append(
        f"- Pearson r (accuracy) = {r['pearson']:.3f}; Spearman ρ = {r['spearman']:.3f}; "
        f"Kendall τ = {r['kendall']:.3f} ({r['concordant']} concordant, {r['discordant']} discordant pairs)."
    )
    out.append(f"- Mean absolute accuracy difference: {r['mean_abs_diff_pp']:.1f} pp.")
    out.append(f"- Live order: {' > '.join(r['live_order'])}")
    out.append(f"- Local order: {' > '.join(r['local_order'])}\n")

    out.append("## Table 2. Correct answers per family (live / local)\n")
    fams = sorted(FAMILIES)
    rows = []
    for m in models:
        rows.append(
            [f"`{m}`"]
            + [
                f"{sum(ok('live', m, i) for i in ids if fam[i] == fa)} / "
                f"{sum(ok('local', m, i) for i in ids if fam[i] == fa)}"
                for fa in fams
            ]
        )
    tot = []
    summary["family"] = {}
    for fa in fams:
        T = [i for i in ids if fam[i] == fa]
        lt = sum(ok("live", m, i) for m in models for i in T)
        ct = sum(ok("local", m, i) for m in models for i in T)
        n = len(T) * len(models)
        summary["family"][fa] = {"tasks": len(T), "live": lt, "local": ct, "n": n}
        tot.append(f"{pct(lt, n)} / {pct(ct, n)}")
    rows.append(["**All (% of attempts)**"] + tot)
    out.append(
        table(["Model"] + [f"{fa} ({sum(fam[i] == fa for i in ids)})" for fa in fams], rows) + "\n"
    )

    out.append("## Task-level agreement\n")
    for ms, label in ((models, "all models"), (clean, "healthy live search only")):
        a = [sum(ok("live", m, i) for m in ms) for i in ids]
        b = [sum(ok("local", m, i) for m in ms) for i in ids]
        out.append(
            f"- {label}: Pearson r of per-task solve counts = {pearson(a, b):.3f}; same count on "
            f"{sum(x == y for x, y in zip(a, b, strict=True))}/{len(ids)} tasks, within ±1 on "
            f"{sum(abs(x - y) <= 1 for x, y in zip(a, b, strict=True))}/{len(ids)}; unsolved by all: live "
            f"{sum(x == 0 for x in a)}, local {sum(x == 0 for x in b)}; solved by all: live "
            f"{sum(x == len(ms) for x in a)}, local {sum(x == len(ms) for x in b)}."
        )
    net = {
        i: (
            sum(ok("live", m, i) and not ok("local", m, i) for m in models),
            sum(ok("local", m, i) and not ok("live", m, i) for m in models),
        )
        for i in ids
    }
    stat = sum(abs(x - y) for x, y in net.values())
    rng = random.Random(args.seed)
    N, hits = 20000, 0
    for _ in range(N):
        s = 0
        for x, y in net.values():
            n = x + y
            if n:
                k = sum(rng.random() < 0.5 for _ in range(n))
                s += abs(2 * k - n)
        hits += s >= stat
    summary["flip_consistency"] = {
        "statistic": stat,
        "perm_p": hits / N,
        "discordant_pairs": sum(x + y for x, y in net.values()),
    }
    out.append(
        f"- Flip consistency: Σ|live-only − local-only| over tasks = {stat} "
        f"({summary['flip_consistency']['discordant_pairs']} discordant pairs); sign-permutation p = {hits / N:.3f}."
    )
    big = sorted(
        ((i, x, y) for i, (x, y) in net.items() if abs(x - y) >= 3), key=lambda t: -abs(t[1] - t[2])
    )
    for i, x, y in big:
        out.append(
            f"  - `{i}` ({fam[i]}): live only {x}, local only {y} — {tasks[i]['prompt'][:100]}…"
        )
    out.append("")

    out.append("## Table 3. Behaviour and environment health\n")
    rows = []
    summary["behaviour"] = {}
    for m in models:
        for e in ENVS:
            f = list(F[(e, m)].values())
            s = lambda k, f=f: sum(x.get(k, 0) for x in f)  # noqa: E731
            resp = s("ws_resp")
            rec = {
                "max_steps": sum(x["finish"] == "max_steps" for x in f),
                "mean_steps": statistics.mean(x["steps"] for x in f),
                "mean_tokens": statistics.mean(x["tokens"] for x in f),
                "mean_dur": statistics.mean(x["dur"] for x in f),
                "ws_resp": resp,
                "ws_fail": s("ws_fail"),
                "ws_empty": s("ws_empty"),
                "ws_judged": s("ws_relevant") + s("ws_irrelevant"),
                "ws_irrelevant": s("ws_irrelevant"),
                "wikipedia_calls": s("call_wikipedia_search"),
                "fetch_calls": s("call_visit_webpage"),
                "fetch_err": s("fetch_err"),
                "structured_calls": sum(s("call_" + t) for t in STRUCTURED),
            }
            summary["behaviour"][f"{e}/{m}"] = rec
            rows.append(
                [
                    f"`{m}`",
                    e,
                    pct(sum(x["ok"] for x in f), len(f)),
                    pct(rec["max_steps"], len(f), 0),
                    f"{rec['mean_steps']:.1f}",
                    f"{rec['mean_tokens'] / 1000:.0f}",
                    f"{rec['mean_dur']:.0f}",
                    resp,
                    pct(rec["ws_fail"], resp, 0),
                    pct(rec["ws_empty"], resp, 0),
                    f"{pct(rec['ws_irrelevant'], rec['ws_judged'], 0)} ({rec['ws_judged']})",
                    rec["wikipedia_calls"],
                    f"{rec['structured_calls'] / len(f):.1f}",
                    f"{rec['fetch_err']}/{rec['fetch_calls']}",
                ]
            )
    out.append(
        table(
            [
                "Model",
                "Env",
                "Acc %",
                "Max-steps %",
                "Steps",
                "Tokens (k)",
                "Time (s)",
                "web_search resp.",
                "Failed %",
                "Empty %",
                "Irrelevant % (judged)",
                "wikipedia calls",
                "Structured calls/att.",
                "Fetch errors/calls",
            ],
            rows,
        )
        + "\n"
    )

    out.append("## Broken-search attempts (live)\n")
    rows = []
    summary["broken_search"] = {}
    for m in models:
        L, C = F[("live", m)], F[("local", m)]
        hit = [i for i in ids if L[i]["broken_search"]]
        rest = [i for i in ids if i not in hit]
        if not hit:
            continue
        b = sum(L[i]["ok"] and not C[i]["ok"] for i in hit)
        c = sum(C[i]["ok"] and not L[i]["ok"] for i in hit)
        rec = {
            "n": len(hit),
            "live_ok": sum(L[i]["ok"] for i in hit),
            "local_ok": sum(C[i]["ok"] for i in hit),
            "rest_n": len(rest),
            "rest_live_ok": sum(L[i]["ok"] for i in rest),
            "rest_local_ok": sum(C[i]["ok"] for i in rest),
            "mcnemar_p": mcnemar(b, c),
            "live_max_steps": sum(L[i]["finish"] == "max_steps" for i in hit),
            "local_max_steps": sum(C[i]["finish"] == "max_steps" for i in hit),
            "live_mean_dur": statistics.mean(L[i]["dur"] for i in hit),
            "local_mean_dur": statistics.mean(C[i]["dur"] for i in hit),
        }
        summary["broken_search"][m] = rec
        rows.append(
            [
                f"`{m}`",
                len(hit),
                f"{rec['live_ok']} ({pct(rec['live_ok'], len(hit), 0)}%)",
                f"{rec['local_ok']} ({pct(rec['local_ok'], len(hit), 0)}%)",
                f"{rec['mcnemar_p']:.3f}",
                f"{rec['live_max_steps']} / {rec['local_max_steps']}",
                f"{rec['live_mean_dur']:.0f} / {rec['local_mean_dur']:.0f}",
                f"{rec['rest_live_ok']}/{len(rest)} vs {rec['rest_local_ok']}/{len(rest)}",
            ]
        )
    if rows:
        out.append(
            table(
                [
                    "Model",
                    "Attempts",
                    "Live correct",
                    "Local correct (same tasks)",
                    "McNemar p",
                    "Max-steps live / local",
                    "Time live / local (s)",
                    "Other attempts live vs local",
                ],
                rows,
            )
            + "\n"
        )
    else:
        out.append("None.\n")

    out.append("## Irrelevant-search attempts (live)\n")
    rows = []
    summary["irrelevant_search"] = {}
    for m in models:
        L, C = F[("live", m)], F[("local", m)]
        hit = [i for i in ids if L[i]["irrelevant_search"]]
        if not hit:
            continue
        b = sum(L[i]["ok"] and not C[i]["ok"] for i in hit)
        c = sum(C[i]["ok"] and not L[i]["ok"] for i in hit)
        rec = {
            "n": len(hit),
            "live_ok": sum(L[i]["ok"] for i in hit),
            "local_ok": sum(C[i]["ok"] for i in hit),
            "mcnemar_p": mcnemar(b, c),
            "live_max_steps": sum(L[i]["finish"] == "max_steps" for i in hit),
            "local_max_steps": sum(C[i]["finish"] == "max_steps" for i in hit),
            "live_ws_calls": sum(L[i]["call_web_search"] for i in hit),
            "local_ws_calls": sum(C[i]["call_web_search"] for i in hit),
        }
        summary["irrelevant_search"][m] = rec
        rows.append(
            [
                f"`{m}`",
                len(hit),
                f"{rec['live_ok']} / {rec['local_ok']}",
                f"{rec['mcnemar_p']:.3f}",
                f"{rec['live_max_steps']} / {rec['local_max_steps']}",
                f"{rec['live_ws_calls']} / {rec['local_ws_calls']}",
            ]
        )
    out.append(
        (
            table(
                [
                    "Model",
                    "Attempts",
                    "Correct live / local",
                    "McNemar p",
                    "Max-steps live / local",
                    "web_search calls live / local",
                ],
                rows,
            )
            if rows
            else "None."
        )
        + "\n"
    )

    out.append("## Model-side failure signatures\n")
    rows, summary["signatures"] = [], {}
    sig_keys = ("max_steps_pct", "step_error_pct", "repeated_pct", "harness_errors")
    for m in models:
        for e in ENVS:
            f = list(F[(e, m)].values())
            logged = sum(x["n_steps_logged"] for x in f)
            rec = {
                "max_steps_pct": 100 * sum(x["finish"] == "max_steps" for x in f) / len(f),
                "step_error_pct": 100 * sum(x["step_errors"] for x in f) / logged
                if logged
                else 0.0,
                "repeated_pct": 100 * sum(x["repeated_steps"] for x in f) / logged
                if logged
                else 0.0,
                "harness_errors": sum(x["finish"] == "error" for x in f),
            }
            summary["signatures"][f"{e}/{m}"] = rec
        lv, lc = summary["signatures"][f"live/{m}"], summary["signatures"][f"local/{m}"]
        rows.append(
            [f"`{m}`"]
            + [
                f"{lv[k]:.0f} / {lc[k]:.0f}" if k != "harness_errors" else f"{lv[k]} / {lc[k]}"
                for k in sig_keys
            ]
        )
    out.append(
        table(
            [
                "Model",
                "Max-steps % (live / local)",
                "Steps with code error %",
                "Repeated-action steps %",
                "Harness errors",
            ],
            rows,
        )
        + "\n"
    )
    summary["signature_agreement"] = {}
    for k in sig_keys[:3]:
        a = [summary["signatures"][f"live/{m}"][k] for m in models]
        b = [summary["signatures"][f"local/{m}"][k] for m in models]
        summary["signature_agreement"][k] = {
            "pearson": pearson(a, b),
            "spearman": pearson(ranks(a), ranks(b)),
        }
        out.append(
            f"- {k}: Pearson r = {pearson(a, b):.3f}, Spearman ρ = {pearson(ranks(a), ranks(b)):.3f}"
        )
    out.append("")

    out.append("## Tool mix (all models)\n")
    rows = []
    summary["tool_mix"] = {}
    for e in ENVS:
        tot = {
            t: sum(x.get("call_" + t, 0) for m in models for x in F[(e, m)].values())
            for t in TOOLS[:8]
        }
        s = sum(tot.values())
        summary["tool_mix"][e] = tot
        rows.append([e] + [f"{tot[t]} ({pct(tot[t], s, 0)}%)" for t in TOOLS[:8]] + [s])
    out.append(table(["Env"] + [f"`{t}`" for t in TOOLS[:8]] + ["Total"], rows) + "\n")
    for e in ENVS:
        codes = Counter()
        for m in models:
            for x in F[(e, m)].values():
                for k, v in x.items():
                    if k.startswith("fetch_") and k[6:].isdigit():
                        codes[k[6:]] += v
        out.append(
            f"- `visit_webpage` HTTP errors, {e}: "
            + ", ".join(f"{k}: {v}" for k, v in sorted(codes.items()))
        )
    out.append("")

    out.append("## Cost\n")
    summary["cost"] = {}
    for e in ENVS:
        f = [x for m in models for x in F[(e, m)].values()]
        rec = {
            "attempts": len(f),
            "mean_dur": statistics.mean(x["dur"] for x in f),
            "total_hours": sum(x["dur"] for x in f) / 3600,
            "mean_tokens": statistics.mean(x["tokens"] for x in f),
        }
        summary["cost"][e] = rec
        out.append(
            f"- {e}: {rec['attempts']} attempts, mean {rec['mean_dur']:.0f} s and "
            f"{rec['mean_tokens'] / 1000:.0f}k tokens per attempt, {rec['total_hours']:.1f} h in total."
        )
    out.append("")

    report.write_text("\n".join(out), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {report} and {summary_path}")


if __name__ == "__main__":
    main()
