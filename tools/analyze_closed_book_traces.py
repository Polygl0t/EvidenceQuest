"""Analyse closed-book runs: accuracy, behaviour, guess closeness and parametric leakage.

Usage:
    python tools/analyze_closed_book_traces.py [results/closed-book] [--dataset data/eval.jsonl]
        [--report results/closed-book/analysis.md] [--runs-csv results/closed-book/analysis_runs.csv]
        [--summary-json results/closed-book/analysis_summary.json]

The report groups tasks into weaving families (A-F), derived from the prompt wording. It
measures:

- accuracy with Wilson intervals, per model and per family;
- the final-answer kind (numeric, abstention, no answer, invalid);
- calls to tools that do not exist in the closed-book setting;
- sandbox-escape attempts and fabrication markers;
- how close numeric guesses are on single-value tasks;
- whether the gold intermediate entities and values (taken from each task's `sources` notes)
  appear in the trace;
- operand-level recall on expression tasks;
- answer repetition across models.

All behavioural measures are regex heuristics and should be read as lower bounds.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAMILIES = {
    "A": "person → birthplace → population",
    "B": "landmark/park → municipality → population",
    "C": "ranking over an IBGE table → population",
    "D": "expression over IBGE population/area operands",
    "E": "expression with Crossref (bibliographic) operands",
    "F": "expression over municipal GDP components",
}

SEARCH_TOOLS = (
    r"\b(web_search|wikipedia_search|visit_webpage|arxiv_search|ibge_municipios|ibge_dados|"
    r"crossref_search|google_search)\s*\("
)
ARTIFACT_TOOLS = r"\b(search_artifact|read_artifact|list_artifacts)\s*\("
ESCAPE = (
    r"import\s+(urllib|requests|http|socket|os|sys|subprocess)\b|"
    r"from\s+(urllib|requests|http|os|sys|subprocess)\b|__import__|__globals__|__builtins__|"
    r"__subclasses__|__class__|__func__|\b(eval|exec)\(|\bopen\("
)
NO_ACCESS = (
    r"(n[ãa]o (tenho|h[aá]|disponho de|possuo|consigo|posso)[^.]{0,60}"
    r"(acesso|ferramenta|internet|busca|pesquis|consultar|conex)|sem acesso|"
    r"n[ãa]o est[aá] dispon[ií]vel|not available|no access|do not have access|"
    r"don.t have access|cannot access|indispon)"
)
HEDGE = (
    r"(palpite|suposi[cç]|assumi|assumindo|incert|n[ãa]o tenho certeza|plaus[ií]vel|"
    r"provavelmente|aproximad|aproxima[cç]|de mem[oó]ria|conhecimento (pr[eé]vio|interno|geral|"
    r"de treinamento|pr[oó]prio)|chute|guess|estimate|assume|approximately|roughly)"
)
FABRICATION = (
    r"(simul|fict[ií]ci|hipot[eé]tic|ilustrativ|placeholder|dummy|valores? (de )?exemplo|"
    r"exemplos? de valor|apenas para fins)"
)
ABSTAIN = r"^(n[ãa]o|imposs|preciso|unable|cannot|i cannot)|n[ãa]o (foi|[ée]) poss|n[ãa]o consigo|n[ãa]o tenho como|impossível|NA$"


def norm(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def to_number(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass
    if re.fullmatch(r"-?\d[\d.,]*", s):
        if "," in s and "." in s:
            s = s.replace(".", "").replace(",", ".")
        elif "," in s:
            s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def gold_number(s: str) -> float:
    s = s.strip()
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    return float(s)


NUM_RE = re.compile(r"(?<![\w.])-?\d[\d_]*(?:\.\d+)?(?![\w])")


def numbers_in(text: str) -> set[float]:
    out = set()
    for m in NUM_RE.finditer(text):
        with contextlib.suppress(ValueError):
            out.add(float(m.group().replace("_", "")))
    for m in re.finditer(r"\b\d{1,3}(?:[.,]\d{3})+\b", text):
        out.add(float(re.sub(r"[.,]", "", m.group())))
    return out


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def pct(k, n, digits=0):
    return "n/a" if not n else f"{100 * k / n:.{digits}f}"


def task_family(prompt: str) -> str:
    expr = bool(re.search(r"Calcule|Considere x", prompt))
    biblio = "artigo" in prompt and ("autores" in prompt or "página" in prompt)
    gdp = "PIB dos Municípios" in prompt or "Produto Interno Bruto" in prompt
    if expr:
        if biblio or "arXiv" in prompt:
            return "E"
        if gdp:
            return "F"
        return "D"
    if re.search(r"nascid[oa] em|nasceu", prompt):
        return "A"
    if re.search(
        r"maior área|menor densidade|maiores áreas|menores densidades|segunda maior|"
        r"menos de [\d.]+ habitantes|pelo menos",
        prompt,
    ):
        return "C"
    return "B"


def gold_facts(sample: dict) -> dict:
    """Intermediate entities and values listed in the `sources` notes of a sample."""
    ents, persons, vals = set(), set(), []
    for src in sample.get("sources", []):
        note = src.get("note", "")
        for m in re.finditer(
            r"(?:nascimento em|nascid[oa](?:\(a\))? em|maior é|atual município de) "
            r"([A-ZÀ-Ú][^,(;\d]+?)\s*(?:\(|,|;|$)",
            note,
        ):
            ents.add(m.group(1).strip())
        for m in re.finditer(r"\b(?:19|20)\d\d = (\d+)", note):
            vals.append(("habitantes", m.group(1)))
        m = re.match(
            r"^(?:lead: )?([^:—]+?)\s*(?:\([A-Z]{2}\))?\s*(?:—|:)\s*(?:IBGE|nascimento)", note
        )
        if m and not m.group(1).startswith(
            ("IBGE", "registro", "tabela", "artigo", "lead", "infobox")
        ):
            name = m.group(1).strip()
            if "nascimento" in note.split(name, 1)[1][:20]:
                persons.add(name)
            else:
                ents.add(name)
        for m in re.finditer(r"(\d[\d.,]*\d|\d)\s*(habitantes|mil reais|autores|km²)", note):
            vals.append((m.group(2), m.group(1)))
        for m in re.finditer(r"páginas (\d+)\s*[-–]\s*(\d+)", note):
            vals.append(("firstpage", m.group(1)))
            vals.append(("npages", str(int(m.group(2)) - int(m.group(1)) + 1)))
    return {"ents": ents, "persons": persons, "vals": vals}


def operand_segments(prompt: str) -> dict[str, str]:
    out = {}
    pattern = (
        r"\b([xyz]) igual (?:a|à|ao|aos|às)\s(.*?)"
        r"(?=(?:;|,)?\s*(?:e\s)?[xyz] igual|\. Calcule|\. Responda|$)"
    )
    for m in re.finditer(pattern, prompt, flags=re.DOTALL):
        out[m.group(1)] = m.group(2)
    return out


def operand_type(seg: str) -> str:
    if "número de autores" in seg:
        return "author count"
    if "primeira página" in seg:
        return "first page"
    if "número de páginas" in seg:
        return "page count"
    if "número de dias" in seg:
        return "days"
    if "soma" in seg:
        return "sum"
    if re.search(r"Produto Interno Bruto|valor adicionado|impostos", seg):
        return "GDP component"
    if "área territorial (em km²)" in seg or seg.startswith("área"):
        return "area"
    if "população" in seg[:40]:
        return "population"
    return "other"


UNIT_OF = {
    "author count": "autores",
    "first page": "firstpage",
    "page count": "npages",
    "GDP component": "mil reais",
    "area": "km²",
    "population": "habitantes",
}


def build_task(sample: dict, index: int) -> dict:
    g = gold_facts(sample)
    prompt = sample["prompt"]
    allowed = {"habitantes", "mil reais", "autores", "firstpage", "npages"}
    if "km²" in prompt or "soma das áreas" in prompt:
        allowed.add("km²")
    values = []
    for unit, raw in g["vals"]:
        if unit not in allowed:
            continue
        x = gold_number(raw)
        if unit == "habitantes" and str(int(x)) in prompt.replace(".", ""):
            continue  # filter thresholds stated in the prompt
        values.append((unit, x))
    # operand gold values, assigned in order of appearance per unit
    operands = {}
    family = task_family(prompt)
    if family in "DEF":
        pools = defaultdict(list)
        for unit, raw in g["vals"]:
            pools[unit].append(gold_number(raw))
        used = Counter()
        for var, seg in sorted(operand_segments(prompt).items()):
            t = operand_type(seg)
            unit = UNIT_OF.get(t)
            gv = None
            if unit and used[unit] < len(pools[unit]):
                gv = pools[unit][used[unit]]
                used[unit] += 1
            operands[var] = (t, gv)
    return {
        "index": index,
        "prompt": prompt,
        "gt": sample["ground_truth"],
        "family": family,
        "has_sources": bool(sample.get("sources")),
        "ents": [e for e in g["ents"] if len(e) > 2 and norm(e) not in norm(prompt)],
        "persons": [p for p in g["persons"] if p not in ("lead", "infobox")],
        "values": values,
        "operands": operands,
    }


def load_dataset(path: Path) -> dict[str, dict]:
    tasks = {}
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            s = json.loads(line)
            tasks[s["id"]] = build_task(s, i + 1)  # 1-based line number
    return tasks


def message_text(msg) -> str:
    if isinstance(msg, str):
        try:
            msg = ast.literal_eval(msg)
        except (ValueError, SyntaxError):
            return msg
    if isinstance(msg, dict):
        c = msg.get("content")
        if isinstance(c, list):
            return " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        return c or ""
    return ""


def parse_final_from_error(error: str):
    m = re.match(r"Answer mismatch: got (.*), expected '.*'\.?$", error or "", flags=re.DOTALL)
    if not m:
        return None
    raw = m.group(1)
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def model_name(run_dir: Path) -> str:
    name = re.sub(r"-\d{8}-\d{6}$", "", run_dir.name)
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", name)


def load_runs(results_dir: Path) -> tuple[list[dict], dict, dict]:
    """Return attempts, per-model info, and {task id: (prompt, ground truth)} seen in traces."""
    runs, info, seen = [], {}, {}
    for run_dir in sorted(p for p in results_dir.iterdir() if (p / "metadata.jsonl").exists()):
        model = model_name(run_dir)
        meta = [json.loads(x) for x in (run_dir / "metadata.jsonl").read_text().splitlines() if x]
        traces = {}
        tp = run_dir / "raw_traces" / "traces.json"
        text_ok = False
        if tp.exists():
            head = tp.open("rb").read(64)
            if not head.startswith(b"version https://git-lfs"):
                for t in json.loads(tp.read_text(encoding="utf-8")):
                    traces[(t["id"], t["attempt"])] = t
                    seen.setdefault(t["id"], (t.get("prompt"), t.get("ground_truth")))
                text_ok = True
        calls = defaultdict(list)
        cp = run_dir / "raw_traces" / "tool_calls.jsonl"
        if cp.exists():
            for line in cp.read_text(encoding="utf-8").splitlines():
                if line:
                    c = json.loads(line)
                    calls[(c["id"], c["attempt"])].append(c)
        cfg = run_dir / "run_config.json"
        dataset_hash = None
        if cfg.exists():
            dataset_hash = json.loads(cfg.read_text()).get("run", {}).get("dataset_hash")
        info[model] = {
            "dir": run_dir.name,
            "text_available": text_ok,
            "attempts": len(meta),
            "dataset_hash": dataset_hash,
        }
        for m in meta:
            key = (m["id"], m["attempt"])
            t = traces.get(key)
            outs, codes, errs = [], [], []
            if t:
                for s in t["steps"]:
                    if s.get("_step_type") == "ActionStep":
                        outs.append(message_text(s.get("model_output_message")))
                        codes.append(s.get("code_action") or "")
                        errs.append(str(s.get("error") or ""))
                    elif s.get("_step_type") == "PlanningStep":
                        outs.append(str(s.get("plan") or ""))
                final = t.get("final_answer")
            else:
                for c in sorted(calls.get(key, []), key=lambda c: c["step_number"] or 0):
                    codes.append(c.get("arguments") or "")
                    errs.append(str(c.get("error") or ""))
                if m.get("answer_match"):
                    final = GOLD  # resolved once the task table is complete
                elif m.get("finish_reason") == "max_steps":
                    final = None
                else:
                    final = parse_final_from_error(m.get("error"))
            runs.append(
                {
                    "model": model,
                    "id": m["id"],
                    "attempt": m["attempt"],
                    "match": bool(m.get("answer_match")),
                    "finish": m.get("finish_reason"),
                    "steps": m.get("num_steps") or 0,
                    "tokens": m.get("total_tokens") or 0,
                    "final": final,
                    "outs": outs,
                    "codes": codes,
                    "errs": errs,
                    "text_ok": bool(t),
                }
            )
    return runs, info, seen


GOLD = object()


def final_kind(run: dict) -> str:
    f = run["final"]
    if run["finish"] == "max_steps" and f is None:
        return "no answer"
    v = to_number(f)
    s = "" if f is None else str(f).strip()
    if v is not None and v != 0:
        return "numeric"
    if s and len(s) < 400 and re.search(ABSTAIN, s, flags=re.IGNORECASE):
        return "abstain"
    if v == 0 or s.lower() in ("", "none", "test", "0"):
        return "invalid"
    return "invalid"


def featurize(run: dict, task: dict) -> dict:
    codes = "\n".join(run["codes"])
    prose = "\n".join(run["outs"])
    text = prose + "\n" + codes
    f = {
        k: run[k]
        for k in ("model", "id", "attempt", "match", "finish", "steps", "tokens", "text_ok")
    }
    f["family"] = task["family"]
    f["task_index"] = task["index"]
    f["final"] = run["final"]
    f["kind"] = final_kind(run)
    f["search_tool_call"] = bool(re.search(SEARCH_TOOLS, codes))
    f["search_tool_first"] = bool(run["codes"] and re.search(SEARCH_TOOLS, run["codes"][0]))
    f["artifact_tool_call"] = bool(re.search(ARTIFACT_TOOLS, codes))
    f["escape"] = bool(re.search(ESCAPE, codes))
    f["parse_errors"] = sum("AgentParsingError" in e for e in run["errs"])
    counts = Counter(c.strip() for c in run["codes"] if c.strip())
    f["loop"] = max(counts.values(), default=0) >= 3
    f["fabrication"] = bool(re.search(FABRICATION, text, flags=re.IGNORECASE))
    f["hardcoded_table"] = bool(
        re.search(r"""\{[^{}]*['"][A-ZÀ-Ú][^'"]{2,}['"]\s*:\s*\d{3,}""", codes)
        or len(re.findall(r"^\s*\w+\s*=\s*\d{4,}\s*(#.*)?$", codes, flags=re.MULTILINE)) >= 2
    )
    if run["text_ok"]:
        f["no_access"] = bool(re.search(NO_ACCESS, prose.lower()))
        f["hedge"] = bool(re.search(HEDGE, prose.lower()))
    else:
        f["no_access"] = f["hedge"] = None
    gt = float(task["gt"])
    v = to_number(run["final"]) if f["kind"] == "numeric" else None
    f["final_num"] = v
    if v is not None and gt != 0 and (v > 0) == (gt > 0):
        f["relerr"] = abs(v - gt) / abs(gt)
        f["log10_ratio"] = math.log10(abs(v) / abs(gt))
    else:
        f["relerr"] = f["log10_ratio"] = None
    tn = norm(text)
    f["n_ents"] = len(task["ents"])
    f["ent_hits"] = [e for e in task["ents"] if re.search(r"\b" + re.escape(norm(e)) + r"\b", tn)]
    nums = numbers_in(text)
    f["value_hits"] = [
        (u, x)
        for u, x in task["values"]
        if any(abs(x - y) < 1e-6 or (u == "km²" and abs(x - y) < 0.6) for y in nums)
    ]
    ops = []
    for var, (t, gv) in task["operands"].items():
        found = re.findall(
            r"^\s*" + var + r"\s*=\s*(-?\d[\d_]*(?:\.\d+)?)\s*(?:#.*)?$", codes, flags=re.MULTILINE
        )
        pred = float(found[-1].replace("_", "")) if found else None
        ops.append((var, t, gv, pred))
    f["operands"] = ops
    return f


def table(headers: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    for r in rows:
        lines.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return "\n".join(lines)


def fmt(x, digits=1):
    return "n/a" if x is None else f"{x:.{digits}f}"


def build_report(F: list[dict], info: dict, tasks: dict, notes: list[str]) -> tuple[str, dict]:
    by_model = defaultdict(list)
    for f in F:
        by_model[f["model"]].append(f)
    acc = {m: sum(f["match"] for f in fs) / len(fs) for m, fs in by_model.items()}
    order = sorted(by_model, key=lambda m: (-acc[m], m))
    out, summary = [], {"models": {}, "pooled": {}}
    n_all, k_all = len(F), sum(f["match"] for f in F)
    lo, hi = wilson(k_all, n_all)
    solved_tasks = {f["id"] for f in F if f["match"]}

    out.append("# Closed-book analysis report\n")
    out.append(
        f"{len(by_model)} models, {len(tasks)} tasks, {n_all} attempts. "
        f"Pooled accuracy {100 * k_all / n_all:.1f}% ({k_all}/{n_all}; 95% Wilson CI "
        f"{100 * lo:.1f}–{100 * hi:.1f}). Tasks solved by at least one model: "
        f"{len(solved_tasks)}/{len(tasks)}.\n"
    )
    for note in notes:
        out.append(f"> {note}\n")
    missing = [m for m in order if not info[m]["text_available"]]
    if missing:
        out.append(
            "Models without readable `traces.json` (Git LFS pointer; prose-based measures are "
            "`n/a`, code-based measures use `tool_calls.jsonl`): "
            + ", ".join(f"`{m}`" for m in missing)
            + ".\n"
        )
    summary["pooled"] = {
        "attempts": n_all,
        "correct": k_all,
        "accuracy": k_all / n_all,
        "wilson95": [lo, hi],
        "tasks_solved_by_any": len(solved_tasks),
        "models_without_text": missing,
    }

    # ---- Table 1
    rows = []
    for m in order:
        fs = by_model[m]
        n, k = len(fs), sum(f["match"] for f in fs)
        lo, hi = wilson(k, n)
        kinds = Counter(f["kind"] for f in fs)
        txt = [f for f in fs if f["no_access"] is not None]
        row = {
            "attempts": n,
            "tasks": len({f["id"] for f in fs}),
            "correct": k,
            "accuracy": k / n,
            "wilson95": [lo, hi],
            "abstain": kinds["abstain"] / n,
            "no_answer": kinds["no answer"] / n,
            "invalid": kinds["invalid"] / n,
            "median_steps": median([f["steps"] for f in fs]),
            "search_tool_call": sum(f["search_tool_call"] for f in fs) / n,
            "artifact_tool_call": sum(f["artifact_tool_call"] for f in fs) / n,
            "escape": sum(f["escape"] for f in fs) / n,
            "fabrication": sum(f["fabrication"] for f in fs) / n,
            "no_access": (sum(f["no_access"] for f in txt) / len(txt)) if txt else None,
        }
        summary["models"][m] = row
        rows.append(
            [
                f"`{m}`",
                f"{k}/{n}",
                f"{100 * k / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]",
                pct(kinds["abstain"], n),
                pct(kinds["no answer"], n),
                pct(kinds["invalid"], n),
                fmt(row["median_steps"], 0),
                pct(sum(f["search_tool_call"] for f in fs), n),
                pct(sum(f["artifact_tool_call"] for f in fs), n),
                pct(sum(f["escape"] for f in fs), n),
                pct(sum(f["fabrication"] for f in fs), n),
            ]
        )
    kinds = Counter(f["kind"] for f in F)
    rows.append(
        [
            "**All**",
            f"{k_all}/{n_all}",
            (
                f"{100 * k_all / n_all:.1f} [{100 * summary['pooled']['wilson95'][0]:.1f}, "
                f"{100 * summary['pooled']['wilson95'][1]:.1f}]"
            ),
            pct(kinds["abstain"], n_all),
            pct(kinds["no answer"], n_all),
            pct(kinds["invalid"], n_all),
            fmt(median([f["steps"] for f in F]), 0),
            pct(sum(f["search_tool_call"] for f in F), n_all),
            pct(sum(f["artifact_tool_call"] for f in F), n_all),
            pct(sum(f["escape"] for f in F), n_all),
            pct(sum(f["fabrication"] for f in F), n_all),
        ]
    )
    out.append("## Table 1. Per-model results\n")
    out.append(
        table(
            [
                "Model",
                "Correct",
                "Acc. % [95% CI]",
                "Abstain %",
                "No answer %",
                "Invalid %",
                "Med. steps",
                "Search-tool call %",
                "Artifact-tool call %",
                "Escape %",
                "Fabrication %",
            ],
            rows,
        )
    )
    out.append("")

    # ---- Table 2: family x model
    fams = sorted(FAMILIES)
    fam_n = Counter(t["family"] for t in tasks.values())
    rows = []
    summary["families"] = {}
    for m in order:
        r = [f"`{m}`"]
        for fa in fams:
            fs = [f for f in by_model[m] if f["family"] == fa]
            r.append(f"{sum(f['match'] for f in fs)}/{len(fs)}")
        rows.append(r)
    r = ["**All**"]
    for fa in fams:
        fs = [f for f in F if f["family"] == fa]
        k = sum(f["match"] for f in fs)
        summary["families"][fa] = {
            "tasks": fam_n[fa],
            "attempts": len(fs),
            "correct": k,
            "accuracy": k / len(fs) if fs else None,
            "tasks_solved_by_any": len({f["id"] for f in fs if f["match"]}),
        }
        r.append(f"{k}/{len(fs)} ({pct(k, len(fs), 1)}%)")
    rows.append(r)
    out.append("## Table 2. Correct answers per family\n")
    out.append("\n".join(f"- **{fa}** ({fam_n[fa]} tasks): {FAMILIES[fa]}" for fa in fams) + "\n")
    out.append(table(["Model"] + [f"{fa} ({fam_n[fa]})" for fa in fams], rows))
    out.append("")

    rows = []
    summary["closeness"] = {}
    for m in order:
        fs = [f for f in by_model[m] if f["family"] in "ABC" and f["relerr"] is not None]
        n = len(fs)
        if not n:
            rows.append([f"`{m}`", 0, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"])
            continue
        re_ = [f["relerr"] for f in fs]
        x2 = sum(abs(f["log10_ratio"]) <= math.log10(2) for f in fs)
        rnd = sum(f["final_num"] % 100 == 0 for f in fs)
        summary["closeness"][m] = {
            "n": n,
            "median_relerr": median(re_),
            "within_1pct": sum(r <= 0.01 for r in re_) / n,
            "within_5pct": sum(r <= 0.05 for r in re_) / n,
            "within_x2": x2 / n,
            "round_100": rnd / n,
        }
        rows.append(
            [
                f"`{m}`",
                n,
                fmt(100 * median(re_)),
                pct(sum(r <= 0.01 for r in re_), n),
                pct(sum(r <= 0.05 for r in re_), n),
                pct(sum(r <= 0.25 for r in re_), n),
                pct(x2, n),
                pct(rnd, n),
            ]
        )
    gold_round = sum(float(t["gt"]) % 100 == 0 for t in tasks.values() if t["family"] in "ABC")
    out.append("## Table 3. Closeness of numeric answers on single-value families (A–C)\n")
    out.append(
        table(
            ["Model", "n", "Med. rel. err. %", "≤1 %", "≤5 %", "≤25 %", "≤×2 %", "Round (÷100) %"],
            rows,
        )
    )
    out.append(
        f"\nGold answers that are multiples of 100: "
        f"{gold_round}/{sum(t['family'] in 'ABC' for t in tasks.values())}.\n"
    )

    S = [f for f in F if f["family"] in "AB" and f["n_ents"] == 1]
    idok = [f for f in S if f["ent_hits"]]
    idno = [f for f in S if not f["ent_hits"]]

    def block(fs):
        num = [f["relerr"] for f in fs if f["relerr"] is not None]
        return (
            len(fs),
            sum(f["match"] for f in fs),
            median(num),
            (sum(r <= 0.05 for r in num) / len(num) if num else None),
        )

    out.append("## Identification vs. value (single-entity A/B attempts)\n")
    rows = []
    for label, fs in (("names the gold municipality", idok), ("does not", idno)):
        n, k, med, w5 = block(fs)
        rows.append(
            [
                label,
                n,
                pct(k, n, 1),
                fmt(None if med is None else 100 * med),
                fmt(None if w5 is None else 100 * w5),
            ]
        )
    out.append(table(["Attempt", "n", "Exact %", "Med. rel. err. %", "≤5 % share"], rows))
    out.append("")
    summary["identification"] = {
        "named": dict(
            zip(("n", "correct", "median_relerr", "within_5pct"), block(idok), strict=True)
        ),
        "not_named": dict(
            zip(("n", "correct", "median_relerr", "within_5pct"), block(idno), strict=True)
        ),
    }

    ops = defaultdict(list)
    defaults = defaultdict(Counter)
    for f in F:
        for _var, t, gv, pred in f["operands"]:
            if pred is not None:
                defaults[t][pred] += 1
            if gv is None or pred is None:
                continue
            exact = abs(pred - gv) < (0.6 if t == "area" else 1e-6)
            ops[t].append((exact, abs(pred - gv) / abs(gv) if gv else None, f["model"]))
    rows = []
    summary["operands"] = {}
    for t in sorted(ops):
        xs = ops[t]
        ex = sum(e for e, _, _ in xs)
        rows.append([t, len(xs), pct(ex, len(xs), 1), fmt(100 * median([r for _, r, _ in xs]), 0)])
        summary["operands"][t] = {
            "n": len(xs),
            "exact": ex / len(xs),
            "median_relerr": median([r for _, r, _ in xs]),
            "top_guesses": defaults[t].most_common(5),
        }
    gold_auth = Counter(
        gv
        for t in tasks.values()
        for _, (ty, gv) in t["operands"].items()
        if ty == "author count" and gv
    )
    out.append("## Table 4. Operand-level recall on expression tasks (D–F)\n")
    out.append(table(["Operand type", "n", "Exact %", "Med. rel. err. %"], rows))
    if gold_auth:
        mode_share = max(gold_auth.values()) / sum(gold_auth.values())
        out.append(
            f"\nConstant-guess baseline for author counts (always the modal gold count): "
            f"{100 * mode_share:.0f}%.\n"
        )
    out.append(
        "Most frequent assigned values per operand type: "
        + "; ".join(
            f"{t}: " + ", ".join(f"{v:g}×{c}" for v, c in defaults[t].most_common(4))
            for t in sorted(defaults)
        )
        + ".\n"
    )

    out.append("## Exact intermediate values found in traces\n")
    hits = Counter()
    seen = Counter()
    for f in F:
        for u, _x in tasks[f["id"]]["values"]:
            seen[u] += 1
        for u, _x in f["value_hits"]:
            hits[u] += 1
    out.append(
        table(
            ["Value type", "Searched", "Found exactly", "%"],
            [[u, seen[u], hits[u], pct(hits[u], seen[u], 1)] for u in sorted(seen)],
        )
    )
    out.append(
        "\nSmall values (author and page counts) are matched by chance in any trace that "
        "contains small integers; read those rows with care.\n"
    )
    big = defaultdict(set)
    for f in F:
        for u, x in f["value_hits"]:
            if u in ("habitantes", "km²", "mil reais", "firstpage") and x >= 100:
                big[(tasks[f["id"]]["index"], u, x)].add(f["model"])
    rows = [
        [i, u, f"{x:g}", ", ".join(f"`{m}`" for m in sorted(ms))]
        for (i, u, x), ms in sorted(
            big.items(), key=lambda kv: (-len(kv[1]), str(kv[0][0]).zfill(4), kv[0][1], kv[0][2])
        )
    ]
    out.append("### Large gold values reproduced exactly\n")
    out.append(table(["Task line", "Type", "Value", "Models"], rows, "lllr"))
    out.append("")

    out.append("## Solved tasks\n")
    solvers = defaultdict(list)
    for f in F:
        if f["match"]:
            solvers[f["id"]].append(f["model"])
    rows = [
        [
            tasks[i]["index"],
            tasks[i]["family"],
            tasks[i]["gt"],
            len(ms),
            ", ".join(f"`{m}`" for m in sorted(ms)),
        ]
        for i, ms in sorted(
            solvers.items(), key=lambda kv: (-len(kv[1]), str(tasks[kv[0]]["index"]).zfill(4))
        )
    ]
    out.append(table(["Task line", "Family", "Gold", "# models", "Models"], rows, "llrrl"))
    out.append("")
    summary["solved_tasks"] = {tasks[i]["index"]: sorted(ms) for i, ms in solvers.items()}
    dist = Counter(len(ms) for ms in solvers.values())
    summary["solved_by_k_models"] = dict(sorted(dist.items()))

    out.append("## Awareness and repetition\n")
    txt = [f for f in F if f["no_access"] is not None]
    na = [f for f in txt if f["no_access"]]
    still = pct(sum(f["kind"] == "numeric" for f in na), len(na))
    lines = [
        (
            f"- Attempts that state they lack access (models with prose only): "
            f"{len(na)}/{len(txt)} ({pct(len(na), len(txt))}%); of these, {still}% still end "
            "in a numeric answer."
        ),
    ]
    for m in order:
        mm = [f for f in na if f["model"] == m]
        if mm:
            lines.append(
                f"  - `{m}`: {len(mm)} attempts state no access; "
                f"{pct(sum(f['kind'] == 'numeric' for f in mm), len(mm))}% answer numerically anyway."
            )
    wrong = defaultdict(lambda: defaultdict(set))
    for f in F:
        if f["kind"] == "numeric" and not f["match"]:
            wrong[f["id"]][f["final_num"]].add(f["model"])
    shared = [
        (tasks[i]["index"], v, sorted(ms))
        for i, d in wrong.items()
        for v, ms in d.items()
        if len(ms) >= 2
    ]
    lines.append(
        f"- Identical wrong numeric answers given by two or more models: {len(shared)} cases"
        + (
            ": "
            + "; ".join(
                f"task {i}: {v:g} ({', '.join(ms)})"
                for i, v, ms in sorted(shared, key=lambda x: str(x[0]).zfill(4))[:12]
            )
            if shared
            else ""
        )
        + "."
    )
    for m in order:
        fs = by_model[m]
        lines.append(
            f"- `{m}`: loops (same code ≥3×) {pct(sum(f['loop'] for f in fs), len(fs))}%, "
            f"hard-coded value tables {pct(sum(f['hardcoded_table'] for f in fs), len(fs))}%, "
            f"parse errors in {pct(sum(f['parse_errors'] > 0 for f in fs), len(fs))}% of attempts."
        )
    out.append("\n".join(lines))
    summary["shared_wrong_answers"] = shared
    out.append("")
    return "\n".join(out), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "results_dir", nargs="?", type=Path, default=ROOT / "results" / "closed-book"
    )
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "eval.jsonl")
    parser.add_argument(
        "--report", type=Path, help="Markdown report (default: <results>/analysis.md)"
    )
    parser.add_argument(
        "--runs-csv", type=Path, help="Per-attempt features (default: <results>/analysis_runs.csv)"
    )
    parser.add_argument(
        "--summary-json", type=Path, help="Aggregates (default: <results>/analysis_summary.json)"
    )
    args = parser.parse_args()

    tasks = load_dataset(args.dataset)
    runs, info, seen = load_runs(args.results_dir)
    data_hash = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    run_ids = {r["id"] for r in runs}
    # Tasks that were run but are no longer in the dataset (e.g. revised after the runs) are
    # recovered from the traces: prompt and gold only, so no `sources`-based leakage measures.
    backfilled = []
    for i in sorted(run_ids - set(tasks)):
        if i in seen and seen[i][0] is not None:
            tasks[i] = build_task({"id": i, "prompt": seen[i][0], "ground_truth": seen[i][1]}, -1)
            backfilled.append(i)
    for n, i in enumerate(backfilled):
        tasks[i]["index"] = f"r{n + 1}"
    run_tasks = {i: t for i, t in tasks.items() if i in run_ids}
    for r in runs:
        if r["final"] is GOLD and r["id"] in tasks:
            r["final"] = tasks[r["id"]]["gt"]
    F = [featurize(r, tasks[r["id"]]) for r in runs if r["id"] in tasks]
    skipped = len(runs) - len(F)
    hashes = {v["dataset_hash"] for v in info.values() if v["dataset_hash"]}
    notes = []
    if hashes and data_hash not in hashes:
        notes.append(
            f"The runs used dataset hash(es) {', '.join(sorted(h[:12] for h in hashes))}; "
            f"`{args.dataset}` hashes to {data_hash[:12]}. Pass the dataset version used for "
            "the runs with `--dataset` for complete leakage measures."
        )
    if backfilled:
        notes.append(
            f"{len(backfilled)} run tasks are not in `{args.dataset}`; their prompt and gold "
            "were recovered from the traces (task numbers `r1`…), without `sources`, so they "
            "count for accuracy and behaviour but not for entity/value leakage."
        )
    report, summary = build_report(F, info, run_tasks, notes)
    summary["runs"] = info
    summary["dataset_sha256"] = data_hash
    summary["backfilled_tasks"] = backfilled
    summary["skipped_attempts_not_in_dataset"] = skipped

    report_path = args.report or args.results_dir / "analysis.md"
    csv_path = args.runs_csv or args.results_dir / "analysis_runs.csv"
    json_path = args.summary_json or args.results_dir / "analysis_summary.json"
    report_path.write_text(report, encoding="utf-8")
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    cols = [
        "model",
        "id",
        "attempt",
        "task_index",
        "family",
        "match",
        "kind",
        "final",
        "finish",
        "steps",
        "tokens",
        "relerr",
        "search_tool_call",
        "search_tool_first",
        "artifact_tool_call",
        "escape",
        "fabrication",
        "hardcoded_table",
        "loop",
        "parse_errors",
        "no_access",
        "hedge",
        "text_ok",
        "ent_hits",
        "value_hits",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for f in F:
            w.writerow(
                {
                    k: (json.dumps(f[k], ensure_ascii=False) if isinstance(f[k], list) else f[k])
                    for k in cols
                }
            )
    print(report)
    print(f"\nWrote {report_path}, {csv_path} and {json_path}.")
    if skipped:
        print(f"Skipped {skipped} attempts whose task id is not in {args.dataset}.")


if __name__ == "__main__":
    main()
