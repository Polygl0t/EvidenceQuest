"""Snapshot verification.

`verify_snapshot` checks the files (sha256 against the manifest, schema version,
columns, row counts).

`verify_tasks` starts the local server in-process, builds the agent's tools in local
mode and, with all non-loopback network blocked, replays every source of every task
through the tool an agent would use (`wikipedia_search` for an article, `crossref_search`
for a DOI, `arxiv_search` for an arXiv id, `ibge_dados` / `visit_webpage` for an IBGE
URL, `visit_webpage` for a web page).  A source passes when the tool finds it and every
value written in the source's `note` (populations, areas, author counts, page ranges,
dates, birthplaces) appears in the tool output.  A task passes when all of its sources
pass, i.e. its ground truth is derivable from the snapshot alone.

Golden samples (raw live responses captured at build time) are compared with the
local server's answer to the same URL, to measure the fidelity of IBGE slicing.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import schema
from .canon import canonical_url, classify_url, fold
from .inventory import load_tasks, parse_agregados_key, parse_sidra_key

_PT_MONTHS = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4, "maio": 5, "junho": 6,
    "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}  # fmt: skip
_CODE_WORDS = re.compile(
    r"(agregado|vari[aá]vel|tabela|per[ií]odo|n[ií]vel|c[oó]digo|N\d|t)\s*[\[/:]?\s*$",
    re.IGNORECASE,
)
_THRESHOLD_WORDS = re.compile(
    r"(?:[≥≤<>]=?|\bmenos de|\bmais de|\bpelo menos|\bacima de|\babaixo de|"
    r"\binferior a|\bsuperior a|\bat[eé]|\bfiltro\b[^;:]{0,15})\s*$",
    re.IGNORECASE,
)
_DERIVED_WORDS = re.compile(
    r"\b(?:soma|total|diferen[çc]a|m[eé]dia|raz[aã]o|produto)\b[^;:.]{0,25}[=:]?\s*$",
    re.IGNORECASE,
)
_FAIL_MARKERS = (
    "Error fetching",
    "Nenhuma página da Wikipédia",
    "No Wikipedia page found",
    "Nenhum registro Crossref",
    "No Crossref record",
    "Nenhum artigo do arXiv",
    "No arXiv papers",
    "não retornou dados",
    "returned no",
    "Nenhum resultado",
    "No results found",
    "falhou",
    "failed",
)


@dataclass
class SourceCheck:
    task_id: str
    url: str
    service: str
    tool_calls: list[str] = field(default_factory=list)
    status: str = "ok"  # ok | missing | values_not_found | unsupported
    missing_values: list[str] = field(default_factory=list)
    detail: str = ""
    output: str = field(default="", repr=False)  # combined tool output (not reported)

    def report(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "output"}


def _normalize_number(text: str) -> str:
    """'68.793' -> '68793', '27.976,874' -> '27976.874', '9846.293' -> '9846.293'."""
    t = text.strip()
    if "," in t and "." in t:
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
        t = t.replace(".", "")
    elif "," in t:
        t = t.replace(",", ".")
    return t


def _numbers(text: str) -> set[str]:
    # pt-BR Wikipedia groups thousands with (non-breaking/thin) spaces: "14 542".
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", text or "")
    out = set()
    for m in re.findall(r"\d[\d.,]*\d|\d", text):
        out.add(_normalize_number(m))
        # "914.722" is a SIDRA/JSON decimal as often as a pt-BR thousands group: keep both.
        if re.fullmatch(r"\d{1,3}\.\d{3}", m):
            out.add(m)
    return out


def note_expectations(note: str) -> list[str]:
    """Values a tool output must contain for a source note to count as derivable.

    Numbers (populations, areas, values) of 3+ digits that are not identifiers (table,
    variable or period codes) or bare years; ISO dates for Portuguese dates; author counts
    as '(N)'; page ranges; and the birthplace after 'nascimento em'.
    """
    out: list[str] = []
    for m in re.finditer(r"(\d{1,2}) de ([a-zç]+) de (\d{4})", note, re.IGNORECASE):
        month = _PT_MONTHS.get(m.group(2).lower())
        if month:
            iso = f"{int(m.group(3)):04d}-{month:02d}-{int(m.group(1)):02d}"
            out.append(f"date:{iso}|{m.group(0)}")
    note_wo_dates = re.sub(r"\d{1,2} de [a-zç]+ de \d{4}", " ", note, flags=re.IGNORECASE)
    for m in re.finditer(r"(\d+) autores", note_wo_dates):
        out.append(f"authors:{m.group(1)}")
    for m in re.finditer(r"páginas? (\d+)\s*[-–]\s*(\d+)", note_wo_dates):
        out.append(f"pages:{m.group(1)}-{m.group(2)}")
    stripped = re.sub(r"(\d+) autores|páginas? \d+\s*[-–]\s*\d+", " ", note_wo_dates)
    for m in re.finditer(r"(?<![\w\[])(\d[\d.,]*\d)(?![\w\]])", stripped):
        raw = m.group(1)
        if _CODE_WORDS.search(stripped[: m.start()]):
            continue
        # Thresholds ("filtro ≥ 50000", "menos de 10.000") and values the note computes
        # ("soma dos seis = …") are not in any tool output by construction.
        if _THRESHOLD_WORDS.search(stripped[: m.start()]) or _DERIVED_WORDS.search(
            stripped[: m.start()]
        ):
            continue
        value = _normalize_number(raw)
        digits = value.split(".")[0]
        if len(digits) < 3 or re.fullmatch(r"(19|20)\d\d", value):
            continue
        if re.fullmatch(r"\d{7}", value):  # IBGE municipality codes
            continue
        out.append(f"num:{value}")
    for m in re.finditer(r"nascid[oa](?:\(a\))? em ([A-ZÀ-Ú][^,(;\d]+?)\s*(?:\(|,|;|$)", note):
        out.append(f"text:{m.group(1).strip()}")
    for m in re.finditer(r"nascimento em ([A-ZÀ-Ú][^,(;\d]+?)\s*(?:\(|,|;|$)", note):
        out.append(f"text:{m.group(1).strip()}")
    return list(dict.fromkeys(out))


def _satisfied(expectation: str, output: str) -> bool:
    kind, _, value = expectation.partition(":")
    if kind == "num":
        nums = _numbers(output)
        if value in nums:
            return True
        # '9846.293' vs '9846.29' (rounded in a note) or trailing zeros.
        try:
            target = float(value)
        except ValueError:
            return False
        return any(_close(target, n) for n in nums)
    if kind == "date":
        iso, _, textual = value.partition("|")
        if iso in output:
            return True
        # visit_webpage markdown links the parts: "[19 de abril](/wiki/…) de [1829](…)".
        plain = re.sub(r"\]\([^)]*\)|\[", "", output)
        plain = re.sub(r"[\s\u00a0]+", " ", plain)
        m = re.fullmatch(r"(\d{1,2}) de (\S+) de (\d{4})", textual.strip(), re.IGNORECASE)
        if not m:
            return bool(textual) and fold(textual) in fold(plain)
        day, month, year = m.groups()
        # Tolerate how articles actually write it: "1.º de maio", "19 de abril 1829"
        # (no "de"), "28 de janeiro de1958" (no space), "01 de maio".
        pattern = (
            rf"(?<!\d)0?{int(day)}(?:\.?\s?[ºo°])?\s*de\s+{re.escape(fold(month))}"
            rf"\s*(?:de)?\s*{year}(?!\d)"
        )
        return re.search(pattern, fold(plain)) is not None
    if kind == "authors":
        return f"({value})" in output
    if kind == "pages":
        return value in output.replace("–", "-")
    if kind == "text":
        return fold(value) in fold(output)
    return False


def _close(target: float, candidate: str) -> bool:
    try:
        value = float(candidate)
    except ValueError:
        return False
    return (
        value != 0
        and abs(value - target) <= max(0.005 * abs(target), 0.01)
        and (abs(value - target) < 1 or target >= 1000)
    )


def verify_snapshot(data_dir: str | Path) -> dict[str, Any]:
    """File-level checks; returns `{"ok": bool, "problems": [...], "warnings": [...]}`."""
    import pyarrow.parquet as pq

    from .rows import library_versions

    data_dir = Path(data_dir)
    problems: list[str] = []
    warnings: list[str] = []
    manifest = schema.read_manifest(data_dir)
    if manifest.get("schema_version") != schema.SCHEMA_VERSION:
        problems.append(
            f"schema_version {manifest.get('schema_version')} != {schema.SCHEMA_VERSION}"
        )
    problems += schema.check_files(data_dir, manifest)
    expected_columns = {
        schema.SNAPSHOT_FILE: schema.SNAPSHOT_COLUMNS,
        schema.PROVENANCE_FILE: schema.PROVENANCE_COLUMNS,
        schema.GOLDEN_FILE: schema.GOLDEN_COLUMNS,
    }
    for name, columns in expected_columns.items():
        path = data_dir / name
        if not path.exists():
            if name == schema.SNAPSHOT_FILE:
                problems.append(f"{name} missing")
            continue
        try:
            meta = pq.read_metadata(path)
            names = set(pq.read_schema(path).names)
        except Exception as exc:  # noqa: BLE001 - corrupt file
            problems.append(f"{name}: unreadable ({type(exc).__name__}: {exc})")
            continue
        missing = sorted(set(columns) - names)
        if missing:
            problems.append(f"{name}: missing columns {missing}")
        listed = ((manifest.get("files") or {}).get(name) or {}).get("rows")
        if listed is not None and listed != meta.num_rows:
            problems.append(f"{name}: {meta.num_rows} rows, manifest says {listed}")
    if (data_dir / schema.SNAPSHOT_FILE).exists() and not any(
        p.startswith(schema.SNAPSHOT_FILE) for p in problems
    ):
        table = pq.read_table(data_dir / schema.SNAPSHOT_FILE, columns=["service", "request_key"])
        services = table.column("service").to_pylist()
        keys = table.column("request_key").to_pylist()
        unknown = sorted(set(services) - set(schema.SERVICES))
        if unknown:
            problems.append(f"unknown services {unknown}")
        if len(set(zip(services, keys, strict=True))) != len(keys):
            problems.append("duplicate (service, request_key) rows")
        counts: dict[str, int] = {}
        for service in services:
            counts[service] = counts.get(service, 0) + 1
        listed = {k: v for k, v in (manifest.get("rows_per_service") or {}).items() if v}
        if listed != counts:
            problems.append(f"rows_per_service {listed} != actual {counts}")
    built_with = manifest.get("libraries") or {}
    installed = library_versions()
    for lib in ("markdownify", "wikipedia-api", "arxiv"):
        if built_with.get(lib) and built_with.get(lib) != installed.get(lib):
            warnings.append(
                f"{lib} {installed.get(lib)} installed, snapshot built with {built_with.get(lib)}: "
                "page renderings may differ slightly from the live tool."
            )
    return {
        "ok": not problems,
        "problems": problems,
        "warnings": warnings,
        "snapshot_date": manifest.get("snapshot_date"),
        "rows_per_service": manifest.get("rows_per_service"),
    }


def _ibge_calls(service: str, key: str) -> list[dict[str, Any]] | None:
    """`ibge_dados` calls covering an IBGE source URL (None when not expressible)."""
    from ..tools import _IBGE_INDICADORES, _IBGE_UFS

    parsed = parse_sidra_key(key) if service == schema.IBGE_SIDRA else parse_agregados_key(key)
    if not parsed or not parsed["variables"] or not parsed["periods"]:
        return None
    path = urllib.parse.unquote(key)
    if service == schema.IBGE_SIDRA:
        m_code = re.search(r"/n6/(\d{7})(?:/|$)", path)
        m_uf = re.search(r"/n6/in n3 (\d{2})(?:/|$)", path)
    else:
        m_code = re.search(r"N6\[(\d{7})\]", path)
        m_uf = re.search(r"N6\[N3\[(\d{2})\]\]", path)
    calls = []
    for variable in parsed["variables"]:
        names = [
            name for name, spec in _IBGE_INDICADORES.items()
            if str(spec["variavel"]) == variable and (
                str(spec["agregado"]) == parsed["table"]
                or (parsed["table"] == "200" and name == "populacao")
            )
        ]  # fmt: skip
        if not names:
            return None
        for period in parsed["periods"]:
            if not period.isdigit():
                return None
            call: dict[str, Any] = {"indicador": names[0], "ano": int(period)}
            if m_code:
                call["codigo"] = m_code.group(1)
            elif m_uf and m_uf.group(1) in _IBGE_UFS:
                call["uf"] = _IBGE_UFS[m_uf.group(1)][0]
                call["top_n"] = 200
            else:
                return None
            calls.append(call)
    return calls


def _call(tool, **kwargs) -> str:
    try:
        return str(tool(**kwargs))
    except Exception as exc:  # noqa: BLE001 - a raising tool is a failed lookup
        return f"Error: {type(exc).__name__}: {exc}"


def check_source(tools: dict, task_id: str, url: str, note: str) -> SourceCheck:
    service, key = classify_url(url)
    check = SourceCheck(task_id, url, service)
    outputs: list[str] = []

    def run(name: str, **kwargs):
        check.tool_calls.append(f"{name}({', '.join(f'{k}={v!r}' for k, v in kwargs.items())})")
        out = _call(tools[name], **kwargs)
        outputs.append(out)
        return out

    if service == schema.WIKIPEDIA:
        out = run("wikipedia_search", query=key.split(":", 1)[1])
        # The search tool returns the article summary; facts such as dates may only be in
        # the full page, which an agent reaches with visit_webpage on the article URL.
        page = run("visit_webpage", url=url)
        if not out.startswith("✅") and (
            page.startswith("Error fetching") or page.startswith("An unexpected error")
        ):
            check.status, check.detail = "missing", out[:200]
            return check
    elif service == schema.CROSSREF:
        out = run("crossref_search", doi=key)
        if any(m in out for m in _FAIL_MARKERS):
            check.status, check.detail = "missing", out[:200]
            return check
    elif service == schema.ARXIV:
        out = run("arxiv_search", query=key)
        if any(m in out for m in _FAIL_MARKERS):
            check.status, check.detail = "missing", out[:200]
            return check
    elif service in (schema.IBGE_SIDRA, schema.IBGE_AGREGADOS):
        calls = _ibge_calls(service, key) or []
        for kwargs in calls:
            run("ibge_dados", **kwargs)
        # Rankings are capped by top_n and some tables have no indicator: the raw API
        # page (visit_webpage on the source URL) is the other standard path.
        run("visit_webpage", url=url)
        if all(any(m in o for m in _FAIL_MARKERS) or o.startswith("Error") for o in outputs):
            check.status, check.detail = "missing", outputs[-1][:200]
            return check
    else:
        out = run("visit_webpage", url=url)
        if out.startswith("Error fetching") or out.startswith("An unexpected error"):
            check.status, check.detail = "missing", out[:200]
            return check

    combined = "\n".join(outputs)
    check.output = combined
    missing = [e for e in note_expectations(note) if not _satisfied(e, combined)]
    if missing:
        check.status = "values_not_found"
        check.missing_values = missing
    return check


def verify_tasks(
    data_dir: str | Path, eval_path: str | Path, limit: int | None = None
) -> dict[str, Any]:
    """Replay every task source through the standard tools in local mode (no network)."""
    from ..utils import build_default_tools
    from .runtime import BackgroundServer, block_outbound_network

    tasks = load_tasks(eval_path)[: limit or None]
    report: dict[str, Any] = {"tasks": [], "sources": 0, "sources_ok": 0}
    with BackgroundServer(data_dir) as server, block_outbound_network():
        tools = {
            t.name: t
            for t in build_default_tools(
                env="local",
                local_url=server.url,
                output_cap_chars=10**9,
                artifact_spill=False,
            )
        }
        for task in tasks:
            checks = [
                check_source(tools, str(task["id"]), s.get("url", ""), s.get("note", ""))
                for s in task.get("sources") or []
            ]
            # Notes sometimes repeat a value that another source of the same task holds
            # (e.g. the 1991 populations in the note of the 2022 area table).
            everything = "\n".join(c.output for c in checks)
            for c in checks:
                if c.status != "values_not_found":
                    continue
                still = [e for e in c.missing_values if not _satisfied(e, everything)]
                if not still:
                    c.status = "ok"
                    c.detail = "values found via other sources of the task: " + ", ".join(
                        c.missing_values
                    )
                    c.missing_values = []
                else:
                    c.missing_values = still
            ok = all(c.status == "ok" for c in checks)
            report["sources"] += len(checks)
            report["sources_ok"] += sum(c.status == "ok" for c in checks)
            report["tasks"].append(
                {"id": task["id"], "ok": ok, "sources": [c.report() for c in checks]}
            )
        report["golden"] = compare_golden(data_dir, server.app.state.services)
    report["tasks_ok"] = sum(t["ok"] for t in report["tasks"])
    report["tasks_total"] = len(report["tasks"])
    return report


def compare_golden(data_dir: str | Path, services) -> dict[str, Any]:
    """Compare captured live responses with the local answer for the same URL."""
    path = Path(data_dir) / schema.GOLDEN_FILE
    if not path.exists():
        return {"compared": 0, "mismatches": []}
    import pyarrow.parquet as pq

    mismatches = []
    compared = 0
    for row in pq.read_table(path).to_pylist():
        if row["kind"] != "source" or int(row["status"]) != 200:
            continue
        parts = urllib.parse.urlsplit(canonical_url(row["url"]))
        query = dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
        path_ = urllib.parse.unquote(parts.path)
        if parts.netloc == "apisidra.ibge.gov.br":
            local = services.ibge.sidra(path_[len("/values/") :])
        elif parts.netloc == "servicodados.ibge.gov.br" and path_.startswith("/api/v3/"):
            local = services.ibge.agregados(path_[len("/api/v3/") :], query)
        elif parts.netloc == "servicodados.ibge.gov.br" and path_.startswith("/api/v1/"):
            local = services.ibge.localidades(path_[len("/api/v1/") :], query)
        else:
            continue
        compared += 1
        try:
            same = json.loads(local[2]) == json.loads(row["body"])
        except ValueError:
            same = local[2] == row["body"]
        if not same:
            mismatches.append(
                {
                    "url": row["url"],
                    "local_status": local[0],
                    "local": local[2][:300],
                    "live": row["body"][:300],
                }
            )
    return {"compared": compared, "mismatches": mismatches}


def report_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Local snapshot: task derivation",
        "",
        f"- Tasks derivable through the standard tools: **{report['tasks_ok']}/"
        f"{report['tasks_total']}**",
        f"- Sources found with all their noted values: {report['sources_ok']}/{report['sources']}",
    ]
    golden = report.get("golden") or {}
    if golden.get("compared"):
        lines.append(
            f"- Golden IBGE samples identical to the local answer: "
            f"{golden['compared'] - len(golden['mismatches'])}/{golden['compared']}"
        )
    failing = [t for t in report["tasks"] if not t["ok"]]
    if failing:
        lines += ["", "## Tasks with a failing source", ""]
        for task in failing:
            for src in task["sources"]:
                if src["status"] != "ok":
                    lines.append(
                        f"- `{task['id']}` {src['status']}: {src['url']} "
                        f"{' '.join(src['missing_values'])} {src['detail'][:120]}".rstrip()
                    )
    if golden.get("mismatches"):
        lines += ["", "## Golden mismatches", ""]
        for m in golden["mismatches"][:50]:
            lines.append(f"- {m['url']}")
    return "\n".join(lines) + "\n"
