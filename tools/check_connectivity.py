"""Preflight check: do the agent's network tools answer reliably right now?

Runs the harness's real tools (web search, page fetch, Wikipedia, arXiv, IBGE,
Crossref) against queries with known answers, several times each, and reports
the success rate and latency per tool.

Usage:
    python tools/check_connectivity.py                      # all probes
    python tools/check_connectivity.py --tools ibge_dados ibge_municipios
    python tools/check_connectivity.py --repeats 5 --workers 4   # simulate load
    python tools/check_connectivity.py --json report.json

Exit status is 0 when every probe reaches `--min-success`, 1 otherwise, so a job
script can abort early:

    python tools/check_connectivity.py || exit 1
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import statistics
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Hosts behind each tool, for the DNS/TCP reachability table.
HOSTS: dict[str, list[str]] = {
    "web_search": ["html.duckduckgo.com"],
    "visit_webpage": ["arxiv.org", "www.scielo.br"],
    "wikipedia_search": ["pt.wikipedia.org"],
    "arxiv_search": ["export.arxiv.org"],
    "ibge_municipios": ["apisidra.ibge.gov.br", "servicodados.ibge.gov.br"],
    "ibge_dados": ["apisidra.ibge.gov.br", "servicodados.ibge.gov.br"],
    "crossref_search": ["api.crossref.org"],
}
# The two IBGE sources the tools use (SIDRA first). One of them answering is enough.
# Each: (url, params, text the answer must contain): Capivari (SP), 2022 census.
IBGE_SOURCES: dict[str, tuple[str, dict | None, str]] = {
    "sidra": ("https://apisidra.ibge.gov.br/values/t/4714/n6/3510401/v/93/p/2022", None, "50068"),
    "servicodados": (
        "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/93",
        {"localidades": "N6[3510401]"},
        "50068",
    ),
}


@dataclass
class Case:
    """One call to a tool plus the pattern its output must match."""

    kwargs: dict
    expect: str  # regex, case-insensitive
    min_chars: int = 1


@dataclass
class Result:
    probe: str
    repeats: int
    successes: int = 0
    latencies: list[float] = field(default_factory=list)
    first_error: str = ""

    @property
    def rate(self) -> float:
        return self.successes / self.repeats if self.repeats else 0.0


def probe_cases() -> dict[str, list[Case]]:
    link = r"\]\(https?://"
    return {
        "web_search": [
            Case(
                {"query": "Celso José da Costa matemático superfície de Costa"},
                rf"(?s)(?=.*{link})(?=.*Costa)",
            ),
            Case(
                {"query": "Machado de Assis escritor nascimento"}, rf"(?s)(?=.*{link})(?=.*Machado)"
            ),
            Case(
                {"query": "Censo Demográfico 2022 população do Brasil IBGE"},
                rf"(?s)(?=.*{link})(?=.*(IBGE|Censo))",
            ),
        ],
        "visit_webpage": [
            # Wikipedia answers 403 to this fetcher's User-Agent, so it is not a usable target.
            Case(
                {"url": "https://arxiv.org/abs/1706.03762"},
                "Attention Is All You Need",
                min_chars=500,
            ),
            Case({"url": "https://www.scielo.br/"}, "SciELO|journal|periódico", min_chars=500),
        ],
        "wikipedia_search": [
            Case({"query": "Brasil"}, "Brasil", min_chars=500),
            Case({"query": "Machado de Assis"}, "Machado", min_chars=500),
        ],
        "arxiv_search": [
            Case({"query": "1706.03762"}, "Attention Is All You Need"),
            Case({"query": "Attention Is All You Need transformer"}, "Attention Is All You Need"),
        ],
        "ibge_municipios": [
            Case({"nome": "Capivari", "uf": "SP"}, "3510401"),
            Case({"nome": "Uruçuí", "uf": "PI"}, "2211209"),
        ],
        "ibge_dados": [
            # 2022 census, final figure for Capivari (SP).
            Case({"indicador": "populacao", "ano": 2022, "codigo": "3510401"}, "50068"),
        ],
        "crossref_search": [
            Case({"doi": "10.1038/nature14539"}, "Deep learning"),
            Case({"query": "Deep learning LeCun Bengio Hinton Nature 2015"}, "Deep learning"),
        ],
    }


def call_with_timeout(fn: Callable[[], object], timeout: float) -> object:
    """Run `fn` in a daemon thread so a hung socket cannot block the whole check."""
    box: dict[str, object] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"no answer within {timeout:g} s")
    if "error" in box:
        raise box["error"]  # type: ignore[misc]
    return box["value"]


def run_case(call: Callable[..., object], case: Case, timeout: float) -> tuple[bool, float, str]:
    start = time.monotonic()
    try:
        out = call_with_timeout(lambda: call(**case.kwargs), timeout)
    except Exception as exc:  # noqa: BLE001
        return False, time.monotonic() - start, f"{type(exc).__name__}: {exc}"[:200]
    elapsed = time.monotonic() - start
    text = out if isinstance(out, str) else str(out)
    if len(text) < case.min_chars or not re.search(case.expect, text, re.IGNORECASE):
        return False, elapsed, f"unexpected output: {text[:200]!r}"
    return True, elapsed, ""


def run_probe(
    name: str,
    call: Callable[..., object],
    cases: list[Case],
    repeats: int,
    workers: int,
    timeout: float,
) -> Result:
    result = Result(probe=name, repeats=repeats)
    lock = threading.Lock()

    def one(i: int) -> None:
        ok, elapsed, error = run_case(call, cases[i % len(cases)], timeout)
        with lock:
            result.latencies.append(elapsed)
            if ok:
                result.successes += 1
            elif not result.first_error:
                result.first_error = error

    if workers <= 1:
        for i in range(repeats):
            one(i)
    else:
        pending = list(range(repeats))
        pending_lock = threading.Lock()

        def worker() -> None:
            while True:
                with pending_lock:
                    if not pending:
                        return
                    i = pending.pop(0)
                one(i)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    return result


def check_host(host: str, timeout: float) -> tuple[bool, float, str]:
    start = time.monotonic()
    try:
        addr = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)[0][4]
    except OSError as exc:
        return False, time.monotonic() - start, f"DNS: {exc}"
    try:
        with socket.create_connection(addr[:2], timeout=timeout):
            pass
    except OSError as exc:
        return False, time.monotonic() - start, f"TCP connect to {addr[0]}:443: {exc}"
    return True, time.monotonic() - start, ""


def ibge_raw_call(source: str, timeout: float = 30.0) -> str:
    import requests

    url, params, expect = IBGE_SOURCES[source]
    response = requests.get(url, params=params, timeout=(5.0, timeout))
    response.raise_for_status()
    if expect not in response.text:
        raise ValueError(f"answer does not contain {expect!r}: {response.text[:120]!r}")
    return response.text


def ibge_sources_ready(report: dict[str, dict]) -> bool:
    """The IBGE tools work when at least one source answered."""
    return any(entry["ok"] for entry in report.values())


def fmt_latency(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{statistics.median(values):.1f}s / {max(values):.1f}s"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tools",
        nargs="+",
        default=None,
        help="Tools to probe (default: all). Valid: " + ", ".join(HOSTS),
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="Calls per tool (cases are cycled). Default: 3."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent calls per tool, to mimic eval load. Default: 1.",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Per-call limit in seconds. Default: 60."
    )
    parser.add_argument(
        "--min-success",
        type=float,
        default=0.67,
        help="Minimum success rate for a probe to pass (default: 0.67, i.e. 2 of 3).",
    )
    parser.add_argument("--json", type=Path, default=None, help="Also write the full report here.")
    args = parser.parse_args()

    selected = args.tools or list(HOSTS)
    unknown = [t for t in selected if t not in HOSTS]
    if unknown:
        parser.error(f"unknown tool(s): {', '.join(unknown)}")
    if args.repeats < 1 or args.workers < 1:
        parser.error("--repeats and --workers must be >= 1")

    # Same tool construction as the eval, so the search provider matches.
    from evidencequest.utils import build_default_tools

    built = {t.name: t for t in build_default_tools(artifact_spill=False)}
    cases = probe_cases()
    serpapi = bool(os.getenv("SERPAPI_API_KEY"))

    print(
        f"Connectivity check  (repeats={args.repeats}, "
        f"workers={args.workers}, timeout={args.timeout:g}s)"
    )
    if "web_search" in selected:
        print(f"  web_search provider: {'Google (SerpAPI)' if serpapi else 'DuckDuckGo'}")

    # 1) DNS + TCP per host.
    hosts = sorted({h for t in selected for h in HOSTS[t]})
    print("\nHosts (DNS + TCP:443)")
    host_report: dict[str, dict] = {}
    for host in hosts:
        ok, elapsed, error = check_host(host, timeout=10.0)
        host_report[host] = {"ok": ok, "seconds": round(elapsed, 2), "error": error}
        print(f"  {'OK  ' if ok else 'FAIL'} {host:<28} {elapsed:5.1f}s  {error}")

    # 2) Raw IBGE requests, to separate API outages from tool bugs; one source is enough.
    raw_report: dict[str, dict] | None = None
    if any(t.startswith("ibge") for t in selected):
        raw_report = {}
        print("\nIBGE sources (the tools try SIDRA first, then servicodados)")
        for source in IBGE_SOURCES:
            start = time.monotonic()
            try:
                call_with_timeout(lambda s=source: ibge_raw_call(s), args.timeout)
                entry = {"ok": True, "seconds": round(time.monotonic() - start, 2), "error": ""}
            except Exception as exc:  # noqa: BLE001
                entry = {
                    "ok": False,
                    "seconds": round(time.monotonic() - start, 2),
                    "error": f"{type(exc).__name__}: {exc}"[:200],
                }
            raw_report[source] = entry
            print(
                f"  {'OK  ' if entry['ok'] else 'FAIL'} {source:<14} {entry['seconds']:5.1f}s  {entry['error']}"
            )
        ready = ibge_sources_ready(raw_report)
        print(f"  -> {'at least one source answers' if ready else 'NO IBGE source answers'}")

    # 3) The tools themselves.
    print("\nTools  (median / max latency)")
    results: list[Result] = []
    for name in selected:
        tool = built.get(name)
        if tool is None:
            results.append(Result(probe=name, repeats=args.repeats, first_error="tool not built"))
            continue
        results.append(run_probe(name, tool, cases[name], args.repeats, args.workers, args.timeout))

    failed: list[str] = []
    if raw_report is not None and not ibge_sources_ready(raw_report):
        failed.append("ibge_sources")
    for r in results:
        passed = r.rate >= args.min_success
        if not passed:
            failed.append(r.probe)
        print(
            f"  {'PASS' if passed else 'FAIL'} {r.probe:<18} {r.successes}/{r.repeats} ok   {fmt_latency(r.latencies):>14}"
            + (f"   {r.first_error}" if r.first_error else "")
        )

    print()
    if failed:
        print(
            f"NOT READY: {', '.join(failed)} (tools need {args.min_success:.0%} success; "
            "IBGE needs one source answering)."
        )
    else:
        print("READY: all probes passed.")

    if args.json:
        report = {
            "repeats": args.repeats,
            "workers": args.workers,
            "min_success": args.min_success,
            "hosts": host_report,
            "ibge_sources": raw_report,
            "tools": [{**asdict(r), "rate": r.rate} for r in results],
            "ready": not failed,
        }
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    # Hung probe threads are daemons; don't wait for them.
    os._exit(code)
