"""tools/build_local_snapshot.py with a fake fetcher (no network)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import types
import urllib.parse
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import local_fixture as F  # noqa: E402

from evidencequest.local import schema  # noqa: E402
from evidencequest.local.canon import canonical_url, canonical_wiki_title  # noqa: E402
from evidencequest.local.services import LocalServices  # noqa: E402
from evidencequest.local.store import SnapshotStore  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "build_local_snapshot", HERE.parent / "tools" / "build_local_snapshot.py"
)
B = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = B
_SPEC.loader.exec_module(B)


def sidra_catalogue(table: str) -> list[dict]:
    """SIDRA `t/{table}/n1/all/v/all/p/all`: one national row per variable and period."""
    out = [{**F.SIDRA_HEADER, "D1C": "Brasil (Código)", "D1N": "Brasil"}]
    for (t, variable), (name, unit_code, unit, periods) in sorted(F.TABLES.items()):
        if t != table:
            continue
        for period in sorted(periods):
            out.append(
                {
                    "NC": "1",
                    "NN": "Brasil",
                    "MC": unit_code,
                    "MN": unit,
                    "V": "1",
                    "D1C": "1",
                    "D1N": "Brasil",
                    "D2C": variable,
                    "D2N": name,
                    "D3C": period,
                    "D3N": period,
                }
            )
    return out


class FakeFetcher:
    """Answers live URLs from the fixture; records every request."""

    def __init__(self, services: LocalServices):
        self.s = services
        self.requests: list[str] = []
        self.offline = False

    def _key(self, *args):  # used by the ddgs path, unused here
        raise AssertionError("ddgs must not be used in this test")

    def get(self, url, params=None, *, api=True, method="GET", json_body=None, headers=None):
        parts = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parts.query))
        query.update({k: str(v) for k, v in (params or {}).items()})
        self.requests.append(
            url + ("?" + urllib.parse.urlencode(sorted(query.items())) if query else "")
        )
        status, ctype, body = self._answer(parts, urllib.parse.unquote(parts.path), query, url)
        return B.Fetched(
            url=url, status=status, content_type=ctype, text=body, fetched_at=F.FETCHED
        )

    def _answer(self, parts, path, query, url):
        host = parts.netloc
        if host.endswith("wikipedia.org") and path == "/w/api.php":
            lang = host.split(".")[0]
            if query.get("prop") == "redirects":
                entry = self.s.wiki[lang]
                title = canonical_wiki_title(query["titles"])
                item = entry["rows"].get(entry["titles"].get(title))
                redirects = [
                    {"ns": 0, "title": t} for t in (item["body"]["redirects"] if item else [])
                ]
                return (
                    200,
                    "application/json",
                    json.dumps(
                        {"query": {"pages": {"1": {"title": title, "redirects": redirects}}}}
                    ),
                )
            if query.get("prop") == "categories":
                return (
                    200,
                    "application/json",
                    json.dumps(
                        {
                            "query": {
                                "pages": {
                                    "1": {
                                        "categories": [
                                            {"ns": 14, "title": "Categoria:Matemáticos do Brasil"}
                                        ]
                                    }
                                }
                            }
                        }
                    ),
                )
            if query.get("list") == "categorymembers":
                return (
                    200,
                    "application/json",
                    json.dumps(
                        {
                            "query": {
                                "categorymembers": [
                                    {"ns": 0, "title": "Superfície de Costa"},
                                    {"ns": 0, "title": "Irati"},
                                ]
                            }
                        }
                    ),
                )
            return self.s.wikipedia_api(lang, query)
        if host == "apisidra.ibge.gov.br":
            m = re.fullmatch(r"/values/t/(\d+)/n1/all/v/all/p/all", path)
            if m and any(t == m[1] for t, _v in F.TABLES):
                return 200, "application/json", json.dumps(sidra_catalogue(m[1]))
            return self.s.ibge.sidra(path[len("/values/") :])
        if host == "servicodados.ibge.gov.br" and path.startswith("/api/v3/"):
            rest = path[len("/api/v3/") :]
            m = rest.split("/")
            if len(m) == 3 and m[2] == "metadados":
                variables = sorted({v for (t, v) in F.TABLES if t == m[1]}, key=int)
                if not variables:
                    return 500, "application/json", "{}"
                return (
                    200,
                    "application/json",
                    json.dumps({"id": int(m[1]), "variaveis": [{"id": int(v)} for v in variables]}),
                )
            if len(m) == 3 and m[2] == "periodos":
                periods = sorted(
                    {p for (t, _v), spec in F.TABLES.items() if t == m[1] for p in spec[3]}
                )
                return 200, "application/json", json.dumps([{"id": p} for p in periods])
            return self.s.ibge.agregados(rest, query)
        if host == "servicodados.ibge.gov.br":
            return self.s.ibge.localidades(path[len("/api/v1/") :], query)
        if host == "api.crossref.org":
            rest = path[len("/works") :].strip("/")
            if rest:
                return self.s.crossref_work(rest)
            if "filter" in query:
                return (
                    200,
                    "application/json",
                    json.dumps({"status": "ok", "message": {"items": []}}),
                )
            return self.s.crossref_query(query)
        if host == "export.arxiv.org":
            return self.s.arxiv_query(query)
        if host == "serpapi.com":
            return self.s.serpapi(query)
        row = self.s.store.get(schema.WEB, canonical_url(url))
        if row is None:
            return 404, "text/html", "<html><title>404</title></html>"
        return 200, row["content_type"], row["body"]


SIDRA_URL = "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000"
AGREG_URL = (
    "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/variaveis/"
    "6318?localidades=N6%5BN3%5B51%5D%5D"
)
TASKS = [
    {
        "id": "t1",
        "prompt": "p1",
        "ground_truth": "7851",
        "sources": [
            {
                "url": "https://pt.wikipedia.org/wiki/Celso_Jos%C3%A9_da_Costa",
                "note": "Celso José da Costa: nascimento em Congonhinhas (PR), 7 de abril de 1949",
            },
            {
                "url": SIDRA_URL,
                "note": "Congonhinhas (PR) — IBGE agregado 200, variável 93, período 2000: 7851 "
                "habitantes",
            },
        ],
    },
    {
        "id": "t2",
        "prompt": "p2",
        "ground_truth": "24495",
        "sources": [
            {
                "url": "https://api.crossref.org/works/10.1590/s0074-02762006000800014",
                "note": "registro Crossref (Memórias): 6 autores, páginas 477-486, publicado em 2006",
            },
            {
                "url": "https://arxiv.org/abs/1205.2469",
                "note": "artigo arXiv:1205.2469: primeira submissão (v1) em 11 de maio de 2012",
            },
            {
                "url": AGREG_URL,
                "note": "IBGE tabela 4714 (Censo 2022), municípios de Mato Grosso: ordenação por área "
                "— Cáceres (24495.510); Alta Floresta (8955.410)",
            },
        ],
    },
    {
        "id": "t3",
        "prompt": "p3",
        "ground_truth": "1",
        "sources": [
            {
                "url": "https://example.org/noticias/matematica-paranaense",
                "note": "notícia sobre o matemático",
            }
        ],
    },
]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("build")
    F.make_snapshot(root / "fixture")
    services = LocalServices(SnapshotStore(root / "fixture"))
    eval_path = root / "eval.jsonl"
    eval_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n")
    fake = FakeFetcher(services)
    # The real cached Fetcher, with only the network call replaced by the fake.
    fetcher = B.Fetcher(root / "cache", "x@y.z")
    fetcher._fetch = lambda url, params, **kw: fake.get(url, params, **kw)
    fetcher.requests = fake.requests
    args = argparse.Namespace(
        eval=str(eval_path),
        out=str(root / "out"),
        cache=str(root / "cache"),
        contact="x@y.z",
        offline=False,
        max_confounders=3,
        web_search="serpapi",
        harvest=[],
        harvest_web_search=0,
        drop_flagged=False,
        snapshot_date="2026-11-02",
        page_user_agent=None,
        limit_tasks=0,
        fetcher=fetcher,
    )
    import os

    os.environ["SERPAPI_API_KEY"] = "test"
    try:
        manifest = B.build(args)
    finally:
        os.environ.pop("SERPAPI_API_KEY", None)
    return root, manifest, fetcher, eval_path


def test_inventory_cli_lists_services(tmp_path, capsys):
    path = tmp_path / "eval.jsonl"
    path.write_text("\n".join(json.dumps(t) for t in TASKS) + "\n")
    assert B.main(["inventory", "--eval", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["requests_per_service"] == {
        "arxiv": 1,
        "crossref": 1,
        "ibge_agregados": 1,
        "ibge_sidra": 1,
        "web": 1,
        "wikipedia": 1,
    }
    assert report["ibge_tables"]["200"] == {
        "variables": ["93"],
        "periods": ["2000"],
        "levels": ["6"],
    }


def test_build_writes_a_valid_snapshot(built):
    from evidencequest.local.verify import verify_snapshot

    root, manifest, fetcher, _ = built
    out = root / "out"
    result = verify_snapshot(out)
    assert result["ok"], result["problems"]
    assert manifest["eval"]["tasks"] == 3 and manifest["snapshot_date"] == "2026-11-02"
    counts = manifest["rows_per_service"]
    assert counts["wikipedia"] >= 3 and counts["crossref"] >= 1 and counts["arxiv"] == 1
    assert counts["ibge_sidra"] >= 3 and counts["ibge_localidades"] == 3
    # The gold pages were fetched as the tools see them (MediaWiki info/extracts + HTML).
    assert any("prop=info" in r and "Celso" in r for r in fetcher.requests)
    assert any("prop=extracts" in r for r in fetcher.requests)


def test_provenance_roles_and_golden_samples(built):
    import pyarrow.parquet as pq

    out = built[0] / "out"
    prov = pq.read_table(out / schema.PROVENANCE_FILE).to_pylist()
    roles = {p["role"] for p in prov}
    assert {"gold", "confounder", "bulk"} <= roles
    gold_keys = {p["request_key"] for p in prov if p["role"] == "gold"}
    assert "pt:Celso José da Costa" in gold_keys and "10.1590/s0074-02762006000800014" in gold_keys
    golden = pq.read_table(out / schema.GOLDEN_FILE).to_pylist()
    kinds = {g["kind"] for g in golden}
    assert kinds == {"source", "error_probe"}
    assert {g["url"] for g in golden if g["kind"] == "source"} == {SIDRA_URL, AGREG_URL}
    # error probes are stored with the probed value replaced by the placeholder
    store = SnapshotStore(out)
    probe = store.get(schema.IBGE_SIDRA, "error:unknown_table")
    assert probe is not None and "{{VALUE}}" in probe["body"]


def test_snapshot_rows_carry_no_role(built):
    import pyarrow.parquet as pq

    names = pq.read_schema(built[0] / "out" / schema.SNAPSHOT_FILE).names
    assert "role" not in names and "task_ids" not in names


def test_built_snapshot_derives_every_task(built):
    from evidencequest.local.verify import verify_tasks

    root, _m, _f, eval_path = built
    report = verify_tasks(root / "out", eval_path)
    bad = [s for t in report["tasks"] for s in t["sources"] if s["status"] != "ok"]
    assert report["tasks_ok"] == 3, bad
    assert report["golden"]["compared"] == 2 and report["golden"]["mismatches"] == []


def test_rebuild_from_cache_is_offline_and_identical(built, tmp_path):
    from evidencequest.local.runtime import block_outbound_network

    root, manifest, _f, eval_path = built
    args = argparse.Namespace(
        eval=str(eval_path),
        out=str(tmp_path / "again"),
        cache=str(root / "cache"),
        contact="",
        offline=True,
        max_confounders=3,
        web_search="serpapi",
        harvest=[],
        harvest_web_search=0,
        drop_flagged=False,
        snapshot_date="2026-11-02",
        page_user_agent=None,
        limit_tasks=0,
        fetcher=None,
    )
    import os

    os.environ["SERPAPI_API_KEY"] = "test"
    try:
        with block_outbound_network():
            again = B.build(args)
    finally:
        os.environ.pop("SERPAPI_API_KEY", None)
    for name in (schema.SNAPSHOT_FILE, schema.PROVENANCE_FILE, schema.GOLDEN_FILE):
        assert again["files"][name]["sha256"] == manifest["files"][name]["sha256"], name
    # A request that was never cached fails loudly instead of going online.
    with pytest.raises(B.OfflineCacheMiss):
        B.Fetcher(root / "cache", "", offline=True).get("https://new.example/x")


def test_leak_scan_flags_confounders_containing_task_values():
    collector = B.Collector()
    from evidencequest.local import rows as R

    gold = R.web_row("https://a.org/x", 200, "text/html", "<p>gold 7.851 hab</p>")
    leaky = R.web_row("https://b.org/y", 200, "text/html", "<p>tem 7.851 habitantes</p>")
    clean = R.web_row("https://c.org/z", 200, "text/html", "<p>tem 7 mil habitantes</p>")
    collector.add(gold, "gold", ["t1"])
    collector.add(leaky, "confounder", ["t1"])
    collector.add(clean, "confounder", ["t1"])
    flags = B.leak_scan(collector, {"t1": {"ground_truth": "7851", "sources": []}})
    assert [f["request_key"] for f in flags] == [leaky["request_key"]]
    prov = {p["request_key"]: p for p in collector.provenance.values()}
    assert prov[leaky["request_key"]]["leak_flag"] and not prov[clean["request_key"]]["leak_flag"]


def test_task_values_skip_codes_years_and_small_numbers():
    task = {
        "ground_truth": "42",
        "sources": [{"note": "IBGE agregado 200, variável 93, período 2000: 76.058 habitantes"}],
    }
    values = B.task_values(task)
    assert "76058" in values and "76.058" in values
    assert "2000" not in values and "42" not in values


def test_harvest_requests_parses_tool_calls(tmp_path):
    path = tmp_path / "tool_calls.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(c)
            for c in [
                {"id": "a", "arguments": "print(visit_webpage(url='https://x.org/p'))"},
                {
                    "id": "b",
                    "arguments": "r = wikipedia_search(query=\"Irati\")\nweb_search('foo bar')",
                },
                {
                    "id": "c",
                    "arguments": "crossref_search(doi='10.1/X')\narxiv_search('1205.2469v1')",
                },
            ]
        )
        + "\n"
    )
    found = B.harvest_requests([str(path)])
    assert found["visit_webpage"] == [("https://x.org/p", "a")]
    assert found["wikipedia_search"] == [("Irati", "b")]
    assert found["web_search"] == [("foo bar", "b")]
    assert found["crossref_doi"] == [("10.1/X", "c")]
    assert found["arxiv_id"] == [("1205.2469v1", "c")]


def test_cached_fetcher_round_trip(tmp_path, monkeypatch):
    fetcher = B.Fetcher(tmp_path, "x@y.z")
    calls = []

    def fake_fetch(url, params, **kw):
        calls.append(url)
        return B.Fetched(url, 200, "text/plain", "body", "2026-11-01T00:00:00+00:00")

    monkeypatch.setattr(fetcher, "_fetch", fake_fetch)
    assert fetcher.get("https://x.org", {"a": 1}).text == "body"
    assert fetcher.get("https://x.org", {"a": 1}).text == "body"
    assert calls == ["https://x.org"]
    offline = B.Fetcher(tmp_path, "x@y.z", offline=True)
    assert offline.get("https://x.org", {"a": 1}).text == "body"
    with pytest.raises(B.OfflineCacheMiss):
        offline.get("https://x.org", {"a": 2})


class _DownSession:
    """A `requests.Session` stand-in: servicodados never answers, the rest is the fixture."""

    def __init__(self, fake: FakeFetcher, down: str = "servicodados.ibge.gov.br"):
        self.fake = fake
        self.down = down
        self.down_calls = 0

    def request(self, method, url, params=None, json=None, headers=None, timeout=None):
        import requests

        if urllib.parse.urlsplit(url).netloc == self.down:
            self.down_calls += 1
            raise requests.ConnectTimeout(f"{self.down}: connect timed out")
        got = self.fake.get(url, params)
        return types.SimpleNamespace(
            status_code=got.status,
            headers={"Content-Type": got.content_type},
            url=got.url,
            text=got.text,
        )


@pytest.fixture(scope="module", params=["auto", "sidra"])
def built_down(request, tmp_path_factory):
    import os
    import time

    root = tmp_path_factory.mktemp(f"down_{request.param}")
    F.make_snapshot(root / "fixture")
    services = LocalServices(SnapshotStore(root / "fixture"))
    eval_path = root / "eval.jsonl"
    eval_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in TASKS) + "\n")
    fake = FakeFetcher(services)
    fetcher = B.Fetcher(root / "cache", "x@y.z")
    session = _DownSession(fake)
    fetcher._session = session
    args = argparse.Namespace(
        eval=str(eval_path),
        out=str(root / "out"),
        cache=str(root / "cache"),
        contact="x@y.z",
        offline=False,
        max_confounders=3,
        web_search="serpapi",
        harvest=[],
        harvest_web_search=0,
        drop_flagged=False,
        snapshot_date="2026-11-02",
        page_user_agent=None,
        limit_tasks=0,
        ibge_source=request.param,
        skip_host=[],
        fetcher=fetcher,
    )
    saved = B.time, B.DEFAULT_INTERVAL
    # No back-off sleeps or per-host spacing in the test.
    B.time = types.SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None)
    B.DEFAULT_INTERVAL = 0.0
    os.environ["SERPAPI_API_KEY"] = "test"
    try:
        manifest = B.build(args)
    finally:
        os.environ.pop("SERPAPI_API_KEY", None)
        B.time, B.DEFAULT_INTERVAL = saved
    return request.param, root, manifest, session, eval_path


def test_servicodados_down_does_not_abort_the_build(built_down):
    from evidencequest.local.verify import verify_snapshot

    mode, root, manifest, session, _ = built_down
    assert verify_snapshot(root / "out")["ok"]
    ibge = manifest["ibge"]
    assert ibge["source"] == mode and ibge["agregados_source"] == "derived_from_sidra"
    assert sorted(ibge["localidades_derived"]) == [
        "localidades/estados",
        "localidades/municipios",
        "localidades/municipios?view=nivelado",
    ]
    assert ibge["golden_samples_skipped"] == 1
    assert len(ibge["error_probes_skipped"]) == 3
    # auto: the circuit breaker gives up after `down_after` silent attempts;
    # sidra: the host is never contacted at all.
    assert session.down_calls == (3 if mode == "auto" else 0)
    review = (root / "out" / "build_review.md").read_text()
    assert "derived from SIDRA" in review


def test_servicodados_down_still_derives_every_task(built_down):
    from evidencequest.local.verify import verify_tasks

    _mode, root, _m, _s, eval_path = built_down
    report = verify_tasks(root / "out", eval_path)
    bad = [s for t in report["tasks"] for s in t["sources"] if s["status"] != "ok"]
    assert report["tasks_ok"] == 3, bad
    # Only the SIDRA source has a live golden sample to compare with.
    assert report["golden"]["compared"] == 1 and report["golden"]["mismatches"] == []


def test_derived_agregados_rows_match_the_live_layout(built_down):
    import pyarrow.parquet as pq

    _mode, root, _m, _s, _e = built_down
    store = SnapshotStore(root / "out")
    for (table, variable), spec in F.TABLES.items():
        for period in spec[3]:
            row = store.get(schema.IBGE_AGREGADOS, B.agregados_bulk_key(table, 6, variable, period))
            assert row is not None, (table, variable, period)
            assert json.loads(row["body"]) == F.agregados_body(table, variable, period)
    prov = pq.read_table(root / "out" / schema.PROVENANCE_FILE).to_pylist()
    notes = [p["note"] for p in prov if p["service"] == schema.IBGE_AGREGADOS]
    assert notes and all(n.startswith("derived from SIDRA") for n in notes)
    nivelado = json.loads(
        store.get(schema.IBGE_LOCALIDADES, "localidades/municipios?view=nivelado")["body"]
    )
    expected = {m["municipio-id"]: m for m in F.localidades_nivelado()}
    assert {m["municipio-id"] for m in nivelado} == set(expected)
    for m in nivelado:
        assert {k: m[k] for k in expected[m["municipio-id"]]} == expected[m["municipio-id"]]
    estados = json.loads(store.get(schema.IBGE_LOCALIDADES, "localidades/estados")["body"])
    assert (
        len(estados) == 27
        and {"id": 51, "sigla": "MT"}.items()
        <= next(e for e in estados if e["sigla"] == "MT").items()
    )


def test_derived_localidades_are_served(built_down):
    _mode, root, *_ = built_down
    services = LocalServices(SnapshotStore(root / "out"))
    status, _ct, body = services.ibge.localidades("localidades/estados/MT/municipios", {})
    assert status == 200
    assert {m["nome"] for m in json.loads(body)} == {
        n for n, uf in F.MUNICIPIOS.values() if uf == "MT"
    }
    status, _ct, body = services.ibge.localidades("localidades/municipios/4106001", {})
    assert json.loads(body)["nome"] == "Congonhinhas"


def test_sidra_dimensions_follow_the_header():
    rows = F.sidra_rows("4714", "93", "2022")
    assert B.sidra_dimensions(rows) == {"locality": "1", "variable": "2", "period": "3"}
    swap = {"D1": "D3", "D3": "D1"}

    def swapped(row):
        return {swap.get(k[:2], k[:2]) + k[2:] if k[:2] in swap else k: v for k, v in row.items()}

    reordered = [swapped(r) for r in rows]
    assert B.sidra_dimensions(reordered) == {"locality": "3", "variable": "2", "period": "1"}
    assert B.sidra_to_agregados(reordered) == F.agregados_body("4714", "93", "2022")
    assert B.sidra_to_agregados([]) == []


def test_fetcher_circuit_breaker_and_skip_hosts(tmp_path, monkeypatch):
    fetcher = B.Fetcher(tmp_path, "x@y.z", down_after=2, retries=3)
    monkeypatch.setattr(B.time, "sleep", lambda _s: None)
    session = _DownSession(FakeFetcher(None), down="dead.example")
    fetcher._session = session
    with pytest.raises(B.HostUnavailable):
        fetcher.get("https://dead.example/a")
    assert session.down_calls == 2 and not fetcher.available("https://dead.example/x")
    with pytest.raises(B.HostUnavailable):
        fetcher.get("https://dead.example/b")
    assert session.down_calls == 2  # no new attempt once the host is down
    # Skipped hosts are never contacted, not even from the cache.
    monkeypatch.setattr(
        fetcher, "_fetch", lambda url, params, **kw: B.Fetched(url, 200, "t", "x", "now")
    )
    assert fetcher.get("https://ok.example/c").text == "x"
    fetcher.skip_hosts.add("ok.example")
    with pytest.raises(B.HostUnavailable):
        fetcher.get("https://ok.example/c")
    assert issubclass(B.OfflineCacheMiss, B.FetchError)


def test_rebuild_after_outage_is_offline_and_identical(built_down, tmp_path):
    import os

    from evidencequest.local.runtime import block_outbound_network

    mode, root, manifest, _s, eval_path = built_down
    args = argparse.Namespace(
        eval=str(eval_path),
        out=str(tmp_path / "again"),
        cache=str(root / "cache"),
        contact="",
        offline=True,
        max_confounders=3,
        web_search="serpapi",
        harvest=[],
        harvest_web_search=0,
        drop_flagged=False,
        snapshot_date="2026-11-02",
        page_user_agent=None,
        limit_tasks=0,
        ibge_source=mode,
        skip_host=[],
        fetcher=None,
    )
    os.environ["SERPAPI_API_KEY"] = "test"
    try:
        with block_outbound_network():
            again = B.build(args)
    finally:
        os.environ.pop("SERPAPI_API_KEY", None)
    for name in (schema.SNAPSHOT_FILE, schema.PROVENANCE_FILE, schema.GOLDEN_FILE):
        assert again["files"][name]["sha256"] == manifest["files"][name]["sha256"], name
    assert again["ibge"]["agregados_source"] == "derived_from_sidra"


def _ddg_cache(fetcher, query, results):
    path = fetcher._key("ddgs", {"q": query, "region": "br-pt"}, "DDGS", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results), encoding="utf-8")


def _serp_builder(tmp_path, budget, key="k1", status=200):
    fetcher = B.Fetcher(tmp_path / "cache", "x@y.z")
    calls = []

    def fake_fetch(url, params, **kw):
        calls.append(params["q"])
        body = {"organic_results": [{"title": "G", "link": f"https://g.example/{params['q']}"}]}
        if status != 200:
            body = {"error": "Your account has run out of searches."}
        live_url = url + "?" + urllib.parse.urlencode(params)  # like response.url
        return B.Fetched(live_url, status, "application/json", json.dumps(body), F.FETCHED)

    fetcher._fetch = fake_fetch
    builder = B.Builder(
        fetcher, B.Collector(), web_search="ddg", serpapi_key=key, serpapi_fallback=budget
    )
    return fetcher, builder, calls


def test_serpapi_fallback_only_for_empty_ddg_queries_within_budget(tmp_path):
    fetcher, builder, calls = _serp_builder(tmp_path, budget=2)
    _ddg_cache(fetcher, "found", [{"title": "D", "link": "https://d.example", "snippet": ""}])
    for q in ("q1", "q2", "q3"):
        _ddg_cache(fetcher, q, [])
    assert builder.web_results("found")[0]["link"] == "https://d.example"
    got = {q: builder.web_results(q) for q in ("q1", "q2", "q3")}
    assert calls == ["q1", "q2"] and got["q3"] == []
    assert got["q1"][0]["link"] == "https://g.example/q1"
    assert builder.search_stats["serpapi_fallback_skipped"] == 1

    # Next run (another key, same budget): q1/q2 come from the cache for free, q3 is asked.
    _f, again, calls2 = _serp_builder(tmp_path, budget=2, key="k2")
    for q in ("q1", "q2", "q3"):
        assert again.web_results(q)
    assert calls2 == ["q3"] and again.search_stats["serpapi_fallback_cached"] == 2
    # The API key never ends up in the cache files.
    assert not any("k1" in p.read_text() for p in (tmp_path / "cache").rglob("*.json"))


def test_serpapi_errors_are_not_cached_and_stop_the_fallback(tmp_path):
    fetcher, builder, calls = _serp_builder(tmp_path, budget=5, status=429)
    for q in ("a", "b"):
        _ddg_cache(fetcher, q, [])
    assert builder.web_results("a") == [] and builder.web_results("b") == []
    assert calls == ["a"]  # gave up after the 'out of searches' answer
    assert not fetcher.cached("https://serpapi.com/search.json", builder._serpapi_params("a"))
