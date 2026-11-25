"""Tests for local mode: canonicalization, BM25, store, IBGE slicing, services, server."""

from __future__ import annotations

import json
import sys
import urllib.parse
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("fastapi")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import local_fixture as F  # noqa: E402

from evidencequest.local import schema  # noqa: E402
from evidencequest.local.bm25 import BM25Index, tokenize  # noqa: E402
from evidencequest.local.canon import (  # noqa: E402
    canonical_arxiv_id,
    canonical_doi,
    canonical_url,
    classify_url,
    wiki_key,
)
from evidencequest.local.services import LocalServices  # noqa: E402
from evidencequest.local.store import SnapshotError, SnapshotStore  # noqa: E402


@pytest.fixture(scope="module")
def snapshot_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("snapshot")
    F.make_snapshot(path)
    return path


@pytest.fixture(scope="module")
def services(snapshot_dir):
    return LocalServices(SnapshotStore(snapshot_dir))


@pytest.mark.parametrize(
    "variant",
    [
        "https://pt.wikipedia.org/wiki/Celso_Jos%C3%A9_da_Costa",
        "http://pt.wikipedia.org/wiki/Celso_José_da_Costa",
        "https://pt.m.wikipedia.org/wiki/Celso José da Costa#Biografia",
        "https://www.pt.wikipedia.org/wiki/celso_José_da_Costa?utm_source=x",
    ],
)
def test_canonical_url_folds_equivalent_spellings(variant):
    assert canonical_url(variant) == canonical_url(
        "https://pt.wikipedia.org/wiki/Celso_José_da_Costa"
    )


def test_canonical_url_sorts_query_and_keeps_meaningful_params():
    a = canonical_url("https://ex.org/p?b=2&a=1&fbclid=zz")
    assert a == canonical_url("https://EX.org:443/p?a=1&b=2")
    assert a != canonical_url("https://ex.org/p?a=1&b=3")


def test_exact_keys():
    assert canonical_doi("https://doi.org/10.1590/S0074-02762006000800014") == (
        "10.1590/s0074-02762006000800014"
    )
    assert canonical_doi("doi:10.1590/ABC") == "10.1590/abc"
    assert canonical_arxiv_id("arXiv:1205.2469v3") == "1205.2469"
    assert canonical_arxiv_id("https://arxiv.org/abs/1205.2469v1") == "1205.2469"
    assert wiki_key("pt", "irati_(Paraná)") == "pt:Irati (Paraná)"


def test_classify_url_routes_hosts_to_services():
    assert classify_url("https://pt.wikipedia.org/wiki/Irati") == (schema.WIKIPEDIA, "pt:Irati")
    assert classify_url("https://api.crossref.org/works/10.1590/ABC")[0] == schema.CROSSREF
    assert classify_url("https://arxiv.org/abs/1601.07960") == (schema.ARXIV, "1601.07960")
    assert classify_url("https://apisidra.ibge.gov.br/values/t/200/n6/1/v/93/p/2000") == (
        schema.IBGE_SIDRA,
        "t/200/n6/1/v/93/p/2000",
    )
    service, key = classify_url(
        "https://servicodados.ibge.gov.br/api/v3/agregados/200/periodos/2000/variaveis/93"
        "?localidades=N6%5B1200708%5D"
    )
    assert service == schema.IBGE_AGREGADOS
    assert key.startswith("agregados/200/periodos/2000/variaveis/93?localidades=N6")
    assert classify_url("https://example.org/a")[0] == schema.WEB


def test_tokenizer_folds_accents_and_drops_stopwords():
    assert tokenize("População da São Paulo") == ["populacao", "paulo"]


def test_bm25_is_deterministic_and_breaks_ties_by_doc_id():
    def build(order):
        index = BM25Index()
        for doc in order:
            index.add(doc, "", "censo municipio populacao")
        return index.finalize()

    first = build(["b", "a", "c"]).search("censo")
    second = build(["c", "b", "a"]).search("censo")
    assert first == second
    assert [d for d, _ in first] == ["a", "b", "c"]


def test_bm25_threshold_and_no_match():
    index = BM25Index()
    index.add("x", "Irati", "município do Paraná")
    index.add("y", "Xapuri", "município do Acre")
    index.finalize()
    assert index.search("Irati Paraná")[0][0] == "x"
    assert index.search("inexistente") == []
    assert index.search("Irati", min_score=1e9) == []


def test_store_lookup_and_summary(snapshot_dir):
    store = SnapshotStore(snapshot_dir)
    assert store.get(schema.CROSSREF, "10.1590/s0074-02762006000800014") is not None
    assert store.get(schema.CROSSREF, "10.0/none") is None
    summary = store.summary()
    assert summary["snapshot_date"] == F.SNAPSHOT_DATE
    assert summary["snapshot_sha256"] == schema.sha256_file(snapshot_dir / schema.SNAPSHOT_FILE)


def test_store_rejects_modified_snapshot(tmp_path):
    F.make_snapshot(tmp_path)
    with open(tmp_path / schema.SNAPSHOT_FILE, "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(SnapshotError, match="sha256"):
        SnapshotStore(tmp_path)


def test_snapshot_files_are_byte_reproducible(tmp_path):
    first = F.make_snapshot(tmp_path / "a")
    second = F.make_snapshot(tmp_path / "b")
    for name in (schema.SNAPSHOT_FILE, schema.PROVENANCE_FILE, schema.GOLDEN_FILE):
        assert first["files"][name]["sha256"] == second["files"][name]["sha256"]


def test_serving_path_never_reads_provenance(tmp_path):
    """The server works with provenance/golden removed, and its code never names them."""
    F.make_snapshot(tmp_path)
    (tmp_path / schema.PROVENANCE_FILE).unlink()
    (tmp_path / schema.GOLDEN_FILE).unlink()
    services = LocalServices(SnapshotStore(tmp_path))
    assert services.serpapi({"q": "matemático superfície"})[0] == 200
    package = Path(schema.__file__).parent
    forbidden = {"PROVENANCE_FILE", "GOLDEN_FILE", "provenance.parquet", "golden.parquet"}
    for module in ("store.py", "services.py", "ibge.py", "server.py", "bm25.py", "canon.py"):
        assert not (_code_identifiers(package / module) & forbidden), module


def _code_identifiers(path: Path) -> set[str]:
    """Names, attributes and string constants of a module, docstrings excluded."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ):
            out.add(node.value)
    return out


def test_sidra_single_locality_matches_golden_sample(services, snapshot_dir):
    import pyarrow.parquet as pq

    golden = pq.read_table(snapshot_dir / schema.GOLDEN_FILE).to_pylist()[0]
    status, _ctype, body = services.ibge.sidra("t/200/n6/4106001/v/93/p/2000")
    assert status == 200
    assert json.loads(body) == json.loads(golden["body"])


def test_sidra_state_filter_and_multiple_variables(services):
    status, _ctype, body = services.ibge.sidra("t/4714/n6/in n3 51/v/614,6318/p/2022")
    rows = json.loads(body)
    assert status == 200 and rows[0]["D1C"] == "Município (Código)"
    assert {r["D1C"] for r in rows[1:]} == {"5100250", "5102504"}
    assert {r["D2C"] for r in rows[1:]} == {"614", "6318"}
    assert all(r["D1N"].endswith(" - MT") for r in rows[1:])


def test_sidra_errors_use_captured_probe_or_default(services):
    status, ctype, body = services.ibge.sidra("t/9999/n6/all/v/93/p/2000")
    assert (status, body) == (400, "Tabela 9999 não encontrada.") and ctype.startswith("text/")
    assert services.ibge.sidra("t/200/n6/all/v/93/p/1950")[0] == 400
    assert services.ibge.sidra("t/200/n6/all/v/12345/p/2000")[0] == 400


def test_sidra_period_selectors(services):
    rows = json.loads(services.ibge.sidra("t/200/n6/1200708/v/93/p/all")[2])[1:]
    assert [r["D3C"] for r in rows] == ["1991", "2000"]
    last = json.loads(services.ibge.sidra("t/200/n6/1200708/v/93/p/last")[2])[1:]
    assert [r["D3C"] for r in last] == ["2000"]
    ranged = json.loads(services.ibge.sidra("t/200/n6/1200708/v/93/p/1990-2001")[2])[1:]
    assert len(ranged) == 2
    no_header = json.loads(services.ibge.sidra("t/200/n6/1200708/v/93/p/2000/h/n")[2])
    assert no_header[0]["V"] == "11956"


def test_agregados_merges_periods_and_filters_by_state(services):
    status, _ctype, body = services.ibge.agregados(
        "agregados/200/periodos/1991|2000/variaveis/93", {"localidades": "N6[N3[12]]"}
    )
    data = json.loads(body)
    series = data[0]["resultados"][0]["series"]
    assert status == 200 and [s["localidade"]["id"] for s in series] == ["1200401", "1200708"]
    assert series[1]["serie"] == {"1991": "8907", "2000": "11956"}


def test_agregados_unknown_table_and_empty_selection(services):
    assert services.ibge.agregados("agregados/9999/periodos/2000/variaveis/93", {})[0] == 500
    status, _c, body = services.ibge.agregados(
        "agregados/200/periodos/2000/variaveis/93", {"localidades": "N6[9999999]"}
    )
    assert status == 200 and json.loads(body)[0]["resultados"][0]["series"] == []


def test_localidades_endpoints(services):
    rows = json.loads(services.ibge.localidades("localidades/municipios", {"view": "nivelado"})[2])
    assert {r["municipio-nome"] for r in rows} >= {"Irati", "Xapuri"}
    one = json.loads(services.ibge.localidades("localidades/municipios/4110706", {})[2])
    assert one["nome"] == "Irati"
    by_state = json.loads(services.ibge.localidades("localidades/estados/MT/municipios", {})[2])
    assert {r["nome"] for r in by_state} == {"Cáceres", "Alta Floresta"}


def test_serpapi_results_and_native_empty_response(services):
    data = json.loads(services.serpapi({"q": "Congonhinhas panorama IBGE"})[2])
    first = data["organic_results"][0]
    assert first["link"].startswith("https://www.ibge.gov.br/")
    assert first["snippet"] == "Congonhinhas, Paraná: panorama do município no portal do IBGE."
    empty = json.loads(services.serpapi({"q": "zzzz qqqq"})[2])
    assert "organic_results" not in empty
    assert empty["search_information"]["organic_results_state"] == "Fully empty"


def test_wikipedia_titles_redirects_and_missing(services):
    data = json.loads(
        services.wikipedia_api(
            "pt", {"action": "query", "prop": "extracts", "titles": "Irati (PR)", "redirects": "1"}
        )[2]
    )
    assert data["query"]["redirects"] == [{"from": "Irati (PR)", "to": "Irati (Paraná)"}]
    page = next(iter(data["query"]["pages"].values()))
    assert page["title"] == "Irati (Paraná)" and "Centro-Sul" in page["extract"]
    missing = json.loads(
        services.wikipedia_api("pt", {"action": "query", "prop": "info", "titles": "Nada Aqui"})[2]
    )
    assert missing["query"]["pages"]["-1"]["missing"] == ""
    empty = json.loads(
        services.wikipedia_api("pt", {"action": "query", "list": "search", "srsearch": "zzqq"})[2]
    )
    assert empty["query"]["search"] == [] and empty["query"]["searchinfo"]["totalhits"] == 0
    os_empty = json.loads(
        services.wikipedia_api("pt", {"action": "opensearch", "search": "Zzq"})[2]
    )
    assert os_empty == ["Zzq", [], [], []]


def test_crossref_doi_query_and_misses(services):
    assert services.crossref_work("10.1590/S0074-02762006000800014")[0] == 200
    assert services.crossref_work("10.0/none") == (
        404,
        "text/plain; charset=utf-8",
        "Resource not found.",
    )
    data = json.loads(
        services.crossref_query({"query.bibliographic": "dengue mice morphological"})[2]
    )
    assert data["message"]["items"][0]["DOI"] == "10.1590/S0074-02762006000800014"
    none = json.loads(services.crossref_query({"query.bibliographic": "xyzzy"})[2])
    assert none["message"]["items"] == [] and none["message"]["total-results"] == 0


def test_arxiv_fielded_and_boolean_queries(services):
    def count(query):
        body = services.arxiv_query({"search_query": query, "max_results": "10"})[2]
        return body.count("<entry")

    assert count('ti:"stochastic resonance"') == 1
    assert count("au:Laio AND cat:q-bio.PE") == 1
    assert count("au:Laio ANDNOT cat:nlin.PS") == 0
    assert count('ti:"quantum gravity"') == 0
    by_id = services.arxiv_query({"id_list": "1205.2469v1"})[2]
    assert "<opensearch:totalResults>1</opensearch:totalResults>" in by_id


def test_fetch_routes_api_hosts_and_misses(services):
    status, ctype, body = services.fetch(
        "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000"
    )
    assert status == 200 and ctype.startswith("text/markdown") and "7851" in body
    assert services.fetch("https://nowhere.example/page")[0] == 404
    assert services.fetch("https://apisidra.ibge.gov.br/values/t/9999/n6/all/v/1/p/1")[0] == 400


def test_server_routes(snapshot_dir):
    from fastapi.testclient import TestClient

    from evidencequest.local.server import create_app

    client = TestClient(create_app(snapshot_dir))
    health = client.get("/healthz").json()
    assert health["status"] == "ok" and health["snapshot_date"] == F.SNAPSHOT_DATE
    assert client.get("/serpapi/search.json", params={"q": "Congonhinhas"}).status_code == 200
    assert "organic" in client.post("/serper/search", json={"q": "Congonhinhas"}).json()
    assert client.get("/web/fetch", params={"url": "https://nowhere.example"}).status_code == 404
    wiki = client.get("/wikipedia/pt/w/api.php", params={"action": "opensearch", "search": "Ira"})
    assert wiki.json()[1][0] == "Irati"
    assert (
        client.get("/arxiv/api/query", params={"id_list": "1205.2469"})
        .headers["content-type"]
        .startswith("application/atom+xml")
    )
    assert client.get("/sidra/values/t/200/n6/4106001/v/93/p/2000").status_code == 200
    assert client.get("/sidra/values/t/4714/n6/in%20n3%2051/v/614/p/2022").status_code == 200
    agreg = client.get(
        "/ibge/api/v3/agregados/200/periodos/2000/variaveis/93",
        params={"localidades": "N6[1200708]"},
    )
    assert agreg.json()[0]["resultados"][0]["series"][0]["serie"] == {"2000": "11956"}
    assert client.get("/ibge/api/v1/localidades/municipios/1200708").json()["nome"] == "Xapuri"
    assert client.get("/crossref/works/10.1590/s0074-02762006000800014").status_code == 200
    assert client.get("/crossref/works/10.0/none").text == "Resource not found."
    assert client.get("/crossref/works", params={"query": "dengue"}).json()["status"] == "ok"


def test_require_local_extra_names_the_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "uvicorn":
            raise ImportError("no uvicorn")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(schema.LocalExtraMissingError, match=r"\.\[local\]"):
        schema.require_local_extra("uvicorn")


def test_cli_verify_files_and_tasks(snapshot_dir, tmp_path, capsys):
    from evidencequest.local import cli

    assert cli.main(["verify", "--data", str(snapshot_dir)]) == 0
    assert "Snapshot files: OK" in capsys.readouterr().out

    tampered = tmp_path / "tampered"
    F.make_snapshot(tampered)
    with open(tampered / schema.PROVENANCE_FILE, "ab") as fh:
        fh.write(b"x")
    assert cli.main(["verify", "--data", str(tampered)]) == 1
    assert "provenance.parquet: sha256" in capsys.readouterr().out

    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "id": "t1",
                "ground_truth": "7851",
                "sources": [
                    {
                        "url": "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000",
                        "note": "IBGE agregado 200, variável 93, período 2000: 7851 habitantes",
                    },
                    {
                        "url": "https://pt.wikipedia.org/wiki/Celso_José_da_Costa",
                        "note": "nascimento em Congonhinhas (PR), 7 de abril de 1949",
                    },
                ],
            }
        )
        + "\n"
    )
    report = tmp_path / "report.json"
    code = cli.main(
        [
            "verify",
            "--data",
            str(snapshot_dir),
            "--tasks",
            "--eval",
            str(eval_path),
            "--report",
            str(report),
        ]
    )
    assert code == 0, capsys.readouterr().out
    assert json.loads(report.read_text())["tasks_ok"] == 1
    assert report.with_suffix(".md").exists()


def test_cli_verify_tasks_reports_underivable_sources(snapshot_dir, tmp_path, capsys):
    from evidencequest.local import cli

    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "id": "t9",
                "ground_truth": "1",
                "sources": [
                    {"url": "https://pt.wikipedia.org/wiki/Página_Ausente", "note": "x"},
                    {
                        "url": "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000",
                        "note": "período 2000: 9999 habitantes",
                    },
                ],
            }
        )
        + "\n"
    )
    assert (
        cli.main(["verify", "--data", str(snapshot_dir), "--tasks", "--eval", str(eval_path)]) == 2
    )
    out = capsys.readouterr().out
    assert "0/1" in out and "missing" in out and "values_not_found" in out


def test_cli_inventory_on_the_real_dataset(capsys):
    from evidencequest.local import cli

    eval_path = Path(__file__).resolve().parents[1] / "data" / "eval.jsonl"
    assert cli.main(["inventory", "--eval", str(eval_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tasks"] >= 100
    assert set(report["requests_per_service"]) <= set(schema.SERVICES)
    assert "4714" in report["ibge_tables"]


def test_note_expectations_skip_thresholds_and_computed_values():
    from evidencequest.local.verify import note_expectations

    assert (
        note_expectations("IBGE agregado 200 (1991), municípios de MT: filtro ≥ 50000 habitantes")
        == []
    )
    assert note_expectations("municípios do AP: menos de 10.000 hab. = Pracuúba (3.803)") == [
        "num:3803"
    ]
    assert note_expectations("Amapá (AP): 8.454,847 km²; soma dos seis = 29.892,237 km²") == [
        "num:8454.847"
    ]
    assert note_expectations("o de maior área com menos de 5.000 habitantes") == []


def test_ambiguous_dotted_numbers_match_both_readings():
    from evidencequest.local.verify import _satisfied

    # SIDRA prints decimals with a dot ("914.722"); pt-BR notes use a comma ("914,722").
    assert _satisfied("num:914.722", '{"V": "914.722"}')
    assert _satisfied("num:914722", "914.722 habitantes")
    assert not _satisfied("num:914.722", "1.914.722")


def test_verify_accepts_values_held_by_another_source_of_the_task(snapshot_dir, tmp_path):
    from evidencequest.local.verify import verify_tasks

    eval_path = tmp_path / "eval.jsonl"
    sidra = "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000"
    eval_path.write_text(
        json.dumps(
            {
                "id": "t8",
                "ground_truth": "7851",
                "sources": [
                    {
                        "url": "https://pt.wikipedia.org/wiki/Celso_Jos%C3%A9_da_Costa",
                        # 7851 is not in the article but in the SIDRA source below.
                        "note": "Celso José da Costa: nascimento em Congonhinhas (7851 hab.)",
                    },
                    {"url": sidra, "note": "Congonhinhas, período 2000: 7851 habitantes"},
                ],
            }
        )
        + "\n"
    )
    report = verify_tasks(snapshot_dir, eval_path)
    first = report["tasks"][0]["sources"][0]
    assert report["tasks_ok"] == 1, report["tasks"]
    assert first["status"] == "ok" and "other sources" in first["detail"]
    assert "visit_webpage" in " ".join(first["tool_calls"])  # full article also checked
    assert "output" not in first


def test_dates_match_through_markdown_links():
    from evidencequest.local.verify import _satisfied

    page = "Qorpo Santo ([Triunfo](/wiki/Triunfo), [19 de abril](/wiki/19_de_abril) de [1829](/wiki/1829))"
    assert _satisfied("date:1829-04-19|19 de abril de 1829", page)
    assert _satisfied("date:1900-05-01|1 de maio de 1900", "nasceu em 1.º de maio de 1900")
    assert not _satisfied("date:1829-04-20|20 de abril de 1829", page)


def test_dates_tolerate_how_articles_write_them():
    from evidencequest.local.verify import _satisfied

    # Verbatim leads of the pt.wikipedia extracts stored in the snapshot.
    qorpo = "Qorpo Santo (Triunfo, 19 de abril 1829 — Porto Alegre, 1 de maio de 1883)"
    marcal = "Marçal Aquino (Amparo, 28 de janeiro de1958) é um jornalista"
    assert _satisfied("date:1829-04-19|19 de abril de 1829", qorpo)
    assert _satisfied("date:1958-01-28|28 de janeiro de 1958", marcal)
    assert _satisfied("date:1883-05-01|1 de maio de 1883", qorpo)
    assert not _satisfied("date:1829-04-09|9 de abril de 1829", qorpo)
    assert not _satisfied("date:1958-01-28|28 de janeiro de 1958", "28 de janeiro de 19580")


def test_web_search_lists_wikipedia_articles_blocked_for_visit_webpage(tmp_path):
    from evidencequest.local import rows as R

    blocked = "Please set a user-agent and respect our robot policy https://w.wiki/4wJS.\n"
    rows, prov, golden = F.build_rows()
    extra = []
    for pageid, title, text in (
        (901, "Qorpo Santo", "Qorpo Santo (Triunfo, 19 de abril 1829) foi um dramaturgo gaúcho."),
        (902, "Marçal Aquino", "Marçal Aquino (Amparo, 28 de janeiro de1958) é um roteirista."),
    ):
        info = F.wiki_info(pageid, title)
        extracts = {"pageid": pageid, "ns": 0, "title": title, "extract": text}
        extra.append(R.wikipedia_row("pt", info, extracts, [], fetched_at=F.FETCHED))
    # Qorpo Santo's HTML was fetched (403, as the live tool gets it); Marçal's was not.
    q_url = "https://pt.wikipedia.org/wiki/Qorpo_Santo"
    q_html = R.web_row(q_url, 403, "text/plain", blocked, snippet="Qorpo Santo, dramaturgo")
    extra.append(q_html)
    R.write_snapshot(tmp_path, [*rows, *extra], prov, golden, snapshot_date=F.SNAPSHOT_DATE)
    services = LocalServices(SnapshotStore(tmp_path))

    hits = services.web_results("dramaturgo Triunfo 1829")
    top = hits[0]
    assert top["link"] == q_url
    assert top["title"] == "Qorpo Santo – Wikipédia, a enciclopédia livre"
    assert top["snippet"] == "Qorpo Santo, dramaturgo"  # the engine's own snippet
    marcal = services.web_results("roteirista Amparo")[0]["link"]
    assert urllib.parse.unquote(marcal).endswith("/Marçal_Aquino")
    # Each article is listed once, and opening it still answers like the live tool.
    links = [h["link"] for h in services.web_results("Qorpo Santo dramaturgo", num=20)]
    assert links.count(q_url) == 1
    assert services.fetch(q_url)[0] == 403
    # Articles whose HTML is a normal 200 page are not duplicated either.
    celso = [h["link"] for h in services.web_results("Celso José da Costa", num=50)]
    assert len(celso) == len(set(celso))


def test_download_fetches_only_the_snapshot_files(snapshot_dir, tmp_path, monkeypatch):
    import shutil

    import huggingface_hub

    from evidencequest.local.runtime import download_snapshot

    seen = {}

    def fake_snapshot_download(**kw):
        seen.update(kw)
        root = Path(kw["local_dir"])
        shutil.copytree(snapshot_dir, root / kw["allow_patterns"][0].split("/")[0])
        return str(root)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    dest = download_snapshot(revision="abc", dest=tmp_path / "local_snapshot")
    assert sorted(p.split("/", 1)[1] for p in seen["allow_patterns"]) == sorted(
        schema.SNAPSHOT_FILES
    )
    assert not any("tar" in p or p.endswith("/*") for p in seen["allow_patterns"])
    assert (dest / schema.MANIFEST_FILE).exists()
