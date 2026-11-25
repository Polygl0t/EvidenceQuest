"""tools/scout_sample_sources.py with the network stubbed out."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

import pytest

pytest.importorskip("ddgs")
pytest.importorskip("arxiv")

_SPEC = importlib.util.spec_from_file_location(
    "scout_sample_sources",
    Path(__file__).resolve().parents[1] / "tools" / "scout_sample_sources.py",
)
S = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = S
_SPEC.loader.exec_module(S)

HEADER = {
    "NC": "Nível Territorial (Código)",
    "NN": "Nível Territorial",
    "MN": "Unidade de Medida",
    "V": "Valor",
    "D1C": "Município (Código)",
    "D1N": "Município",
    "D2C": "Variável (Código)",
    "D2N": "Variável",
    "D3C": "Ano (Código)",
    "D3N": "Ano",
}


def _ctx():
    return S.Context(session=None)


def test_registry_covers_the_harness_tool_families():
    families = {source.family for source in S.SOURCES}
    assert {"wikipedia", "arxiv", "crossref", "statistics"} <= families
    assert S.select_sources(["crossref"])[0].name == "crossref"


def test_crossref_prefers_brazilian_journals_and_lists_the_tool_call(monkeypatch):
    calls = []

    def fake_get_json(url, params=None, *, ctx, **kw):
        calls.append(dict(params or {}))
        item = {
            "DOI": "10.1590/s0074-02762006000800014",
            "title": ["Dengue  virus in mice"],
            "author": [{"given": "Ana", "family": "Silva"}, {"given": "Rui", "family": "Lima"}],
            "issued": {"date-parts": [[2006, 12]]},
            "container-title": ["Memórias do Instituto Oswaldo Cruz"],
            "volume": "101",
            "page": "477-486",
        }
        return {"message": {"items": [item]}}, None

    monkeypatch.setattr(S, "get_json", fake_get_json)
    seed = S.fetch_crossref("dengue camundongos", random.Random(1), _ctx())
    assert calls[0]["filter"] == "prefix:10.1590"  # SciELO first
    assert seed.tool_calls == ["crossref_search(doi='10.1590/s0074-02762006000800014')"]
    assert seed.provenance["author_count"] == 2 and seed.provenance["page_count"] == 10
    assert "2 autores" in seed.facts and "10 páginas" in seed.facts
    assert seed.url == "https://doi.org/10.1590/s0074-02762006000800014"


def test_crossref_falls_back_to_all_journals(monkeypatch):
    scopes = []

    def fake_get_json(url, params=None, *, ctx, **kw):
        scopes.append(params.get("filter"))
        if params.get("filter"):
            return {"message": {"items": []}}, None
        return {"message": {"items": [{"DOI": "10.1/x", "title": ["T"], "page": "5"}]}}, None

    monkeypatch.setattr(S, "get_json", fake_get_json)
    seed = S.fetch_crossref("x", random.Random(1), _ctx())
    assert scopes == ["prefix:10.1590", None]
    assert seed.provenance["search_scope"] == "all" and seed.provenance["page_count"] is None


def test_ibge_falls_back_to_sidra_with_harness_tool_calls(monkeypatch):
    def fake_get_json(url, params=None, *, ctx, **kw):
        if "servicodados" in url:
            return None, f"{url} unreachable after 3 attempts (ConnectTimeout)"
        assert url.startswith("https://apisidra.ibge.gov.br/values/")
        if "/n1/all/" in url:  # the period catalogue
            return [HEADER, {"NN": "Brasil", "D1C": "1", "D2C": "93", "D3C": "2022"}], None
        return [
            HEADER,
            {
                "NN": "Município",
                "MN": "Pessoas",
                "V": "50068",
                "D1C": "3510401",
                "D1N": "Capivari - SP",
                "D2C": "93",
                "D2N": "População residente",
                "D3C": "2022",
            },
        ], None

    monkeypatch.setattr(S, "get_json", fake_get_json)
    seed = S.fetch_ibge("população residente", random.Random(3), _ctx())
    assert seed.provenance["api"] == "sidra"
    assert "unreachable" in seed.provenance["fallback_reason"]
    assert seed.provenance["value"] == "50068"
    assert seed.tool_calls == [
        "ibge_municipios(nome='Capivari', uf='SP')",
        "ibge_dados(indicador='populacao', ano=2022, municipio='Capivari', uf='SP')",
    ]


def test_ibge_tool_calls_only_for_tables_ibge_dados_covers():
    town = {"code": "3510401", "nome": "Capivari", "uf": "SP"}
    assert S._ibge_indicator("200", "93", "1991") == "populacao"
    assert S._ibge_indicator("4714", "6318", "2022") == "area"
    assert S._ibge_tool_calls("1612", "214", "2020", town) == []  # crop table: not covered
    assert S._ibge_municipality("N6[3510401]", "Capivari (SP)") == town


def test_seed_records_and_markdown_carry_tool_calls(monkeypatch):
    def fake_get_json(url, params=None, *, ctx, **kw):
        if params and params.get("list") == "search":
            return {"query": {"search": [{"title": "Café", "snippet": "", "wordcount": 9}]}}, None
        return {"query": {"pages": [{"pageid": 1, "extract": "O café chegou em 1920."}]}}, None

    monkeypatch.setattr(S, "get_json", fake_get_json)
    seed = S.fetch_wikipedia("café", random.Random(1), _ctx())
    assert seed.to_record()["tool_calls"] == ["wikipedia_search(query='Café')"]
    assert "`wikipedia_search(query='Café')`" in S.render_markdown([seed], ["café"])


def test_arxiv_seed_lists_the_arxiv_search_call(monkeypatch):
    from datetime import datetime

    import arxiv

    paper = arxiv.Result(
        entry_id="http://arxiv.org/abs/1605.08386v1",
        title="Heat-bath random walks with Markov bases",
        summary="Graphs on lattice points with Markov bases and random walks.",
        published=datetime(2016, 5, 26),
        updated=datetime(2016, 5, 26),
        authors=[arxiv.Result.Author("Caprice Stanley")],
        primary_category="math.CO",
        categories=["math.CO"],
    )

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def results(self, search):
            return [paper]

    monkeypatch.setattr(S.arxiv, "Client", FakeClient)
    seed = S.fetch_arxiv("Markov bases random walks", random.Random(1), _ctx())
    assert seed.tool_calls == ["arxiv_search(query='1605.08386v1')"]
    assert seed.family == "arxiv" and seed.provenance["authors"] == 1
