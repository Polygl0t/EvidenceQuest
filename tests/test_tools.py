"""Tests for the custom EvidenceQuest tools (IBGE, Crossref, Wikipedia cap).

Network access is replaced by fake clients so the tests are hermetic.
"""

import pytest

from evidencequest import tools


# IBGE
class FakeIbgeClient:
    def __init__(self):
        self.calls = []

    def resolve_uf(self, uf):
        states = {
            "SP": {"id": "35", "sigla": "SP", "nome": "São Paulo"},
            "PI": {"id": "22", "sigla": "PI", "nome": "Piauí"},
        }
        return states.get(str(uf).strip().upper())

    def resolve_municipio(self, nome, uf=None, limit=8):
        catalog = [
            {
                "id": "3510401",
                "nome": "Capivari",
                "uf": "SP",
                "uf_id": "35",
                "uf_nome": "São Paulo",
            },
            {
                "id": "4203956",
                "nome": "Capivari de Baixo",
                "uf": "SC",
                "uf_id": "42",
                "uf_nome": "Santa Catarina",
            },
            {"id": "2211209", "nome": "Uruçuí", "uf": "PI", "uf_id": "22", "uf_nome": "Piauí"},
        ]
        query = tools._norm_name(nome)
        out = []
        for mun in catalog:
            if uf and mun["uf"] != str(uf).upper():
                continue
            name = tools._norm_name(mun["nome"])
            if query == name or query in name:
                out.append(mun)
        return out[:limit]

    def fetch_agregado(self, agregado, variavel, ano, localidades):
        self.calls.append((agregado, variavel, ano, localidades))
        if localidades.startswith("N6[N3["):
            return [
                {
                    "id": str(variavel),
                    "variavel": "Área da unidade territorial",
                    "unidade": "Quilômetros quadrados",
                    "resultados": [
                        {
                            "classificacoes": [],
                            "series": [
                                {
                                    "localidade": {"id": "2211209", "nome": "Uruçuí - PI"},
                                    "serie": {str(ano): "8413.016"},
                                },
                                {
                                    "localidade": {
                                        "id": "2201705",
                                        "nome": "Baixa Grande do Ribeiro - PI",
                                    },
                                    "serie": {str(ano): "7808.915"},
                                },
                            ],
                        }
                    ],
                }
            ]
        return [
            {
                "id": str(variavel),
                "variavel": "População residente",
                "unidade": "Pessoas",
                "resultados": [
                    {
                        "classificacoes": [],
                        "series": [
                            {
                                "localidade": {"id": "3510401", "nome": "Capivari (SP)"},
                                "serie": {str(ano): "50068"},
                            }
                        ],
                    }
                ],
            }
        ]


def test_ibge_resolve_indicator_routing():
    assert tools._ibge_resolve("populacao", 2022) == ((4714, 93), None)
    # Historical censuses route to aggregate 200.
    assert tools._ibge_resolve("populacao", 1991) == ((200, 93), None)
    assert tools._ibge_resolve("populacao_estimada", 2019) == ((6579, 9324), None)
    assert tools._ibge_resolve("area", 2022) == ((4714, 6318), None)
    assert tools._ibge_resolve("nope", 2022)[1] == "unknown"
    assert tools._ibge_resolve("area", 1999)[1] == "out_of_range"


def test_ibge_municipios_lists_and_disambiguates():
    tool = tools.IbgeMunicipiosTool(client=FakeIbgeClient())
    out = tool.forward("Capivari")
    assert "Capivari (SP)" in out
    assert "3510401" in out
    assert "desambiguar" in out.lower() or "uf" in out


def test_ibge_municipios_description_demands_a_bare_name():
    # The description is the only place where the model is told what `nome`
    # accepts, so keep the "place name alone" guidance pinned.
    tool = tools.IbgeMunicipiosTool()
    assert "place name alone" in tool.description
    assert "terceira maior área territorial" in tool.description
    assert "Not a phrase" in tool.inputs["nome"]["description"]


def test_ibge_municipios_no_match_points_at_the_name_only():
    tool = tools.IbgeMunicipiosTool(client=FakeIbgeClient())
    out = tool.forward("terceira maior área territorial")
    assert "Nenhum município encontrado" in out
    assert "apenas o nome do município" in out
    assert "web_search" in out


def test_web_search_points_bibliographic_questions_at_crossref():
    # web_search is the model's default reach; the routing rule must be on it.
    for cls in (tools.RegionDuckDuckGoSearchTool, tools.RegionGoogleSearchTool):
        assert "call `crossref_search`" in cls.description
        assert "bibliographic facts" in cls.description
    assert "Prefer it over `web_search`" in tools.CrossrefSearchTool.description


def test_data_tools_return_strings_and_say_so():
    # The agent must not index a tool output as a dict: every data tool
    # declares a string output and states it in the description it reads.
    for cls in (
        tools.ArxivSearchTool,
        tools.IbgeMunicipiosTool,
        tools.IbgeDadosTool,
        tools.CrossrefSearchTool,
    ):
        assert cls.output_type == "string"
        assert "never a dict" in cls.description


def test_ibge_dados_single_value_and_provenance():
    client = FakeIbgeClient()
    tool = tools.IbgeDadosTool(client=client)
    out = tool.forward("populacao", 2022, municipio="Capivari", uf="SP")
    assert "50068" in out
    assert "agregados/4714/periodos/2022/variaveis/93" in out
    assert client.calls[-1] == (4714, 93, 2022, "N6[3510401]")


def test_ibge_dados_state_ranking_sorted_desc():
    tool = tools.IbgeDadosTool(client=FakeIbgeClient())
    out = tool.forward("area", 2022, uf="PI", top_n=5)
    assert "Uruçuí" in out and "Baixa Grande do Ribeiro" in out
    # Uruçuí (8413.016) must come before Baixa Grande (7808.915).
    assert out.index("Uruçuí") < out.index("Baixa Grande")


def test_ibge_dados_unknown_indicator_message():
    tool = tools.IbgeDadosTool(client=FakeIbgeClient())
    out = tool.forward("inflacao", 2022, uf="PI")
    assert "desconhecido" in out.lower()
    assert "populacao" in out


def test_ibge_dados_requires_scope():
    tool = tools.IbgeDadosTool(client=FakeIbgeClient())
    out = tool.forward("populacao", 2022)
    assert "municipio" in out and "uf" in out


def test_ibge_dados_ambiguous_municipality_asks_for_uf():
    # "Capivari" matches both Capivari (SP) and "Capivari de Baixo"; without an
    # exact unique match the tool must ask for `uf` instead of guessing.
    class AmbiguousClient(FakeIbgeClient):
        def resolve_municipio(self, nome, uf=None, limit=8):
            return [
                {
                    "id": "3510401",
                    "nome": "Capivari",
                    "uf": "SP",
                    "uf_id": "35",
                    "uf_nome": "São Paulo",
                },
                {
                    "id": "4203956",
                    "nome": "Capivari de Baixo",
                    "uf": "SC",
                    "uf_id": "42",
                    "uf_nome": "Santa Catarina",
                },
            ]

    tool = tools.IbgeDadosTool(client=AmbiguousClient())
    out = tool.forward("populacao", 2022, municipio="Capiv")
    assert "uf" in out.lower()


def test_ibge_normalization_ignores_accents_and_case():
    assert tools._norm_name("Uruçuí") == tools._norm_name("urucui")
    assert tools._ibge_key("População Estimada") == "populacao_estimada"


class _FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else []

    def raise_for_status(self):
        import requests

        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self):
        return self._payload


class _ScriptedSession:
    """Returns / raises the scripted items in order, recording each call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append(timeout)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ibge_client(session, monkeypatch, **kwargs):
    sleeps = []
    monkeypatch.setattr(tools.time, "sleep", sleeps.append)
    client = tools._IbgeClient(retry_delay=3.0, **kwargs)
    client._session = session
    return client, sleeps


class _RoutedSession:
    """Answers by host: `routes[host]` is a payload, a status int, or an exception."""

    def __init__(self, routes):
        self.routes = routes
        self.urls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        import urllib.parse

        self.urls.append(url)
        route = self.routes[urllib.parse.urlsplit(url).netloc]
        if isinstance(route, Exception):
            raise route
        if isinstance(route, int):
            return _FakeResponse(route)
        return _FakeResponse(payload=route)


_SIDRA = "apisidra.ibge.gov.br"
_AGREGADOS = "servicodados.ibge.gov.br"
_SIDRA_HEADER = {"V": "Valor", "D1C": "Município (Código)", "D1N": "Município"}
_SIDRA_ROW = {
    "V": "50068",
    "D1C": "3510401",
    "D1N": "Capivari (SP)",
    "D2C": "93",
    "D2N": "População residente",
    "D3C": "2022",
    "MN": "Pessoas",
}
_AGREGADOS_PAYLOAD = [
    {
        "variavel": "População residente",
        "unidade": "Pessoas",
        "resultados": [
            {
                "series": [
                    {
                        "localidade": {"id": "3510401", "nome": "Capivari - SP"},
                        "serie": {"2022": "50068"},
                    }
                ]
            }
        ],
    }
]


def test_sidra_payload_is_reshaped_like_agregados_with_normalised_names():
    rows = tools._ibge_parse_series(tools._sidra_to_agregados([_SIDRA_HEADER, _SIDRA_ROW]))
    assert rows == [
        {
            "localidade": "Capivari - SP",
            "localidade_id": "3510401",
            "variavel": "População residente",
            "unidade": "Pessoas",
            "periodo": "2022",
            "valor": "50068",
        }
    ]
    assert tools._sidra_to_agregados([_SIDRA_HEADER]) == []


def test_ibge_client_uses_sidra_first_and_reports_its_url(monkeypatch):
    session = _RoutedSession({_SIDRA: [_SIDRA_HEADER, _SIDRA_ROW], _AGREGADOS: _AGREGADOS_PAYLOAD})
    client, _ = _ibge_client(session, monkeypatch)
    payload = client.fetch_agregado(4714, 93, 2022, "N6[3510401]")
    assert session.urls == [f"https://{_SIDRA}/values/t/4714/n6/3510401/v/93/p/2022"]
    assert payload.source_url == session.urls[0]
    assert tools._ibge_parse_series(payload)[0]["valor"] == "50068"


def test_state_ranking_selector_is_translated_for_sidra(monkeypatch):
    session = _RoutedSession({_SIDRA: [_SIDRA_HEADER]})
    client, _ = _ibge_client(session, monkeypatch)
    client.fetch_agregado(4714, 6318, 2022, "N6[N3[22]]")
    assert session.urls == [f"https://{_SIDRA}/values/t/4714/n6/in%20n3%2022/v/6318/p/2022"]


def test_ibge_client_falls_back_to_agregados_when_sidra_is_down(monkeypatch):
    import requests

    session = _RoutedSession(
        {_SIDRA: requests.ConnectTimeout("down"), _AGREGADOS: _AGREGADOS_PAYLOAD}
    )
    client, _ = _ibge_client(session, monkeypatch)
    payload = client.fetch_agregado(4714, 93, 2022, "N6[3510401]")
    assert tools._ibge_parse_series(payload)[0]["valor"] == "50068"
    assert "servicodados" in payload.source_url

    # SIDRA is now on cooldown: the next call goes straight to the fallback.
    session.urls.clear()
    client.fetch_agregado(4714, 93, 2022, "N6[3510401]")
    assert [u.split("/")[2] for u in session.urls] == [_AGREGADOS]


def test_ibge_client_fails_only_when_every_source_is_down(monkeypatch):
    import pytest
    import requests

    session = _RoutedSession({_SIDRA: requests.ConnectTimeout("a"), _AGREGADOS: 503})
    client, _ = _ibge_client(session, monkeypatch)
    with pytest.raises(tools.IbgeUnavailableError):
        client.fetch_agregado(4714, 93, 2022, "N6[3510401]")


def test_sidra_400_means_no_data_and_does_not_trigger_the_fallback(monkeypatch):
    session = _RoutedSession({_SIDRA: 400, _AGREGADOS: _AGREGADOS_PAYLOAD})
    client, _ = _ibge_client(session, monkeypatch)
    assert list(client.fetch_agregado(4714, 93, 2022, "N6[9999999]")) == []
    assert all(_AGREGADOS not in u for u in session.urls)


def test_municipalities_come_from_sidra_with_uf_and_state_name(monkeypatch):
    listing = [
        _SIDRA_HEADER,
        {"D1C": "3510401", "D1N": "Capivari - SP"},
        {"D1C": "4203501", "D1N": "Capivari de Baixo - SC"},
    ]
    session = _RoutedSession({_SIDRA: listing})
    client, _ = _ibge_client(session, monkeypatch)
    assert client.municipios() == [
        {"id": "3510401", "nome": "Capivari", "uf": "SP", "uf_id": "35", "uf_nome": "São Paulo"},
        {
            "id": "4203501",
            "nome": "Capivari de Baixo",
            "uf": "SC",
            "uf_id": "42",
            "uf_nome": "Santa Catarina",
        },
    ]
    assert client.resolve_uf("piaui")["sigla"] == "PI"


def test_ibge_client_rejects_unknown_sources():
    import pytest

    with pytest.raises(ValueError):
        tools._IbgeClient(sources=("nope",))


def test_ibge_client_retries_once_after_a_pause_then_succeeds(monkeypatch):
    import requests

    session = _ScriptedSession([requests.ConnectTimeout("boom"), _FakeResponse(payload=[1])])
    client, sleeps = _ibge_client(session, monkeypatch)
    assert client._get_json("http://x") == [1]
    assert sleeps == [3.0]
    assert session.calls == [(5.0, 30.0)] * 2


def test_ibge_client_gives_up_after_one_retry_and_marks_api_down(monkeypatch):
    import pytest
    import requests

    session = _ScriptedSession([requests.ConnectTimeout("a"), requests.ConnectTimeout("b")])
    client, sleeps = _ibge_client(session, monkeypatch)
    with pytest.raises(tools.IbgeUnavailableError):
        client._get_json("http://x")
    assert len(session.calls) == 2

    # While marked down, no further request is attempted.
    with pytest.raises(tools.IbgeUnavailableError):
        client._get_json("http://x")
    assert len(session.calls) == 2


def test_ibge_client_retries_5xx_but_not_4xx(monkeypatch):
    import pytest
    import requests

    session = _ScriptedSession([_FakeResponse(503), _FakeResponse(payload=[2])])
    client, _ = _ibge_client(session, monkeypatch)
    assert client._get_json("http://x") == [2]

    session = _ScriptedSession([_FakeResponse(400)])
    client, _ = _ibge_client(session, monkeypatch)
    with pytest.raises(requests.HTTPError):
        client._get_json("http://x")
    assert len(session.calls) == 1


def test_ibge_tools_tell_the_agent_not_to_repeat_when_api_is_down():
    class DownClient:
        def resolve_municipio(self, *args, **kwargs):
            raise tools.IbgeUnavailableError("down")

    out = tools.IbgeMunicipiosTool(client=DownClient()).forward("Uruçuí")
    assert "inacessível" in out and "Não repita" in out
    out = tools.IbgeDadosTool(client=DownClient()).forward("populacao", 2022, municipio="Uruçuí")
    assert "inacessível" in out and "Não repita" in out


# Crossref
def _crossref_payload():
    return {
        "message": {
            "title": ["O pessegueiro em pomar compacto. IX."],
            "author": [
                {"given": "Wilson", "family": "Barbosa"},
                {"given": "Mário", "family": "Ojima"},
                {"given": "Joel Irineu", "family": "Fahl"},
            ],
            "issued": {"date-parts": [[1999, 1, 1]]},
            "container-title": ["Pesquisa Agropecuária Brasileira"],
            "volume": "34",
            "page": "145-152",
            "DOI": "10.1590/s0100-204x1999000100010",
            "URL": "https://doi.org/10.1590/s0100-204x1999000100010",
        }
    }


def test_crossref_doi_reports_author_count(monkeypatch):
    tool = tools.CrossrefSearchTool()
    monkeypatch.setattr(tool, "_get_json", lambda url, params=None: _crossref_payload())
    out = tool.forward(doi="10.1590/s0100-204x1999000100010")
    assert "Autores (3)" in out
    assert "Barbosa, Wilson" in out
    assert "1999" in out


def test_crossref_reports_page_range(monkeypatch):
    tool = tools.CrossrefSearchTool()
    monkeypatch.setattr(tool, "_get_json", lambda url, params=None: _crossref_payload())
    out = tool.forward(doi="10.1590/s0100-204x1999000100010")
    assert "Volume: 34" in out
    assert "Páginas: 145-152 (8 páginas)" in out


def test_crossref_page_label():
    assert tools.CrossrefSearchTool._page_label("e477-e486") == "477-486 (10 páginas)"
    assert tools.CrossrefSearchTool._page_label("12-12") == "12-12 (1 página)"
    assert tools.CrossrefSearchTool._page_label("325") == "325"
    assert tools.CrossrefSearchTool._page_label(None) is None
    assert tools.CrossrefSearchTool._page_label("486-477") == "486-477"


def test_crossref_strips_doi_url_prefix(monkeypatch):
    seen = {}

    def fake_get(url, params=None):
        seen["url"] = url
        return _crossref_payload()

    tool = tools.CrossrefSearchTool()
    monkeypatch.setattr(tool, "_get_json", fake_get)
    tool.forward(doi="https://doi.org/10.1590/s0100-204x1999000100010")
    assert seen["url"].endswith("works/10.1590/s0100-204x1999000100010")


def test_crossref_not_found(monkeypatch):
    tool = tools.CrossrefSearchTool()
    monkeypatch.setattr(tool, "_get_json", lambda url, params=None: None)
    out = tool.forward(doi="10.9999/missing")
    assert "Nenhum registro Crossref" in out


def test_crossref_requires_input():
    tool = tools.CrossrefSearchTool()
    assert "doi" in tool.forward().lower()


# Wikipedia output cap
def test_wikipedia_caps_article_text():
    tool = tools.RegionWikipediaSearchTool(max_chars=100)
    capped = tool._cap_text("a" * 500)
    assert len(capped) < 500
    assert "truncado" in capped


def test_wikipedia_cap_disabled():
    tool = tools.RegionWikipediaSearchTool(max_chars=None)
    text = "a" * 500
    assert tool._cap_text(text) == text


def test_wikipedia_search_titles_uses_fulltext_api(monkeypatch):
    import requests

    seen = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"query": {"search": [{"title": "Uruçuí"}, {"title": "Piauí"}]}}

    def fake_get(url, params=None, timeout=None, headers=None):
        seen["params"] = params
        seen["headers"] = headers
        return FakeResponse()

    monkeypatch.setattr(requests, "get", fake_get)
    tool = tools.RegionWikipediaSearchTool(max_chars=None)

    assert tool._search_titles("cidade de Uruçuí") == ["Uruçuí", "Piauí"]
    assert seen["params"]["action"] == "query"
    assert seen["params"]["list"] == "search"
    assert seen["params"]["srsearch"] == "cidade de Uruçuí"
    # Wikimedia answers 403 to anonymous clients, which silently disabled the
    # fallbacks, so the tool's User-Agent must reach the API.
    assert seen["headers"]["User-Agent"] == tool.user_agent


def test_wikipedia_fulltext_fallback_resolves_extra_words(monkeypatch):
    # "cidade de Uruçuí" is not a title and opensearch only prefix-matches
    # titles, so the full-text fallback is what finds the article.
    tool = tools.RegionWikipediaSearchTool(max_chars=None)

    class FakePage:
        def __init__(self, title):
            self.title = title
            self.fullurl = f"https://pt.wikipedia.org/wiki/{title}"
            self.text = "texto do artigo"
            self.summary = "resumo"

        def exists(self):
            return self.title == "Uruçuí"

    monkeypatch.setattr(tool.wiki, "page", FakePage)
    monkeypatch.setattr(tool, "_suggest_titles", lambda query, limit=8: [])
    monkeypatch.setattr(tool, "_search_titles", lambda query, limit=5: ["Uruçuí"])

    out = tool.forward("cidade de Uruçuí")
    assert "Wikipedia Page:** Uruçuí" in out
    assert "título exato" in out  # the agent is told which title was fetched


class _FakeDDGS:
    def __init__(self, outcome):
        self.outcome = outcome

    def text(self, query, **kwargs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


@pytest.mark.parametrize("kind", ["empty_list", "ddgs_no_results", "ratelimit"])
def test_duckduckgo_web_search_returns_message_instead_of_raising(kind):
    from ddgs.exceptions import DDGSException, RatelimitException

    outcome = {
        "empty_list": [],
        "ddgs_no_results": DDGSException("No results found."),
        "ratelimit": RatelimitException("202 Ratelimit"),
    }[kind]
    tool = tools.RegionDuckDuckGoSearchTool(rate_limit=None)
    tool.ddgs = _FakeDDGS(outcome)
    out = tool.forward("zzzz qqqq")
    assert isinstance(out, str)
    assert out.startswith("Nenhum resultado encontrado para 'zzzz qqqq'")
    assert "outra consulta" in out and "outra ferramenta" in out


def test_google_web_search_returns_message_when_organic_key_missing(monkeypatch):
    class _Resp:
        status_code = 200

        def json(self):
            return {"search_information": {"organic_results_state": "Fully empty"}}

    monkeypatch.setattr("requests.get", lambda *a, **k: _Resp())
    tool = tools.RegionGoogleSearchTool(api_key="k")
    out = tool.forward("zzzz qqqq", filter_year=2020)
    assert out.startswith("Nenhum resultado encontrado para 'zzzz qqqq' com filtro de ano=2020")
    assert "remova o filtro de ano" in out
