"""A tiny but realistic local snapshot for the local-mode tests."""

from __future__ import annotations

import json

from evidencequest.local import rows as R
from evidencequest.local import schema
from evidencequest.local.ibge import (
    VALUE_PLACEHOLDER,
    agregados_bulk_key,
    error_key,
    sidra_bulk_key,
)

FETCHED = "2026-11-01T12:00:00+00:00"
SNAPSHOT_DATE = "2026-11-01"

# code -> (name, uf)
MUNICIPIOS = {
    "1200708": ("Xapuri", "AC"),
    "1200401": ("Rio Branco", "AC"),
    "4106001": ("Congonhinhas", "PR"),
    "4110706": ("Irati", "PR"),
    "4317103": ("Santa Rosa", "RS"),
    "5102504": ("Cáceres", "MT"),
    "5100250": ("Alta Floresta", "MT"),
}
UF_IDS = {"AC": "12", "PR": "41", "RS": "43", "MT": "51"}
UF_NAMES = {"AC": "Acre", "PR": "Paraná", "RS": "Rio Grande do Sul", "MT": "Mato Grosso"}

# (table, variable) -> (variable name, unit code, unit name, {period: {code: value}})
TABLES = {
    ("200", "93"): (
        "População residente",
        "45",
        "Pessoas",
        {
            "1991": {
                "1200708": "8907",
                "1200401": "197376",
                "4106001": "8100",
                "4110706": "48713",
                "4317103": "66123",
                "5102504": "77540",
                "5100250": "66926",
            },
            "2000": {
                "1200708": "11956",
                "1200401": "253059",
                "4106001": "7851",
                "4110706": "52352",
                "4317103": "65016",
                "5102504": "85857",
                "5100250": "46982",
            },
        },
    ),
    ("4714", "93"): (
        "População residente",
        "45",
        "Pessoas",
        {
            "2022": {
                "1200708": "14481",
                "1200401": "364756",
                "4106001": "8290",
                "4110706": "59250",
                "4317103": "73575",
                "5102504": "89478",
                "5100250": "58613",
            },
        },
    ),
    ("4714", "6318"): (
        "Área da unidade territorial",
        "1016",
        "Quilômetros quadrados",
        {
            "2022": {
                "1200708": "5251.068",
                "1200401": "8835.154",
                "4106001": "535.957",
                "4110706": "999.517",
                "4317103": "488.394",
                "5102504": "24495.510",
                "5100250": "8955.410",
            },
        },
    ),
    ("4714", "614"): (
        "Densidade demográfica",
        "1022",
        "Habitante por quilômetro quadrado",
        {
            "2022": {
                "1200708": "2.76",
                "1200401": "41.28",
                "4106001": "15.47",
                "4110706": "59.28",
                "4317103": "150.65",
                "5102504": "3.65",
                "5100250": "6.54",
            },
        },
    ),
    ("6579", "9324"): (
        "População residente estimada",
        "45",
        "Pessoas",
        {
            "2012": {
                "1200708": "16613",
                "1200401": "348354",
                "4106001": "8330",
                "4110706": "57189",
                "4317103": "69264",
                "5102504": "88543",
                "5100250": "49903",
            },
            "2021": {
                "1200708": "19960",
                "1200401": "419452",
                "4106001": "8513",
                "4110706": "61439",
                "4317103": "73882",
                "5102504": "94861",
                "5100250": "51959",
            },
        },
    ),
}

SIDRA_HEADER = {
    "NC": "Nível Territorial (Código)",
    "NN": "Nível Territorial",
    "MC": "Unidade de Medida (Código)",
    "MN": "Unidade de Medida",
    "V": "Valor",
    "D1C": "Município (Código)",
    "D1N": "Município",
    "D2C": "Variável (Código)",
    "D2N": "Variável",
    "D3C": "Ano (Código)",
    "D3N": "Ano",
}


def sidra_rows(table: str, variable: str, period: str) -> list[dict]:
    name, unit_code, unit, periods = TABLES[(table, variable)]
    out = [SIDRA_HEADER]
    for code in sorted(periods[period]):
        mname, uf = MUNICIPIOS[code]
        out.append(
            {
                "NC": "6",
                "NN": "Município",
                "MC": unit_code,
                "MN": unit,
                "V": periods[period][code],
                "D1C": code,
                "D1N": f"{mname} - {uf}",
                "D2C": variable,
                "D2N": name,
                "D3C": period,
                "D3N": period,
            }
        )
    return out


def agregados_body(table: str, variable: str, period: str) -> list[dict]:
    name, _code, unit, periods = TABLES[(table, variable)]
    series = []
    for code in sorted(periods[period]):
        mname, uf = MUNICIPIOS[code]
        series.append(
            {
                "localidade": {
                    "id": code,
                    "nivel": {"id": "N6", "nome": "Município"},
                    "nome": f"{mname} - {uf}",
                },
                "serie": {period: periods[period][code]},
            }
        )
    return [
        {
            "id": variable,
            "variavel": name,
            "unidade": unit,
            "resultados": [{"classificacoes": [], "series": series}],
        }
    ]


def localidades_full() -> list[dict]:
    out = []
    for code in sorted(MUNICIPIOS):
        name, uf = MUNICIPIOS[code]
        out.append(
            {
                "id": int(code),
                "nome": name,
                "microrregiao": {
                    "id": 1,
                    "nome": "x",
                    "mesorregiao": {
                        "id": 1,
                        "nome": "y",
                        "UF": {
                            "id": int(UF_IDS[uf]),
                            "sigla": uf,
                            "nome": UF_NAMES[uf],
                            "regiao": {"id": 1, "sigla": "N", "nome": "Norte"},
                        },
                    },
                },
            }
        )
    return out


def localidades_nivelado() -> list[dict]:
    out = []
    for code in sorted(MUNICIPIOS):
        name, uf = MUNICIPIOS[code]
        out.append(
            {
                "municipio-id": int(code),
                "municipio-nome": name,
                "UF-id": int(UF_IDS[uf]),
                "UF-sigla": uf,
                "UF-nome": UF_NAMES[uf],
            }
        )
    return out


def wiki_info(pageid: int, title: str, lang: str = "pt") -> dict:
    slug = title.replace(" ", "_")
    return {
        "pageid": pageid,
        "ns": 0,
        "title": title,
        "contentmodel": "wikitext",
        "pagelanguage": lang,
        "pagelanguagehtmlcode": lang,
        "pagelanguagedir": "ltr",
        "touched": "2026-10-20T08:00:00Z",
        "lastrevid": 1000 + pageid,
        "length": 4000,
        "fullurl": f"https://{lang}.wikipedia.org/wiki/{slug}",
        "editurl": f"https://{lang}.wikipedia.org/w/index.php?title={slug}&action=edit",
        "canonicalurl": f"https://{lang}.wikipedia.org/wiki/{slug}",
        "displaytitle": title,
    }


WIKI_PAGES = [
    (
        101,
        "Celso José da Costa",
        "Celso José da Costa (Congonhinhas, 7 de abril de 1949) é um matemático brasileiro, "
        "conhecido pela descoberta da superfície mínima de Costa.\n\n== Biografia ==\n"
        "Nasceu no interior do Paraná e estudou no IMPA.",
        ["Celso Costa"],
    ),
    (
        102,
        "Congonhinhas",
        "Congonhinhas é um município brasileiro do estado do Paraná.\n\n== Demografia ==\n"
        "Sua população segundo o censo é de alguns milhares de habitantes.",
        [],
    ),
    (
        103,
        "Irati (Paraná)",
        "Irati é um município brasileiro do estado do Paraná, na região Centro-Sul.",
        ["Irati (PR)"],
    ),
    (104, "Irati", "Irati pode referir-se a:\n\nIrati (Paraná)\nIrati (Santa Catarina)", []),
    (
        105,
        "Superfície de Costa",
        "A superfície de Costa é uma superfície mínima completa descoberta em 1982 por "
        "Celso José da Costa.",
        [],
    ),
]

WEB_PAGES = [
    (
        "https://pt.wikipedia.org/wiki/Celso_Jos%C3%A9_da_Costa",
        "<html><head><title>Celso José da Costa – Wikipédia</title></head><body><h1>Celso José "
        "da Costa</h1><p>Celso José da Costa (Congonhinhas, 7 de abril de 1949) é um matemático "
        "brasileiro.</p></body></html>",
        "",
    ),
    (
        "https://www.ibge.gov.br/cidades-e-estados/pr/congonhinhas.html",
        "<html><head><title>Congonhinhas (PR) | Cidades e Estados | IBGE</title></head><body>"
        "<p>Congonhinhas, Paraná: panorama do município.</p></body></html>",
        "Congonhinhas, Paraná: panorama do município no portal do IBGE.",
    ),
    (
        "https://example.org/noticias/matematica-paranaense",
        "<html><head><title>Matemático paranaense e a superfície mínima</title></head><body>"
        "<p>Um matemático brasileiro nascido no Paraná descobriu uma superfície mínima.</p>"
        "</body></html>",
        "",
    ),
]

CROSSREF_WORK = {
    "status": "ok",
    "message-type": "work",
    "message-version": "1.0.0",
    "message": {
        "DOI": "10.1590/S0074-02762006000800014",
        "title": ["Morphological studies in a model for dengue-2 virus infection in mice"],
        "author": [
            {"given": g, "family": f, "sequence": "additional"}
            for g, f in [
                ("Ada", "Silva"),
                ("Bruno", "Souza"),
                ("Carla", "Lima"),
                ("Davi", "Costa"),
                ("Eva", "Rocha"),
                ("Fábio", "Nunes"),
            ]
        ],
        "issued": {"date-parts": [[2006]]},
        "container-title": ["Memórias do Instituto Oswaldo Cruz"],
        "volume": "101",
        "page": "477-486",
        "URL": "https://doi.org/10.1590/s0074-02762006000800014",
    },
}
CROSSREF_OTHER = {
    "status": "ok",
    "message-type": "work",
    "message-version": "1.0.0",
    "message": {
        "DOI": "10.1590/S0006-87052007000300015",
        "title": ["Compactação do solo e intervalo hídrico ótimo no crescimento do milho"],
        "author": [{"given": "Gil", "family": "Ramos"}, {"given": "Hugo", "family": "Teles"}],
        "issued": {"date-parts": [[2007]]},
        "container-title": ["Bragantia"],
        "volume": "66",
        "page": "477-486",
        "URL": "https://doi.org/10.1590/s0006-87052007000300015",
    },
}

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <id>https://arxiv.org/api/x</id>
  <title>arXiv Query: id_list=1205.2469</title>
  <updated>2026-11-01T00:00:00-04:00</updated>
  <opensearch:totalResults>1</opensearch:totalResults>
  <opensearch:startIndex>0</opensearch:startIndex>
  <opensearch:itemsPerPage>10</opensearch:itemsPerPage>
  <entry>
    <id>http://arxiv.org/abs/1205.2469v1</id>
    <updated>2012-05-11T09:00:00Z</updated>
    <published>2012-05-11T09:00:00Z</published>
    <title>Spatio-temporal stochastic resonance induces patterns in wetland vegetation dynamics</title>
    <summary>Wetlands are ecosystems with high biodiversity. We show that noise induces spatial patterns.</summary>
    <author><name>Luca Ridolfi</name></author>
    <author><name>Francesco Laio</name></author>
    <arxiv:primary_category term="q-bio.PE" scheme="http://arxiv.org/schemas/atom"/>
    <category term="q-bio.PE" scheme="http://arxiv.org/schemas/atom"/>
    <category term="nlin.PS" scheme="http://arxiv.org/schemas/atom"/>
    <link href="http://arxiv.org/abs/1205.2469v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/1205.2469v1" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


def build_rows() -> tuple[list[dict], list[dict], list[dict]]:
    rows: list[dict] = []
    prov: list[dict] = []
    golden: list[dict] = []
    for (table, variable), (_n, _c, _u, periods) in TABLES.items():
        for period in periods:
            key = sidra_bulk_key(table, 6, variable, period)
            rows.append(
                R.ibge_row(
                    schema.IBGE_SIDRA, key, sidra_rows(table, variable, period), fetched_at=FETCHED
                )
            )
            key = agregados_bulk_key(table, 6, variable, period)
            rows.append(
                R.ibge_row(
                    schema.IBGE_AGREGADOS,
                    key,
                    agregados_body(table, variable, period),
                    fetched_at=FETCHED,
                )
            )
    rows.append(
        R.ibge_row(
            schema.IBGE_SIDRA,
            error_key("unknown_table"),
            f"Tabela {VALUE_PLACEHOLDER} não encontrada.",
            status=400,
            content_type="text/plain; charset=utf-8",
            fetched_at=FETCHED,
        )
    )
    rows.append(
        R.ibge_row(
            schema.IBGE_LOCALIDADES,
            "localidades/municipios",
            localidades_full(),
            fetched_at=FETCHED,
        )
    )
    rows.append(
        R.ibge_row(
            schema.IBGE_LOCALIDADES,
            "localidades/municipios?view=nivelado",
            localidades_nivelado(),
            fetched_at=FETCHED,
        )
    )
    rows.append(
        R.ibge_row(
            schema.IBGE_LOCALIDADES,
            "localidades/estados",
            [{"id": int(UF_IDS[uf]), "sigla": uf, "nome": UF_NAMES[uf]} for uf in sorted(UF_IDS)],
            fetched_at=FETCHED,
        )
    )
    for pageid, title, text, redirects in WIKI_PAGES:
        info = wiki_info(pageid, title)
        extracts = {"pageid": pageid, "ns": 0, "title": title, "extract": text}
        row = R.wikipedia_row("pt", info, extracts, redirects, fetched_at=FETCHED)
        rows.append(row)
        prov.append(R.provenance_row(row, "gold" if pageid == 101 else "confounder", ["t1"]))
    for url, html, snippet in WEB_PAGES:
        row = R.web_row(
            url, 200, "text/html; charset=utf-8", html, snippet=snippet, fetched_at=FETCHED
        )
        rows.append(row)
        prov.append(R.provenance_row(row, "confounder", ["t1"]))
    rows.append(
        R.crossref_row("10.1590/S0074-02762006000800014", CROSSREF_WORK, fetched_at=FETCHED)
    )
    rows.append(
        R.crossref_row("10.1590/S0006-87052007000300015", CROSSREF_OTHER, fetched_at=FETCHED)
    )
    rows.append(R.arxiv_row("1205.2469", ARXIV_FEED, fetched_at=FETCHED))
    golden.append(
        R.golden_row(
            "source",
            schema.IBGE_SIDRA,
            "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000",
            200,
            "application/json; charset=utf-8",
            json.dumps(
                [SIDRA_HEADER, {**sidra_rows("200", "93", "2000")[3], "D1N": "Congonhinhas (PR)"}],
                ensure_ascii=False,
            ),
            FETCHED,
        )
    )
    return rows, prov, golden


def make_snapshot(path) -> dict:
    rows, prov, golden = build_rows()
    return R.write_snapshot(path, rows, prov, golden, snapshot_date=SNAPSHOT_DATE)
