"""Local mode end to end: tools against a background server."""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import textwrap
import urllib.parse
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import local_fixture as F  # noqa: E402

from evidencequest import tools as T  # noqa: E402
from evidencequest import utils  # noqa: E402
from evidencequest.local import schema  # noqa: E402
from evidencequest.local.runtime import BackgroundServer, block_outbound_network  # noqa: E402

CALLS = [
    ("web_search", {"query": "matemático Congonhinhas superfície"}),
    ("web_search", {"query": "zzzz qqqq"}),
    ("visit_webpage", {"url": "https://pt.wikipedia.org/wiki/Celso_José_da_Costa"}),
    ("visit_webpage", {"url": "https://nao-existe.example/x"}),
    ("visit_webpage", {"url": "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000"}),
    ("wikipedia_search", {"query": "Celso José da Costa"}),
    ("wikipedia_search", {"query": "Irati (PR)"}),
    ("wikipedia_search", {"query": "Inexistente Xyz"}),
    ("arxiv_search", {"query": "1205.2469"}),
    ("arxiv_search", {"query": 'ti:"stochastic resonance"'}),
    ("arxiv_search", {"query": 'ti:"quantum gravity"'}),
    ("ibge_municipios", {"nome": "Irati"}),
    ("ibge_dados", {"indicador": "populacao", "ano": 2000, "municipio": "Congonhinhas"}),
    ("ibge_dados", {"indicador": "area", "ano": 2022, "uf": "MT"}),
    ("ibge_dados", {"indicador": "pib", "ano": 2010, "codigo": "4110706"}),
    ("crossref_search", {"doi": "https://doi.org/10.1590/S0074-02762006000800014"}),
    ("crossref_search", {"doi": "10.9999/nope"}),
    ("crossref_search", {"query": "dengue-2 virus mice"}),
    ("crossref_search", {"query": "xyzzy plugh"}),
]


@pytest.fixture(scope="module")
def snapshot_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("snapshot")
    F.make_snapshot(path)
    return path


@pytest.fixture(scope="module")
def server(snapshot_dir):
    with BackgroundServer(snapshot_dir) as srv:
        yield srv


def local_tools(url: str) -> dict:
    return {
        t.name: t
        for t in utils.build_default_tools(
            env="local",
            local_url=url,
            output_cap_chars=10**9,
            artifact_spill=False,
        )
    }


def run_calls(url: str) -> list[str]:
    tools = local_tools(url)
    outputs = []
    for name, kwargs in CALLS:
        try:
            outputs.append(str(tools[name](**kwargs)))
        except Exception as exc:  # noqa: BLE001 - live tools raise on "no results" too
            outputs.append(f"RAISED {type(exc).__name__}: {exc}")
    return outputs


def test_every_tool_answers_from_the_snapshot_without_network(server):
    with block_outbound_network():
        out = dict(
            zip([f"{n}{i}" for i, (n, _) in enumerate(CALLS)], run_calls(server.url), strict=True)
        )
    assert out["web_search0"].startswith("## Resultados da Pesquisa")
    # No results is an observation for the model, not an exception.
    assert out["web_search1"].startswith("Nenhum resultado encontrado para 'zzzz qqqq'")
    assert "outra consulta" in out["web_search1"] and "outra ferramenta" in out["web_search1"]
    assert "Congonhinhas, 7 de abril de 1949" in out["visit_webpage2"]
    assert out["visit_webpage3"] == (
        "Error fetching the webpage: 404 Client Error: Not Found for url: https://nao-existe.example/x"
    )
    assert '"V": "7851"' in out["visit_webpage4"]
    assert out["wikipedia_search5"].startswith("✅ **Wikipedia Page:** Celso José da Costa")
    assert "título exato: «Irati (Paraná)»" in out["wikipedia_search6"]
    assert out["wikipedia_search7"].startswith("Nenhuma página da Wikipédia encontrada")
    assert "arXiv ID: 1205.2469v1 (q-bio.PE)" in out["arxiv_search8"]
    assert "Spatio-temporal" in out["arxiv_search9"]
    assert out["arxiv_search10"].startswith("Nenhum artigo do arXiv encontrado")
    assert "código `4110706`" in out["ibge_municipios11"]
    assert out["ibge_dados12"].startswith(
        "**População residente** — Congonhinhas - PR, 2000: **7851**"
    )
    assert "https://apisidra.ibge.gov.br/values/t/200/n6/4106001/v/93/p/2000" in out["ibge_dados12"]
    assert out["ibge_dados13"].splitlines()[2].startswith("1. Cáceres - MT — 24495.510")
    assert "não retornou dados de 'pib'" in out["ibge_dados14"]
    assert (
        "Autores (6)" in out["crossref_search15"]
        and "477-486 (10 páginas)" in out["crossref_search15"]
    )
    assert (
        out["crossref_search16"] == "Nenhum registro Crossref encontrado para o DOI '10.9999/nope'."
    )
    assert out["crossref_search17"].startswith("## Resultados Crossref")
    assert out["crossref_search18"] == "Nenhum trabalho encontrado no Crossref para 'xyzzy plugh'."


def test_block_outbound_network_refuses_live_hosts():
    with block_outbound_network(), pytest.raises(OSError):
        socket.create_connection(("93.184.216.34", 443), timeout=1)


def test_observations_are_byte_identical_across_servers(snapshot_dir, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(snapshot_dir, copy)
    with block_outbound_network():
        with BackgroundServer(snapshot_dir) as a:
            first = run_calls(a.url)
        with BackgroundServer(copy) as b:
            second = run_calls(b.url)
    assert first == second


def test_observations_are_byte_identical_across_processes(snapshot_dir, server):
    script = textwrap.dedent(
        f"""
        import json, sys
        sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
        from test_local_tools import run_calls
        from evidencequest.local.runtime import BackgroundServer, block_outbound_network
        with BackgroundServer({str(snapshot_dir)!r}) as srv, block_outbound_network():
            print(json.dumps(run_calls(srv.url)))
        """
    )
    src = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
        env={**__import__("os").environ, "PYTHONPATH": str(src), "PYTHONHASHSEED": "123"},
    )
    assert result.returncode == 0, result.stderr
    other = json.loads(result.stdout.strip().splitlines()[-1])
    with block_outbound_network():
        assert run_calls(server.url) == other


class _FakeResponse:
    def __init__(self, status: int, text: str, url: str = ""):
        self.status_code = status
        self.text = text
        self.url = url
        self.content = text.encode("utf-8")
        self.reason = "OK"
        self.headers = {}

    def json(self):
        return json.loads(self.text)

    def raise_for_status(self):
        import requests

        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error", response=self)


def _emulate_live(services, url: str, params: dict | None) -> _FakeResponse:
    """Answer a *live* URL with the local emulators (raw body, no transport rewrite)."""
    parts = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(parts.query))
    query.update({k: str(v) for k, v in (params or {}).items()})
    path = urllib.parse.unquote(parts.path)
    if parts.netloc == "apisidra.ibge.gov.br":
        status, _c, body = services.ibge.sidra(path[len("/values/") :])
    elif parts.netloc == "servicodados.ibge.gov.br" and path.startswith("/api/v3/"):
        status, _c, body = services.ibge.agregados(path[len("/api/v3/") :], query)
    elif parts.netloc == "servicodados.ibge.gov.br":
        status, _c, body = services.ibge.localidades(path[len("/api/v1/") :], query)
    elif parts.netloc == "api.crossref.org":
        rest = path[len("/works") :].strip("/")
        status, _c, body = services.crossref_work(rest) if rest else services.crossref_query(query)
    elif parts.netloc == "serpapi.com":
        status, _c, body = services.serpapi(query)
    else:
        row = services.store.get(
            schema.WEB,
            __import__("evidencequest.local.canon", fromlist=["canonical_url"]).canonical_url(url),
        )
        status, body = (200, row["body"]) if row else (404, "")
    return _FakeResponse(status, body, url)


def test_local_output_format_equals_live_output_for_the_same_data(server, monkeypatch):
    """Live code path fed the snapshot's raw data == local mode, call for call."""
    import requests

    services = server.app.state.services
    with block_outbound_network():
        local = local_tools(server.url)
        expected = {
            "crossref": local["crossref_search"](doi="10.1590/s0074-02762006000800014"),
            "crossref_q": local["crossref_search"](query="dengue-2 virus mice"),
            "search": local["web_search"](query="Congonhinhas panorama IBGE"),
            "ibge": local["ibge_dados"](indicador="populacao", ano=2000, municipio="Xapuri"),
            "ibge_rank": local["ibge_dados"](indicador="populacao", ano=1991, uf="AC"),
            "visit": local["visit_webpage"](
                url="https://example.org/noticias/matematica-paranaense"
            ),
        }

    def fake_get(*args, **kwargs):
        url = args[1] if args and not isinstance(args[0], str) else args[0]
        return _emulate_live(services, url, kwargs.get("params"))

    monkeypatch.setattr(requests, "get", lambda url, **kw: fake_get(url, **kw))
    monkeypatch.setattr(requests.Session, "get", lambda self, url, **kw: fake_get(url, **kw))
    client = T._IbgeClient(retry_delay=0)
    live = {
        "crossref": T.CrossrefSearchTool()(doi="10.1590/s0074-02762006000800014"),
        "crossref_q": T.CrossrefSearchTool()(query="dengue-2 virus mice"),
        "search": T.RegionGoogleSearchTool(provider="serpapi", api_key="k")(
            query="Congonhinhas panorama IBGE"
        ),
        "ibge": T.IbgeDadosTool(client=client)(indicador="populacao", ano=2000, municipio="Xapuri"),
        "ibge_rank": T.IbgeDadosTool(client=client)(indicador="populacao", ano=1991, uf="AC"),
    }
    from smolagents.default_tools import VisitWebpageTool

    live["visit"] = VisitWebpageTool(max_output_length=10**9)(
        url="https://example.org/noticias/matematica-paranaense"
    )
    assert live == expected


def test_local_tool_set_ignores_serpapi_key(monkeypatch, server):
    monkeypatch.setenv("SERPAPI_API_KEY", "live-key")
    tools = local_tools(server.url)
    assert type(tools["web_search"]).__name__ == "RegionGoogleSearchTool"
    assert tools["web_search"].base_url == server.url
    assert type(tools["visit_webpage"]).__name__ == "LocalVisitWebpageTool"
    monkeypatch.delenv("SERPAPI_API_KEY")
    assert type(local_tools(server.url)["web_search"]).__name__ == "RegionGoogleSearchTool"


def test_local_mode_requires_a_url():
    with pytest.raises(ValueError, match="local_url"):
        utils.build_default_tools(env="local")
    with pytest.raises(ValueError, match="env must be"):
        utils.build_default_tools(env="offline", local_url="http://x")


def test_live_tool_set_is_unchanged(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    tools = {t.name: t for t in utils.build_default_tools()}
    assert type(tools["web_search"]).__name__ == "RegionDuckDuckGoSearchTool"
    assert type(tools["visit_webpage"]).__name__ == "VisitWebpageTool"
    assert all(getattr(t, "base_url", None) is None for t in tools.values())
    assert tools["ibge_dados"].client is T._IBGE_CLIENT


def test_run_eval_local_environment_is_recorded(snapshot_dir, monkeypatch, tmp_path):
    from evidencequest import run_eval

    monkeypatch.chdir(tmp_path)
    args = run_eval.parse_args(
        [
            "--model-type",
            "litellm",
            "--env",
            "local",
            "--local-autostart",
            "--local-data",
            str(snapshot_dir),
        ]
    )
    env = run_eval.setup_tool_environment(args)
    assert env["env"] == "local" and env["local_autostart"] is True
    assert env["snapshot_sha256"] == schema.sha256_file(snapshot_dir / schema.SNAPSHOT_FILE)
    assert env["snapshot_date"] == F.SNAPSHOT_DATE
    assert env["local_url"].startswith("http://127.0.0.1:")
    # the server it started answers
    import requests

    assert requests.get(env["local_url"] + "/healthz", timeout=5).json()["status"] == "ok"

    utils.save_run_config(tmp_path, [], {"model_id": "m"}, run={"env": "local"}, environment=env)
    saved = json.loads((tmp_path / "run_config.json").read_text())
    assert saved["environment"]["snapshot_sha256"] == env["snapshot_sha256"]
    manifest = utils.build_run_manifest(
        cli_flags={},
        model_id="m",
        model_type="litellm",
        revision=None,
        tokenizer_revision=None,
        dtype=None,
        rows=[],
        dataset_source="d",
        split=None,
        prompt_file=None,
        prompt_hash=None,
        max_steps=1,
        num_tries=1,
        executor_timeout=None,
        seed=None,
        run_signature={},
        environment=env,
    )
    assert manifest["environment"]["snapshot_date"] == F.SNAPSHOT_DATE
    assert run_eval.setup_tool_environment(run_eval.parse_args(["--model-type", "litellm"])) == {
        "env": "live"
    }


def test_autostart_without_snapshot_fails_clearly(tmp_path, monkeypatch):
    from evidencequest.local.runtime import resolve_data_dir

    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        resolve_data_dir(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError, match="No local snapshot"):
        resolve_data_dir(None, download=False)


def test_checkpoint_signature_reports_keys_missing_on_either_side(tmp_path):
    utils.save_run_config(tmp_path, [], {"model_id": "m"}, run={"a": 1, "env": "local"})
    problems = utils.validate_checkpoint(tmp_path, {"a": 1})
    assert any("env" in p for p in problems)


def _stub_model(script: list[str]):
    from smolagents.models import ChatMessage, MessageRole, Model
    from smolagents.monitoring import TokenUsage

    class StubModel(Model):
        def __init__(self):
            super().__init__(model_id="stub")
            self.turn = 0

        def generate(
            self,
            messages,
            stop_sequences=None,
            response_format=None,
            tools_to_call_from=None,
            **kwargs,
        ):
            text = script[min(self.turn, len(script) - 1)]
            self.turn += 1
            return ChatMessage(
                role=MessageRole.ASSISTANT,
                content=text,
                token_usage=TokenUsage(input_tokens=1, output_tokens=1),
            )

    return StubModel()


AGENT_SCRIPT = [
    "Pensamento: buscar.\n<code>\nprint(wikipedia_search(query='Celso José da Costa'))\n</code>",
    "Pensamento: dados.\n<code>\nprint(ibge_dados(indicador='populacao', ano=2000, "
    "municipio='Congonhinhas'))\n</code>",
    "Pensamento: pronto.\n<code>\nfinal_answer('7851')\n</code>",
]


def _run_agent(url: str):
    tools = utils.build_default_tools(env="local", local_url=url)
    templates = utils.load_system_prompt(None)
    row = {"id": "t1", "prompt": "Qual era a população em 2000?", "ground_truth": "7851"}
    return utils.execute_single_trace(
        row,
        _stub_model(AGENT_SCRIPT),
        templates,
        max_steps=5,
        executor_timeout=30,
        tools=tools,
    )


def test_agent_loop_runs_on_the_local_server(server, snapshot_dir):
    with block_outbound_network():
        first = _run_agent(server.url)
        with BackgroundServer(snapshot_dir) as other:
            second = _run_agent(other.url)
    assert str(first.final_answer) == "7851" and first.answer_match

    def observations(trace):
        return [s.get("observations") for s in trace.steps if s.get("observations")]

    obs = observations(first)
    assert any("Congonhinhas, 7 de abril de 1949" in o for o in obs)
    assert any("**7851**" in o for o in obs)
    assert obs == observations(second)


def test_missing_local_extra_fails_with_a_clear_message(tmp_path):
    """Default install (no fastapi/uvicorn): live imports work, local mode explains."""
    script = textwrap.dedent(
        """
        import sys
        # pyarrow always comes with `datasets`; the server stack is what the extra adds.
        for name in ("fastapi", "uvicorn"):
            sys.modules[name] = None  # behaves like "not installed"
        from evidencequest import run_eval, utils
        utils.build_default_tools()  # live tool set still builds
        args = run_eval.parse_args(["--model-type", "litellm", "--env", "local",
                                    "--local-autostart"])
        run_eval.setup_tool_environment(args)
        """
    )
    src = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env={**__import__("os").environ, "PYTHONPATH": str(src)},
    )
    assert result.returncode == 1
    assert "pip install -e '.[local]'" in result.stdout + result.stderr


DEEP_URL = "https://deep.example/old-page.htm"
# Unclosed tags nest one level per tag: markdownify recurses past Python's limit.
DEEP_HTML = (
    "<html><head><title>Página antiga</title></head><body>"
    + "<font size=2>" * 3000
    + "Carlos Drummond de Andrade nasceu em Itabira.</body></html>"
)


def test_unconvertible_page_matches_the_live_tool(tmp_path, monkeypatch):
    import types

    from smolagents.default_tools import VisitWebpageTool

    from evidencequest.local import rows as R

    row = R.web_row(DEEP_URL, 200, "text/html", DEEP_HTML, fetched_at=F.FETCHED)
    # Still searchable even though it cannot be rendered.
    assert "Itabira" in row["search_text"] and row["title"] == "Página antiga"
    rows, prov, golden = F.build_rows()
    R.write_snapshot(tmp_path, [*rows, row], prov, golden, snapshot_date=F.SNAPSHOT_DATE)
    with BackgroundServer(tmp_path) as srv, block_outbound_network():
        local = local_tools(srv.url)["visit_webpage"](url=DEEP_URL)

    import requests

    def fake_get(url, timeout=None, **kw):
        return types.SimpleNamespace(text=DEEP_HTML, raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", fake_get)
    live = VisitWebpageTool()(url=DEEP_URL)
    assert live == local == "An unexpected error occurred: maximum recursion depth exceeded"
