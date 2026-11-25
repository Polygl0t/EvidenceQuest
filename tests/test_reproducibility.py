"""Tests for the harness' reproducibility machinery (utils.py / tools.py)."""

import json
from datetime import UTC, datetime

import arxiv
import pytest
import requests

from evidencequest import utils
from evidencequest.tools import ArxivSearchTool, RegionGoogleSearchTool


def test_hash_rows_deterministic_and_content_sensitive():
    rows = [{"id": "1", "prompt": "p", "ground_truth": "42"}]
    assert utils.hash_rows(rows) == utils.hash_rows(rows)
    assert utils.hash_rows(rows) != utils.hash_rows([dict(rows[0], ground_truth="43")])


def test_output_manager_atomic_and_duplicate(tmp_path):
    mgr = utils.OutputManager(tmp_path)
    trace = utils.TraceRecord(id="a", prompt="p", attempt=1, status="success")
    path = mgr.save_raw_trace(trace)
    assert json.loads(path.read_text())[0]["id"] == "a"
    with pytest.raises(ValueError, match="Duplicate trace"):
        mgr.save_raw_trace(trace)
    assert not list(tmp_path.rglob("*.tmp"))


def test_output_manager_resumes_existing_entries(tmp_path):
    first = utils.OutputManager(tmp_path)
    first.save_raw_trace(utils.TraceRecord(id="a", prompt="p", attempt=1, status="success"))
    second = utils.OutputManager(tmp_path)
    second.save_raw_trace(utils.TraceRecord(id="a", prompt="p", attempt=2, status="success"))
    data = json.loads((tmp_path / "raw_traces" / "traces.json").read_text())
    assert [entry["attempt"] for entry in data] == [1, 2]


def test_save_run_manifest_immutable(tmp_path):
    manifest = {"a": 1}
    utils.save_run_manifest(tmp_path, manifest)
    assert utils.load_run_manifest(tmp_path) == manifest
    with pytest.raises(FileExistsError):
        utils.save_run_manifest(tmp_path, manifest)


def test_validate_checkpoint_signature_mismatch(tmp_path):
    utils.save_run_config(tmp_path, [], {"model_id": "m"}, run={"a": 1})
    problems = utils.validate_checkpoint(tmp_path, {"a": 2})
    assert any("run signature differs" in p for p in problems)


def test_validate_checkpoint_metadata_without_raw_trace(tmp_path):
    (tmp_path / "metadata.jsonl").write_text(
        json.dumps({"id": "x", "attempt": 1, "status": "success"}) + "\n"
    )
    utils.save_run_config(tmp_path, [], {"model_id": "m"}, run={"a": 1})
    problems = utils.validate_checkpoint(tmp_path, {"a": 1})
    assert any("lack a raw trace" in p for p in problems)


def test_check_dependency_pins(tmp_path):
    lock = tmp_path / "requirements.lock"
    lock.write_text("definitely-not-a-real-package==1.2.3\n")
    problems = utils.check_dependency_pins(lock)
    assert any("definitely-not-a-real-package" in p for p in problems)


def test_check_dependency_pins_missing_lock():
    problems = utils.check_dependency_pins("/nonexistent/requirements.lock")
    assert any("not found" in p for p in problems)


def test_append_tool_calls(tmp_path):
    trace = utils.TraceRecord(
        id="b",
        prompt="p",
        attempt=2,
        status="success",
        steps=[
            {
                "_step_type": "ActionStep",
                "step_number": 1,
                "tool_calls": [
                    {"function": {"name": "web_search", "arguments": {"query": "hello"}}}
                ],
                "observations": "## Search Results\n\n[x](http://x)",
            }
        ],
    )
    utils.append_tool_calls(trace, tmp_path)
    lines = (tmp_path / "raw_traces" / "tool_calls.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["tool"] == "web_search"
    assert record["response"] == "## Search Results\n\n[x](http://x)"


class _FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if isinstance(self._payload, dict):
            return self._payload
        raise ValueError("no JSON")


def test_google_search_timeout_retries_then_empty(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(timeout)
        raise requests.Timeout("timed out")

    monkeypatch.setattr("requests.get", fake_get)
    tool = RegionGoogleSearchTool(request_timeout=30)
    result = tool.forward("query")
    assert calls == [30, 30]
    assert "Nenhum resultado encontrado" in result


def test_google_search_retries_once_then_succeeds(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    calls = []
    state = {"first": True}

    def fake_get(url, params=None, timeout=None):
        calls.append(timeout)
        if state["first"]:
            state["first"] = False
            raise requests.Timeout("timed out")
        return _FakeResponse(200, {"organic_results": []})

    monkeypatch.setattr("requests.get", fake_get)
    tool = RegionGoogleSearchTool(request_timeout=30)
    result = tool.forward("query")
    assert calls == [30, 30]
    assert "Nenhum resultado encontrado" in result


def test_serialize_tools_records_request_timeout(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    tool = RegionGoogleSearchTool(request_timeout=17)
    serialized = utils.serialize_tools([tool])
    web_search = next(entry for entry in serialized if entry["name"] == "web_search")
    assert web_search["settings"]["request_timeout"] == 17


def test_manifest_skips_revision_lookup_for_litellm(monkeypatch):
    def fake_resolve(model_id, revision):
        raise AssertionError("resolve_hf_revision must not be called for litellm")

    monkeypatch.setattr(utils, "resolve_hf_revision", fake_resolve)
    manifest = utils.build_run_manifest(
        cli_flags={},
        model_id="deepseek/deepseek-v4-flash",
        model_type="litellm",
        revision=None,
        tokenizer_revision=None,
        dtype=None,
        rows=[],
        dataset_source="d",
        split=None,
        prompt_file=None,
        prompt_hash=None,
        max_steps=20,
        num_tries=3,
        executor_timeout=None,
        seed=None,
        run_signature={},
    )
    assert manifest["model"]["resolved_revision"] is None


def test_manifest_resolves_revision_for_local_models(monkeypatch):
    calls = []

    def fake_resolve(model_id, revision):
        calls.append((model_id, revision))
        return "deadbeef"

    monkeypatch.setattr(utils, "resolve_hf_revision", fake_resolve)
    manifest = utils.build_run_manifest(
        cli_flags={},
        model_id="Qwen/Qwen3-0.6B",
        model_type="transformers",
        revision="main",
        tokenizer_revision=None,
        dtype=None,
        rows=[],
        dataset_source="d",
        split=None,
        prompt_file=None,
        prompt_hash=None,
        max_steps=20,
        num_tries=3,
        executor_timeout=None,
        seed=None,
        run_signature={},
    )
    assert calls == [("Qwen/Qwen3-0.6B", "main")]
    assert manifest["model"]["resolved_revision"] == "deadbeef"


def test_manifest_records_reproducibility_override(monkeypatch):
    def build():
        return utils.build_run_manifest(
            cli_flags={},
            model_id="deepseek/deepseek-v4-flash",
            model_type="litellm",
            revision=None,
            tokenizer_revision=None,
            dtype=None,
            rows=[],
            dataset_source="d",
            split=None,
            prompt_file=None,
            prompt_hash=None,
            max_steps=20,
            num_tries=3,
            executor_timeout=None,
            seed=None,
            run_signature={},
        )

    monkeypatch.delenv("NO_REPRODUCIBILITY_GUARANTEES", raising=False)
    assert build()["reproducibility_override"] is False
    monkeypatch.setenv("NO_REPRODUCIBILITY_GUARANTEES", "true")
    assert build()["reproducibility_override"] is True


def _arxiv_result(
    entry_id: str = "http://arxiv.org/abs/1605.08386v1",
    title: str = "Heat-bath random walks with Markov bases",
    summary: str = "Graphs on lattice points are studied whose edges come from a finite set.",
    published: datetime = datetime(2016, 5, 26, tzinfo=UTC),
    **overrides,
) -> arxiv.Result:
    """Build a real `arxiv.Result` with defaults for the tool tests."""
    fields = {
        "entry_id": entry_id,
        "title": title,
        "summary": summary,
        "published": published,
        "authors": [
            arxiv.Result.Author("Caprice Stanley"),
            arxiv.Result.Author("Tobias Windisch"),
        ],
        "primary_category": "math.CO",
        "categories": ["math.CO", "math.ST"],
        "links": [arxiv.Result.Link("https://arxiv.org/pdf/1605.08386v1", title="pdf")],
    }
    fields.update(overrides)
    return arxiv.Result(**fields)


@pytest.fixture
def stub_arxiv(monkeypatch):
    """Return an installer that stubs `arxiv.Client.results` for one test."""
    captured = {}

    def install(results):
        def fake_results(self, search, offset=0):
            captured["search"] = search
            if isinstance(results, Exception):
                raise results
            return iter(results)

        monkeypatch.setattr("arxiv.Client.results", fake_results)
        return captured

    return install


def test_arxiv_search_formats_paper_metadata(stub_arxiv):
    captured = stub_arxiv([_arxiv_result(doi="10.4204/EPTCS.326.5", journal_ref="EPTCS 326, 2020")])
    tool = ArxivSearchTool(max_results=4)

    output = tool('ti:"Markov bases"', max_results=2)

    assert output.startswith("## Resultados da busca no arXiv")
    assert (
        "[Heat-bath random walks with Markov bases](https://arxiv.org/abs/1605.08386v1)"
    ) in output
    assert "Authors: Caprice Stanley, Tobias Windisch" in output
    assert "Published: 2016-05-26" in output
    assert "arXiv ID: 1605.08386v1 (math.CO)" in output
    assert "Categories: math.CO, math.ST" in output
    assert "Journal ref: EPTCS 326, 2020" in output
    assert "DOI: https://doi.org/10.4204/EPTCS.326.5" in output
    assert "PDF: https://arxiv.org/pdf/1605.08386v1" in output
    assert "Abstract: Graphs on lattice points" in output
    assert captured["search"].query == 'ti:"Markov bases"'
    assert captured["search"].max_results == 2


def test_arxiv_search_fetches_exact_id(stub_arxiv):
    captured = stub_arxiv([_arxiv_result()])

    output = ArxivSearchTool().forward("arXiv:1605.08386")

    assert captured["search"].id_list == ["1605.08386"]
    assert captured["search"].query == ""
    assert "arXiv ID: 1605.08386v1" in output


def test_arxiv_search_normalizes_arguments(stub_arxiv):
    captured = stub_arxiv([])
    tool = ArxivSearchTool(max_results=5)

    assert tool._resolve_max_results(None) == 5
    assert tool._resolve_max_results("not a number") == 5
    assert tool._resolve_max_results(0) == 1
    assert tool._resolve_max_results(999) == 50
    tool.forward("quantum", max_results=0, sort_by="Submitted_Date")
    assert captured["search"].max_results == 1
    assert captured["search"].sort_by is arxiv.SortCriterion.SubmittedDate
    assert tool._sort_criterion("last updated") is arxiv.SortCriterion.LastUpdatedDate
    assert tool._sort_criterion(None) is arxiv.SortCriterion.Relevance
    assert tool._sort_criterion("nonsense") is arxiv.SortCriterion.Relevance


def test_arxiv_search_reports_empty_query_empty_results_and_failure(stub_arxiv):
    stub_arxiv([])
    tool = ArxivSearchTool()

    assert "Nenhuma consulta informada" in tool("   ")
    assert "Nenhum artigo do arXiv encontrado para 'quantum'" in tool("quantum")

    stub_arxiv(arxiv.HTTPError("https://export.arxiv.org/api/query", 3, 503))
    failed = tool("quantum")
    assert "a busca falhou" in failed
    assert "HTTPError" in failed


def test_arxiv_search_truncates_abstract_and_reports_no_results(stub_arxiv):
    stub_arxiv([_arxiv_result(summary="word " * 400)])
    tool = ArxivSearchTool(abstract_max_chars=50)

    output = tool("bases")

    assert output.startswith("## Resultados da busca no arXiv")
    abstract = output.split("Abstract: ", 1)[1]
    assert abstract.endswith("[…]")
    assert len(abstract) <= 60

    stub_arxiv([])
    assert "Nenhum artigo do arXiv encontrado" in tool("bases")


def test_default_tools_include_arxiv_search(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)

    names = [tool.name for tool in utils.build_default_tools()]
    assert "arxiv_search" in names

    ablated = [tool.name for tool in utils.build_default_tools(allowed_tools=["arxiv_search"])]
    assert set(ablated) == {"arxiv_search", "final_answer"}


def test_serialize_tools_records_arxiv_settings():
    tool = ArxivSearchTool(max_results=3)
    serialized = utils.serialize_tools([tool])
    entry = next(item for item in serialized if item["name"] == "arxiv_search")
    assert entry["settings"] == {
        "max_results": 3,
        "abstract_max_chars": 1200,
    }


def test_tool_chain_is_portuguese_only(monkeypatch):
    """There is one (pt-BR) tool chain: no `--language` option, one packaged prompt."""
    from evidencequest import run_eval

    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--model-type", "litellm", "--language", "en"])
    assert utils.DEFAULT_SYSTEM_PROMPT_FILE.name == "system_prompt.yaml"
    assert utils.DEFAULT_SYSTEM_PROMPT_FILE.exists()
    assert utils.prompt_fingerprint()["file"] == str(utils.DEFAULT_SYSTEM_PROMPT_FILE)
    tools = {t.name: t for t in utils.build_default_tools(artifact_spill=False)}
    assert tools["web_search"].region == "br-pt"
    assert tools["wikipedia_search"].language == "pt"
