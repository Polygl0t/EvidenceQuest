"""Tests for the artifact spill-over store, cap wrapper and retrieval tools."""

import pytest

from evidencequest import artifacts, tools


@pytest.fixture()
def store(tmp_path):
    st = artifacts.ArtifactStore(tmp_path / "artifacts")
    st.set_scope("task-1-a1")
    return st


def test_cap_output_passthrough_when_small(store):
    text = "short output"
    assert artifacts.cap_output(text, tool_name="web_search", store=store, cap_chars=1000) == text


def test_cap_output_spills_and_banners(store):
    text = "linha\n" * 500  # ~3000 chars
    out = artifacts.cap_output(text, tool_name="wikipedia_search", store=store, cap_chars=500)
    assert len(out) < len(text)
    assert "search_artifact" in out and "read_artifact" in out
    assert "wikipedia_search_" in out
    # The full text is on disk and searchable.
    result = store.search("linha")
    assert result["total"] == 500


def test_cap_output_first_line_kept_in_preview(store):
    text = "RESPOSTA 50068\n" + "ruido\n" * 1000
    out = artifacts.cap_output(text, tool_name="wikipedia_search", store=store, cap_chars=500)
    assert out.startswith("RESPOSTA 50068")


def test_cap_output_plain_truncation_without_store():
    text = "x" * 5000
    out = artifacts.cap_output(text, tool_name="web_search", store=None, cap_chars=1000)
    assert "truncad" in out.lower() or "truncated" in out.lower()
    assert "search_artifact" not in out


def test_cap_output_dedup(store):
    text = "abc\n" * 1000
    first = artifacts.cap_output(text, tool_name="web_search", store=store, cap_chars=100)
    second = artifacts.cap_output(text, tool_name="web_search", store=store, cap_chars=100)
    rows = store.list_artifacts()
    assert len(rows) == 1
    rel = rows[0]["path"]
    assert rel in first and rel in second


def test_search_literal_with_context(store):
    store.save("alfa\nbeta\nGAMA\ndelta\n", tool_name="web_search")
    result = store.search("GAMA")
    assert result["total"] == 1
    match = result["matches"][0]
    assert match["text"] == "GAMA"
    assert match["before"] == ["alfa", "beta"]
    assert match["after"] == ["delta"]


def test_search_ignore_case_and_regex(store):
    store.save("Porto Alegre\nporto seguro\n", tool_name="web_search")
    assert store.search("porto")["total"] == 2
    assert store.search("porto", ignore_case=False)["total"] == 1
    assert store.search(r"P\w+to", regex=True)["total"] == 2


def test_search_max_matches(store):
    store.save("\n".join(["x"] * 100), tool_name="web_search")
    result = store.search("x", max_matches=10)
    assert result["total"] == 100
    assert result["shown"] == 10
    assert result["truncated"] is True


def test_search_across_all_artifacts(store):
    store.save("segredo-alfa\n", tool_name="web_search")
    store.save("segredo-beta\n", tool_name="wikipedia_search")
    result = store.search("segredo")
    assert result["total"] == 2


def test_search_no_matches(store):
    store.save("nada\n", tool_name="web_search")
    assert store.search("inexistente")["total"] == 0


def test_search_invalid_regex(store):
    store.save("x\n", tool_name="web_search")
    with pytest.raises(artifacts.ArtifactError):
        store.search("([", regex=True)


def test_read_range(store):
    store.save("\n".join(f"linha {i}" for i in range(1, 21)), tool_name="web_search")
    result = store.read(store.list_artifacts()[0]["path"], start_line=3, end_line=5)
    assert result["text"] == "linha 3\nlinha 4\nlinha 5"
    assert result["total_lines"] == 20


def test_read_max_chars_truncates(store):
    store.save("y" * 5000, tool_name="web_search")
    result = store.read(store.list_artifacts()[0]["path"], max_chars=100)
    assert result["truncated"] is True
    assert len(result["text"]) == 100


def test_read_and_search_with_relative_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    st = artifacts.ArtifactStore("logs/run/artifacts")
    st.set_scope("task-1")
    ref = st.save("a\nfoo\nb\n", tool_name="web_search")
    assert st.read(ref.rel_path)["text"] == "a\nfoo\nb"
    assert st.search("foo", path=ref.rel_path)["total"] == 1


def test_list_artifacts(store):
    assert store.list_artifacts() == []
    store.save("conteudo\n", tool_name="web_search")
    rows = store.list_artifacts()
    assert len(rows) == 1
    assert rows[0]["path"].startswith("task-1-a1/")
    assert rows[0]["lines"] == 1


def test_resolve_rejects_escape(store):
    with pytest.raises(artifacts.ArtifactError):
        store.resolve("../../etc/passwd")


def test_resolve_accepts_bare_filename_and_redundant_prefix(store):
    ref = store.save("dados\n", tool_name="ibge_dados")
    name = ref.rel_path.split("/")[-1]
    assert store.resolve(name).name == name  # bare filename
    assert store.resolve(f"artifacts/{ref.rel_path}").name == name  # redundant root prefix


def test_resolve_directory_name_raises_artifact_error_not_index_error(store):
    """Passing the artifacts folder itself must fail cleanly (used to IndexError)."""
    store.save("dados\n", tool_name="ibge_dados")
    with pytest.raises(artifacts.ArtifactError) as excinfo:
        store.resolve("artifacts")
    assert "directory" in str(excinfo.value)
    assert "ibge_dados_" in str(excinfo.value)  # says what is actually there


@pytest.mark.parametrize(
    "bad_path",
    [
        "x" * 300,  # component longer than NAME_MAX
        "/tmp/" + "y" * 300,  # same, absolute
        "trecho/" + "z" * 4000,  # path longer than PATH_MAX
        "## Resultados da Pesquisa\n\n0. [X](https://example.com)",  # page blob
    ],
)
def test_resolve_rejects_os_illegal_paths_without_os_error(store, bad_path):
    """An over-long/blob path must fail as ArtifactError, never OSError (ENAMETOOLONG)."""
    store.save("dados\n", tool_name="ibge_dados")
    with pytest.raises(artifacts.ArtifactError) as excinfo:
        store.resolve(bad_path)
    message = str(excinfo.value)
    assert "not a valid artifact path" in message
    assert len(message) < 400  # the offending value is not echoed back in full


def test_read_artifact_survives_overlong_path(store):
    store.save("dados\n", tool_name="ibge_dados")
    out = tools.ReadArtifactTool(store).forward("x" * 300)
    assert "Não foi possível ler o artefato (ArtifactError" in out
    assert "OSError" not in out
    assert "x" * 300 not in out
    assert len(out) < 500


def test_search_on_empty_scope_says_nothing_was_saved(store):
    tool = tools.SearchArtifactTool(store)
    assert store.has_artifacts() is False
    out = tool.forward("Censo 2022")
    assert "Nenhum artefato foi salvo" in out
    # It must send the agent elsewhere instead of inviting another search.
    assert "outras ferramentas" in out

    # A scope that does hold a file searches normally again.
    store.save("População residente 2022: 50068\n", tool_name="ibge_dados")
    assert store.has_artifacts() is True
    assert "Nenhum artefato foi salvo" not in tool.forward("População")


class _FakeTool:
    def __init__(self, name):
        self.name = name

    def forward(self, query):
        return f"{query}:" + "Z" * 3000


def test_install_output_cap_wraps_and_caps(store):
    fake = _FakeTool("web_search")
    artifacts.install_output_cap([fake], store, default_cap=500)
    out = fake.forward("q")
    assert "search_artifact" in out
    assert fake._eq_output_cap == 500


def test_install_output_cap_is_idempotent(store):
    fake = _FakeTool("web_search")
    artifacts.install_output_cap([fake], store, default_cap=500)
    wrapped = fake.forward
    artifacts.install_output_cap([fake], store, default_cap=500)
    assert fake.forward is wrapped


def test_install_output_cap_override_and_skip(store):
    small = _FakeTool("web_search")
    skipped = _FakeTool("final_answer")
    artifacts.install_output_cap(
        [small, skipped], store, default_cap=0, overrides={"web_search": 500}
    )
    assert "search_artifact" in small.forward("q")  # override applies
    assert skipped.forward("q").endswith("Z" * 10)  # cap<=0 -> untouched


def test_artifact_tools_roundtrip(store):
    store.save("alfa\ndado 50068\nomega\n", tool_name="wikipedia_search")
    search = tools.SearchArtifactTool(store)
    read = tools.ReadArtifactTool(store)
    listing = tools.ListArtifactsTool(store)

    found = search.forward("50068")
    assert "50068" in found and "ocorrência" in found
    assert "artefato" in listing.forward().lower()
    path = listing.forward().split("**")[1]
    assert "dado 50068" in read.forward(path, start_line=1, end_line=3)


def test_artifact_tools_handle_missing_store():
    assert "Nenhum artefato" in tools.SearchArtifactTool(None).forward("x")
    assert "Nenhum artefato" in tools.ReadArtifactTool(None).forward("some/path")
    assert "Nenhum artefato" in tools.ListArtifactsTool(None).forward()


def test_resolve_bare_filename_stays_in_current_scope(tmp_path):
    """A bare name must never resolve into another trace's scope."""
    st = artifacts.ArtifactStore(tmp_path / "artifacts")
    st.set_scope("0452c2d7-a1")
    st.save_named("memory.md", "memória do outro trace\n")
    st.set_scope("5922b495-a1")

    # This trace has no memory.md: fail instead of reading the other one.
    with pytest.raises(artifacts.ArtifactError):
        st.resolve("memory.md")
    out = tools.ReadArtifactTool(st).forward("memory.md")
    assert "outro trace" not in out

    own = st.save_named("memory.md", "memória deste trace\n")
    assert st.resolve("memory.md") == own.path.resolve()
    assert "deste trace" in tools.ReadArtifactTool(st).forward("memory.md")


def test_resolve_rejects_explicit_path_into_another_scope(tmp_path):
    st = artifacts.ArtifactStore(tmp_path / "artifacts")
    st.set_scope("0452c2d7-a1")
    other = st.save_named("memory.md", "segredo\n")
    st.set_scope("5922b495-a1")
    for form in (other.rel_path, f"artifacts/{other.rel_path}", str(other.path)):
        with pytest.raises(artifacts.ArtifactError, match="current task"):
            st.resolve(form)


def test_resolve_ambiguous_bare_filename_raises(tmp_path):
    st = artifacts.ArtifactStore(tmp_path / "artifacts")
    st.set_scope("t1-a1")
    scope_dir = st.root / "t1-a1"
    (scope_dir / "sub1").mkdir(parents=True)
    (scope_dir / "sub2").mkdir()
    (scope_dir / "sub1" / "dup.md").write_text("um\n")
    (scope_dir / "sub2" / "dup.md").write_text("dois\n")
    with pytest.raises(artifacts.ArtifactError, match="ambiguous"):
        st.resolve("dup.md")
    # The full path still works.
    assert st.resolve("t1-a1/sub1/dup.md").read_text() == "um\n"


def test_resolve_without_scope_ambiguous_across_scopes(tmp_path):
    st = artifacts.ArtifactStore(tmp_path / "artifacts")
    for scope in ("a-a1", "b-a1"):
        st.set_scope(scope)
        st.save_named("memory.md", f"{scope}\n")
    st.clear_scope()
    with pytest.raises(artifacts.ArtifactError, match="ambiguous"):
        st.resolve("memory.md")
    assert st.resolve("b-a1/memory.md").read_text() == "b-a1\n"
