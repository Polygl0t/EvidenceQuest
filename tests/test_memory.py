"""Tests for off-loaded agent memory: evicted context is spilled, not deleted."""

import pytest

from evidencequest import utils
from evidencequest.artifacts import ArtifactStore
from evidencequest.memory import MEMORY_INDEX_MARKER, MemoryOffloader

LONG = "Observação do IBGE: " + "O" * 4000
COUNT = lambda text: max(1, len(text) // 4)  # noqa: E731
# A trim budget that is reachable: only the two oldest observations of
# `_conversation()` have to be evicted (the protected tail already costs more).
BUDGET = 3000


@pytest.fixture()
def store(tmp_path):
    value = ArtifactStore(tmp_path / "artifacts")
    value.set_scope("2a3db70f-a1")
    return value


@pytest.fixture()
def offloader(store):
    return MemoryOffloader(store)


def test_offload_writes_file_and_returns_pointer(offloader, store):
    pointer = offloader.offload(LONG, fallback="[nota]", role="tool-response", label="ibge_dados")

    assert "[bloco 1]" in pointer
    assert "memory.md" in pointer
    assert pointer != "[nota]"
    # Full text is on disk, with a grep-friendly section header.
    file_text = (store.root / "2a3db70f-a1" / "memory.md").read_text(encoding="utf-8")
    assert "### [bloco 1] — ibge_dados" in file_text
    assert LONG in file_text
    assert store.search("[bloco 1]")["total"] == 1
    assert offloader.snapshot()["blocks"] == 1


def test_offload_dedups_repeated_eviction(offloader):
    first = offloader.offload(LONG, fallback="[nota]", role="tool-response")
    second = offloader.offload(LONG, fallback="[nota]", role="tool-response")

    assert first == second
    assert offloader.snapshot()["blocks"] == 1


def test_offload_skips_short_texts(offloader):
    assert offloader.offload("tiny", fallback="[nota]") == "[nota]"
    assert offloader.has_blocks is False
    assert not (offloader.store.root / "2a3db70f-a1" / "memory.md").exists()


def test_offload_not_worthwhile_when_pointer_would_be_longer(store):
    offloader = MemoryOffloader(store, min_chars=0, digest_chars=200)
    text = "x" * 150
    assert offloader.offload(text, fallback="[nota]") == "[nota]"
    assert offloader.has_blocks is False


def test_offload_disabled_without_store():
    offloader = MemoryOffloader(None)
    assert offloader.enabled is False
    assert offloader.offload(LONG, fallback="[nota]") == "[nota]"


def test_offload_can_be_switched_off(store):
    offloader = MemoryOffloader(store, enabled=False)
    assert offloader.enabled is False
    assert offloader.offload(LONG, fallback="[nota]") == "[nota]"


def test_marker_is_portuguese(store):
    assert "[bloco 1]" in MemoryOffloader(store).offload(LONG, fallback="[n]")


def test_index_lists_blocks(offloader):
    for i in range(3):
        offloader.offload(LONG + f" {i}", fallback="[n]", role="tool-response", label="ibge_dados")
    index = offloader.index_text()
    assert MEMORY_INDEX_MARKER in index
    for marker in ("[bloco 1]", "[bloco 2]", "[bloco 3]"):
        assert marker in index
    assert "memory.md" in index


def test_index_is_empty_without_blocks(offloader):
    assert offloader.index_text() == ""


def test_index_collapses_oldest_entries_when_capped(store):
    offloader = MemoryOffloader(store, index_max_chars=400)
    for i in range(12):
        offloader.offload(LONG + f" {i}", fallback="[n]", role="tool-response", label=f"tool{i}")
    index = offloader.index_text()
    # The newest block is always addressable, the oldest ones collapse.
    assert "[bloco 12]" in index
    assert "[blocos 1-" in index


def _conversation(steps=4, obs_chars=4000):
    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "New task: population of Capivari?"},
    ]
    for i in range(steps):
        messages.append(
            {
                "role": "assistant",
                "content": f"thought {i} ibge_dados(municipio='Capivari') " + "A" * 100,
            }
        )
        messages.append(
            {"role": "tool-response", "content": f"Observation:\nfact {i} " + "O" * obs_chars}
        )
    return messages


def test_trimmer_offloads_instead_of_deleting(offloader, store):
    messages = _conversation()
    out = utils.trim_messages_to_budget(messages, BUDGET, COUNT, offloader=offloader)

    # Something was evicted, and it is recoverable: pointer + file + index.
    pointers = [
        utils._message_text(m) for m in out if "memória offloaded" in utils._message_text(m)
    ]
    assert pointers, "expected at least one pointer"
    assert "memory.md" in pointers[0]
    assert offloader.has_blocks
    file_text = (store.root / "2a3db70f-a1" / "memory.md").read_text(encoding="utf-8")
    assert "fact 0" in file_text
    # The index lives in the task message, which is never trimmed.
    assert MEMORY_INDEX_MARKER in utils._message_text(out[1])
    # The most recent observation is still intact.
    assert "fact 3" in utils._message_text(out[-1])


def test_trimmer_can_retrieve_the_offloaded_fact(offloader, store):
    messages = _conversation()
    utils.trim_messages_to_budget(messages, BUDGET, COUNT, offloader=offloader)
    result = store.search("fact 0")
    assert result["total"] >= 1
    read = store.read(result["matches"][0]["path"], 1, 10)
    assert "memory.md" in read["rel_path"]


def test_trimmer_without_offloader_keeps_plain_note():
    messages = _conversation()
    out = utils.trim_messages_to_budget(messages, BUDGET, COUNT)
    assert not any(MEMORY_INDEX_MARKER in utils._message_text(m) for m in out)
    assert any("truncated to fit" in utils._message_text(m) for m in out)


def test_agent_tools_can_read_the_offloaded_memory(offloader, store):
    from evidencequest import tools

    messages = _conversation()
    utils.trim_messages_to_budget(messages, BUDGET, COUNT, offloader=offloader)

    # The tools the agent already has must be able to find the evicted fact.
    hits = tools.SearchArtifactTool(store).forward(pattern="fact 0")
    assert "memory.md" in hits
    assert "fact 0" in hits
    # ... and to locate a block by its marker.
    markers = tools.SearchArtifactTool(store).forward(pattern="[bloco 1]")
    assert "[bloco 1]" in markers
    listing = tools.ListArtifactsTool(store).forward()
    assert "memory.md" in listing
    read = tools.ReadArtifactTool(store).forward(path="memory.md", start_line=1, end_line=10)
    assert "[bloco 1]" in read


def test_apply_memory_index_is_idempotent(offloader):
    messages = _conversation()
    utils.trim_messages_to_budget(messages, BUDGET, COUNT, offloader=offloader)
    once = utils._message_text(messages[1])
    twice = utils._message_text(utils._apply_memory_index(messages, offloader.index_text())[1])
    assert once.count(MEMORY_INDEX_MARKER) == 1
    assert twice.count(MEMORY_INDEX_MARKER) == 1
    assert twice == once


def test_install_context_trimmer_passes_offloader(offloader):
    class FakeModel:
        def __init__(self):
            self.tokenizer = type(
                "T",
                (),
                {
                    "model_max_length": 4096,
                    "encode": lambda self, t, add_special_tokens=False: list(range(len(t) // 4)),
                },
            )()
            self.seen = None

        def generate(self, messages, *args, **kwargs):
            self.seen = messages
            return "ok"

    model = FakeModel()
    budget = utils.install_context_trimmer(model, 4096, 1000, offloader=offloader)
    assert budget == 4096 - 1000 - utils._CONTEXT_TRIM_RESERVE
    assert model._eq_context_offloader is offloader

    model.generate(_conversation())
    assert offloader.has_blocks
    assert any(MEMORY_INDEX_MARKER in utils._message_text(m) for m in model.seen)


def test_recalls_count_only_retrievals_that_return_content(tmp_path):
    """`memory_recalls` counts content handed back, not artifact-tool call sites."""
    from evidencequest import tools

    store = ArtifactStore(tmp_path / "artifacts")
    store.set_scope("t1-a1")
    search = tools.SearchArtifactTool(store)
    read = tools.ReadArtifactTool(store)
    listing = tools.ListArtifactsTool(store)

    # Nothing saved yet: none of these return artifact content.
    search.forward("Censo")
    read.forward("memory.md")
    listing.forward()
    assert store.recalls == 0

    ref = store.save_named("memory.md", "# Memória\n\n[bloco 1]\nPopulação: 50068\n")
    listing.forward()  # metadata only
    search.forward("inexistente")  # no match
    read.forward("nao-existe.md")  # missing file
    read.forward(ref.rel_path, start_line=2, end_line=2)  # blank line only
    assert store.recalls == 0

    assert "50068" in search.forward("50068")
    assert "50068" in read.forward("memory.md")
    assert store.recalls == 2

    # A new attempt starts from zero.
    store.set_scope("t1-a2")
    assert store.recalls == 0


def test_metadata_and_results_report_memory(tmp_path):
    trace = utils.TraceRecord(id="t1", prompt="p", attempt=1, status=utils.TRACE_STATUS_FAIL)
    trace.metadata = {"memory": {"blocks": 2, "chars": 5000, "recalls": 1, "file": "memory.md"}}
    utils.append_metadata_entry(trace, tmp_path)

    memory = [line for line in (tmp_path / "metadata.jsonl").read_text().splitlines() if line]
    assert '"memory_blocks": 2' in memory[0]

    results = utils.compute_results(tmp_path, num_tries=1)
    assert results["memory_blocks"] == 2
    assert results["memory_offload_attempts"] == 1
    assert results["memory_chars_spilled"] == 5000
    assert results["memory_recalls"] == 1
