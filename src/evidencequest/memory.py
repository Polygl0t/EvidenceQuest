"""
Off-loaded agent memory: evicted context is spilled to a file.

The context trimmer (:func:`utils.trim_messages_to_budget`) shrinks the
conversation before every model call.  Deleting the oldest observations loses
exactly the facts a multi-hop task needs, so instead this module writes them
verbatim into a Markdown file inside the run's artifact scope and replaces
them with a one-line digest plus a pointer.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, replace

from .artifacts import ArtifactStore

# The harness logger is "AgentTraceRecorder"; using a child logger keeps these
# messages visible with the same formatting/handlers as the rest of the run.
logger = logging.getLogger("AgentTraceRecorder.memory")

DEFAULT_MEMORY_FILE_NAME = "memory.md"
# How much of an evicted text is shown inline as a digest.
DEFAULT_DIGEST_CHARS = 200
# Hard cap on the index message that lives inside the task prompt.
DEFAULT_INDEX_MAX_CHARS = 4000
# Cap on the "what was this" label of a block.
DEFAULT_LABEL_CHARS = 80
# Texts shorter than this are never off-loaded: the pointer would cost more
# context than the text it replaces.
DEFAULT_MIN_OFFLOAD_CHARS = 800

# Marker that delimits the index inside the task message (used to keep the
# injection idempotent when a message list is trimmed twice).
MEMORY_INDEX_MARKER = "<!-- eq-memory-index -->"

_WHITESPACE_RE = re.compile(r"\s+")


def _collapse(text: str) -> str:
    """Single-line, whitespace-collapsed rendering of `text`."""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def _truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


@dataclass
class MemoryBlock:
    """One evicted message, stored verbatim in the memory file."""

    id: int
    marker: str
    label: str
    digest: str
    chars: int
    text: str = ""


class MemoryOffloader:
    """Spills evicted context to a file and hands back a pointer to it.

    Args:
        store:            The run's :class:`~artifacts.ArtifactStore`.  The
                          file is written into the store's *current scope*
                          (one scope per task attempt), so the artifact tools
                          find it without any extra wiring.
        enabled:          Master switch (`--no-memory-offload` sets it False).
        file_name:        Name of the memory file inside the scope.
        digest_chars:     Characters of the evicted text shown in the pointer
                          and in the index (0 disables digests).
        index_max_chars:  Hard cap on the injected index.
        label_chars:      Cap on the per-block label.
        min_chars:        Do not off-load texts shorter than this.
    """

    def __init__(
        self,
        store: ArtifactStore | None,
        *,
        enabled: bool = True,
        file_name: str = DEFAULT_MEMORY_FILE_NAME,
        digest_chars: int = DEFAULT_DIGEST_CHARS,
        index_max_chars: int = DEFAULT_INDEX_MAX_CHARS,
        label_chars: int = DEFAULT_LABEL_CHARS,
        min_chars: int = DEFAULT_MIN_OFFLOAD_CHARS,
    ):
        self.store = store
        self.file_name = file_name or DEFAULT_MEMORY_FILE_NAME
        self.digest_chars = max(0, int(digest_chars or 0))
        self.index_max_chars = max(0, int(index_max_chars or 0))
        self.label_chars = max(1, int(label_chars or DEFAULT_LABEL_CHARS))
        self.min_chars = max(0, int(min_chars or 0))
        self._enabled = bool(enabled)
        self._blocks: list[MemoryBlock] = []
        self._seen: dict[str, MemoryBlock] = {}
        self._chars_spilled = 0
        self._file_rel = ""

    # state
    @property
    def enabled(self) -> bool:
        """True when off-loading can actually write files."""
        return bool(self._enabled and self.store is not None and self.store.enabled)

    @property
    def has_blocks(self) -> bool:
        return bool(self._blocks)

    def reset(self) -> None:
        """Forget everything (call once per task attempt)."""
        self._blocks = []
        self._seen = {}
        self._chars_spilled = 0
        self._file_rel = ""

    def snapshot(self) -> dict:
        """Counters for the trace metadata / results.json."""
        return {
            "blocks": len(self._blocks),
            "chars": self._chars_spilled,
            "file": self._file_rel,
        }

    # off-loading
    def offload(
        self,
        text: str,
        *,
        fallback: str,
        role: str = "",
        label: str = "",
    ) -> str:
        """Spill `text` and return the pointer that replaces it.

        Returns `fallback` (the plain "truncated" note) whenever off-loading is
        unavailable, impossible or not worthwhile, so the caller can always use
        the return value verbatim.
        """
        if not self.enabled or not text:
            return fallback
        text = str(text)
        if len(text) < self.min_chars:
            return fallback

        digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()
        block = self._seen.get(digest)
        if block is not None:
            # The same eviction is re-derived on every step; reuse the block.
            return self._pointer(block)

        block = MemoryBlock(
            id=len(self._blocks) + 1,
            marker=self._marker(len(self._blocks) + 1),
            label=_truncate(_collapse(label) or self._role_label(role), self.label_chars),
            digest=_truncate(_collapse(text), self.digest_chars),
            chars=len(text),
            text=text,
        )
        # The pointer is built twice on purpose: once here (before the file
        # exists) to make sure replacing the text actually frees context, and
        # once after the write so the file path it names is the final one.
        if len(self._pointer(block)) >= len(text):
            # Replacing a short text with a longer pointer frees nothing.
            return fallback

        self._blocks.append(block)
        self._seen[digest] = block
        self._chars_spilled += len(text)
        if not self._write_file():
            self._blocks.pop()
            del self._seen[digest]
            self._chars_spilled -= len(text)
            return fallback

        logger.info(
            "🧠 Memória offloaded: %s %s (%s chars) → %s",
            block.marker,
            f"({block.label})" if block.label else "",
            f"{block.chars:,}".replace(",", "."),
            self._file_rel,
        )
        # Rebuild the pointer now that the file path is known, so a later
        # dedup hit (the same eviction re-derived on the next step) renders
        # exactly the same text.
        return self._pointer(block)

    def _write_file(self) -> bool:
        """Rewrite the whole memory file (it is small and grows slowly)."""
        try:
            ref = self.store.save_named(self.file_name, self._render_file(), tool_name="memory")
        except Exception as exc:  # noqa: BLE001 - never break a run over memory
            logger.warning("⚠️  Memory file could not be written: %s", exc)
            self._file_rel = ""
            return False
        self._file_rel = ref.rel_path
        return True

    def _render_file(self) -> str:
        header = (
            "# Memória offloaded\n\n"
            "Arquivo mantido pelo harness: trechos do contexto (observações e raciocínio) "
            "salvos verbatim antes de serem removidos do prompt para liberar espaço. "
            "Use `search_artifact` / `read_artifact` para lê-los de volta.\n"
        )
        sections = [header]
        for block in self._blocks:
            sections.append(
                f"\n### {block.marker}"
                + (f" — {block.label}" if block.label else "")
                + f"\n<!-- chars: {block.chars} -->\n\n{block.text}\n"
            )
        return "\n".join(sections)

    # rendering
    def _marker(self, index: int) -> str:
        return f"[bloco {index}]"

    def _role_label(self, role: str) -> str:
        role = str(role or "").lower()
        if role in ("tool-response", "tool"):
            return "observação de ferramenta"
        if role == "assistant":
            return "raciocínio/código"
        return role or "contexto"

    def _pointer(self, block: MemoryBlock) -> str:
        file_name = self._file_rel or self.file_name
        head = (
            f"[memória offloaded · {block.marker}"
            + (f" · {block.label}" if block.label else "")
            + "]"
        )
        parts = [head]
        if block.digest:
            parts.append(f'"{block.digest}"')
        parts.append(
            f"Conteúdo completo em `{file_name}` — recupere com "
            f'search_artifact(pattern="{block.marker}") ou '
            f'read_artifact(path="{file_name}", start_line=…).'
        )
        return " ".join(parts)

    def _entry_line(self, block: MemoryBlock) -> str:
        line = f"- {block.marker}"
        if block.label:
            line += f" {block.label}"
        if block.digest:
            line += f' — "{block.digest}"'
        return line

    def index_text(self) -> str:
        """Compact index of every off-loaded block (empty when there is none).

        The index is injected into the *task* message, which the trimmer never
        touches, so a pointer to a block survives even after the message that
        carried it has been dropped.
        """
        if not self._blocks or self.index_max_chars <= 0:
            return ""
        file_name = self._file_rel or self.file_name
        head = [
            MEMORY_INDEX_MARKER,
            "## Memória offloaded (contexto antigo)",
            f"Trechos antigos foram salvos em `{file_name}` para liberar espaço. "
            f'Recupere um bloco com search_artifact(pattern="[bloco N]") '
            f'(busca por termo) ou read_artifact(path="{file_name}", start_line=…).',
        ]

        blocks = list(self._blocks)
        text = "\n".join(head + [self._entry_line(b) for b in blocks])
        if len(text) <= self.index_max_chars:
            return text

        # 1) Drop the digest from the oldest entries first (their pointers stay).
        for position in range(len(blocks)):
            if len(text) <= self.index_max_chars:
                break
            if not blocks[position].digest:
                continue
            blocks[position] = replace(blocks[position], digest="")
            text = "\n".join(head + [self._entry_line(b) for b in blocks])

        # 2) Still too long: collapse the oldest entries into a range line.
        collapsed = 0
        while len(text) > self.index_max_chars and collapsed < len(blocks) - 1:
            collapsed += 1
            remaining = blocks[collapsed:]
            collapse_line = (
                f"- [blocos {blocks[0].id}-{remaining[0].id - 1}] "
                f"{collapsed} bloco(s) offloaded — veja `{file_name}`"
            )
            text = "\n".join(head + [collapse_line] + [self._entry_line(b) for b in remaining])
        return text


def memory_offloader_from_args(store, args):
    """Build an offloader from parsed CLI args (or None when disabled)."""
    if store is None or not getattr(args, "memory_offload", False):
        return None
    return MemoryOffloader(
        store,
        enabled=True,
        file_name=getattr(args, "memory_file_name", DEFAULT_MEMORY_FILE_NAME),
        digest_chars=getattr(args, "memory_digest_chars", DEFAULT_DIGEST_CHARS),
        index_max_chars=getattr(args, "memory_index_max_chars", DEFAULT_INDEX_MAX_CHARS),
    )
