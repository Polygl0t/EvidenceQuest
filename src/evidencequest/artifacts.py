"""
Artifact spill-over: persist oversized tool outputs to disk and retrieve them.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("evidencequest.artifacts")

# Cap applied to a tool output before it is spilled to disk (characters).
DEFAULT_TOOL_OUTPUT_MAX_CHARS = 20000
# How much of an oversized output is shown inline in the observation.
DEFAULT_PREVIEW_CHARS = 8000
# Hard upper bound on a single spilled file (bytes); larger outputs fall back
# to plain in-context truncation so a runaway page cannot fill the disk.
DEFAULT_ARTIFACT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_MAX_MATCHES = 50
DEFAULT_CONTEXT_LINES = 2
DEFAULT_READ_MAX_CHARS = 20000
MAX_MATCH_LIMIT = 500

# A model-supplied `path` is validated before it reaches the filesystem.  Linux
# rejects a path component longer than NAME_MAX (255 bytes) and a whole path
# longer than PATH_MAX (4096 bytes) with `OSError: [Errno 36] File name too long`.
_MAX_PATH_BYTES = 4096
_MAX_NAME_BYTES = 255
_MAX_PATH_ECHO = 80

_ARTIFACT_EXTENSIONS = (".md", ".txt")
_MARKDOWN_TOOLS = {"wikipedia_search", "web_search", "visit_webpage", "arxiv_search"}


class ArtifactError(Exception):
    """Raised for invalid artifact operations (bad path, bad pattern, ...)."""


@dataclass
class ArtifactRef:
    """A saved artifact."""

    path: Path
    rel_path: str
    chars: int
    lines: int
    created: bool


def _slug(text: str) -> str:
    """Filesystem-safe slug for names/scopes."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))[:120].strip("_") or "root"


def _short(text: str, limit: int = _MAX_PATH_ECHO) -> str:
    """Length-capped, single-line rendering of a path for an error message."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class ArtifactStore:
    """Writes oversized tool outputs to disk and reads/searches them back.

    Args:
        root:               Directory that holds every artifact (created if
                            missing).  All paths passed to the retrieval tools
                            are sandboxed to this directory.
        enabled:            When False the store is a no-op (no files written).
        max_artifact_bytes: Skip spilling a single output larger than this.
        manifest_name:      File (under `root`) that records every artifact.
        preview_chars:      How much of an oversized output to inline.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        enabled: bool = True,
        max_artifact_bytes: int = DEFAULT_ARTIFACT_MAX_BYTES,
        manifest_name: str = "manifest.jsonl",
        preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ):
        # Absolute so it matches the resolved paths that `resolve()` returns.
        self.root = Path(root).resolve()
        self.enabled = enabled
        self.max_artifact_bytes = int(max_artifact_bytes)
        self.manifest_name = manifest_name
        self.preview_chars = int(preview_chars)
        self._scope = ""
        self._lock = threading.Lock()
        self._recalls = 0
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    # scope (one per trace/attempt)
    def set_scope(self, scope: str) -> None:
        """Set the sub-directory new artifacts are written to (per trace).

        Also resets the recall counter, so :attr:`recalls` is per attempt.
        """
        self._scope = _slug(scope) if scope else ""
        self.reset_recalls()

    def clear_scope(self) -> None:
        self._scope = ""
        self.reset_recalls()

    # recall bookkeeping (how often the agent actually read content back)
    @property
    def recalls(self) -> int:
        """Retrievals since the scope was set that returned artifact content."""
        return self._recalls

    def record_recall(self) -> None:
        """Count one retrieval that returned content from an existing artifact."""
        with self._lock:
            self._recalls += 1

    def reset_recalls(self) -> None:
        with self._lock:
            self._recalls = 0

    def _base_dir(self) -> Path:
        """Directory searched/listed by default: the scope dir, else the root."""
        if self._scope:
            directory = self.root / self._scope
            directory.mkdir(parents=True, exist_ok=True)
            return directory
        return self.root

    # writing
    def save(
        self, text: str, *, tool_name: str, extension: str = "md", args: dict | None = None
    ) -> ArtifactRef:
        """Persist `text` under the current scope; identical content dedups."""
        if not self.enabled:
            raise ArtifactError("artifact store is disabled")
        data = text if isinstance(text, str) else str(text)
        if len(data.encode("utf-8", "replace")) > self.max_artifact_bytes:
            raise ArtifactError("artifact exceeds the maximum size")

        digest = hashlib.sha1(data.encode("utf-8", "replace")).hexdigest()[:10]
        target_dir = self._base_dir()
        filename = f"{_slug(tool_name)}_{digest}.{extension.lstrip('.')}"
        path = target_dir / filename
        rel_path = path.relative_to(self.root).as_posix()

        created = False
        with self._lock:
            if not path.exists():
                path.write_text(data, encoding="utf-8")
                created = True
                self._append_manifest(rel_path, tool_name, args, len(data), len(data.splitlines()))
        return ArtifactRef(path, rel_path, len(data), max(1, len(data.splitlines())), created)

    def save_named(
        self, name: str, text: str, *, tool_name: str = "memory", args: dict | None = None
    ) -> ArtifactRef:
        """Write `text` to a caller-chosen file name under the current scope.

        Unlike :meth:`save`, the path is chosen by the caller and the file is
        overwritten on every call.  This is what lets a growing document (the
        off-loaded agent memory) keep a stable path that the injected pointers
        and the agent can refer to.
        """
        if not self.enabled:
            raise ArtifactError("artifact store is disabled")
        data = text if isinstance(text, str) else str(text)
        if len(data.encode("utf-8", "replace")) > self.max_artifact_bytes:
            raise ArtifactError("artifact exceeds the maximum size")

        filename = _slug(name)
        if not filename.endswith(_ARTIFACT_EXTENSIONS):
            filename += ".txt"
        target_dir = self._base_dir()
        path = target_dir / filename
        rel_path = path.relative_to(self.root).as_posix()

        created = False
        with self._lock:
            created = not path.exists()
            path.write_text(data, encoding="utf-8")
            if created:
                self._append_manifest(rel_path, tool_name, args, len(data), len(data.splitlines()))
        return ArtifactRef(path, rel_path, len(data), max(1, len(data.splitlines())), created)

    def _append_manifest(self, rel_path, tool_name, args, chars, lines) -> None:
        entry = {
            "time": datetime.now(UTC).isoformat(),
            "scope": self._scope,
            "path": rel_path,
            "tool": tool_name,
            "args": _jsonable_args(args),
            "chars": chars,
            "lines": lines,
        }
        try:
            with (self.root / self.manifest_name).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:  # never let bookkeeping break a run
            pass

    # path resolution (sandboxed)
    def resolve(self, path: str | Path) -> Path:
        """Resolve `path` to a file of the current task, tolerant of form.

        Accepts an absolute path, a path relative to the scope directory or to
        the root, a path that redundantly includes the root's own name, or a
        bare filename.  When a scope is set, every path must land inside the
        scope directory: one trace (or attempt) can never read another's
        artifacts, even by naming them explicitly.  A bare filename is looked
        up only inside the scope (or the root when there is no scope) and is
        rejected when it matches more than one file.
        """
        raw = str(path).strip()
        if not raw:
            raise ArtifactError("empty path")
        self._check_path(raw)

        root = self.root.resolve()
        base = self._base_dir().resolve()

        def _inside(item: Path) -> bool:
            return item == base or base in item.parents

        # 1) Direct forms, most specific first: the scope directory, then the root.
        candidates: list[Path] = []
        candidate = Path(raw)
        if candidate.is_absolute():
            candidates.append(candidate)
        else:
            relative_forms = [raw]
            head, _, tail = raw.partition("/")
            if tail and head == self.root.name:
                # `artifacts/<rel>`-style paths: drop the redundant prefix.
                relative_forms.append(tail)
            for form in relative_forms:
                if base != root:
                    candidates.append(base / form)
                candidates.append(root / form)

        directories: list[Path] = []
        if raw == self.root.name or raw == str(self.root):
            directories.append(base)
        outside_scope = False
        for item in candidates:
            try:
                resolved = item.resolve()
            except OSError:
                continue
            if not resolved.exists():
                continue
            if not _inside(resolved):
                outside_scope = outside_scope or resolved == root or root in resolved.parents
                continue
            if resolved.is_file():
                return resolved
            if resolved.is_dir():
                directories.append(resolved)

        # 2) Bare filename: look it up inside the scope only, and refuse to guess.
        if not directories and not candidate.is_absolute() and candidate.name:
            try:
                matches = sorted(
                    item.resolve()
                    for item in base.rglob(candidate.name)
                    if item.is_file() and _inside(item.resolve())
                )
            except OSError:
                # e.g. ENAMETOOLONG on a name the OS cannot look up: report the
                # path as not found instead of leaking a filesystem error.
                matches = []
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                listing = ", ".join(item.relative_to(root).as_posix() for item in matches[:10])
                raise ArtifactError(
                    f"'{_short(raw)}' is ambiguous: it matches {len(matches)} artifacts "
                    f"({listing}). Pass the full path shown by `list_artifacts`."
                )

        if directories:
            names = sorted(
                item.relative_to(root).as_posix()
                for item in sorted(directories[0].rglob("*"))
                if item.is_file()
            )
            listing = ", ".join(names[:10]) if names else "no files"
            raise ArtifactError(
                f"'{_short(raw)}' is a directory, not an artifact; files available: "
                f"{listing}. Use `list_artifacts` to see the artifacts of this task."
            )
        if outside_scope:
            raise ArtifactError(
                f"'{_short(raw)}' does not belong to the current task; only this task's "
                "artifacts can be read. Use `list_artifacts` to see them."
            )
        raise ArtifactError(
            f"could not find an artifact at '{_short(raw)}' for the current task. "
            "Use `list_artifacts` to see the artifacts of this task."
        )

    @staticmethod
    def _check_path(raw: str) -> None:
        """Reject a `path` the OS could not look up, without touching the filesystem.

        Raises :class:`ArtifactError` for a path longer than
        PATH_MAX, a component longer than NAME_MAX, or a value holding control
        characters.  The message stays short so a pasted page blob cannot flood
        the agent's context.
        """
        encoded = raw.encode("utf-8", "replace")
        components = [part.encode("utf-8", "replace") for part in raw.split("/")]
        if (
            len(encoded) > _MAX_PATH_BYTES
            or any(len(part) > _MAX_NAME_BYTES for part in components)
            or any(ch in raw for ch in "\x00\n\r")
        ):
            raise ArtifactError(
                f"'{_short(raw)}' is not a valid artifact path (too long or containing "
                "control characters). Pass the short path shown by `list_artifacts`, "
                "e.g. '<trace>-a1/visit_webpage_ab12cd34ef.md'."
            )

    def has_artifacts(self) -> bool:
        """Whether the current scope holds any artifact file (cheap: no reads)."""
        return bool(self._iter_files())

    def _iter_files(self, base: Path | None = None) -> list[Path]:
        search_root = base if base is not None else self._base_dir()
        if not search_root.exists():
            return []
        return [
            item
            for item in sorted(search_root.rglob("*"))
            if item.is_file() and item.suffix.lower() in _ARTIFACT_EXTENSIONS
        ]

    # reading / searching
    def list_artifacts(self) -> list[dict]:
        """Metadata for every artifact under the current scope."""
        rows = []
        for item in self._iter_files():
            try:
                text = item.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            rows.append(
                {
                    "path": item.relative_to(self.root).as_posix(),
                    "chars": len(text),
                    "lines": max(1, len(text.splitlines())),
                }
            )
        return rows

    def read(
        self,
        path,
        start_line: int = 1,
        end_line: int | None = None,
        max_chars: int = DEFAULT_READ_MAX_CHARS,
    ) -> dict:
        """Read a 1-based, inclusive line range from an artifact."""
        resolved = self.resolve(path)
        text = resolved.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)

        start = max(1, int(start_line or 1))
        end = total if end_line is None else int(end_line)
        end = min(max(end, start), total) if total else 0
        chunk = "\n".join(lines[start - 1 : end]) if total else ""

        truncated = False
        if max_chars and len(chunk) > max_chars:
            chunk = chunk[:max_chars]
            truncated = True
        return {
            "rel_path": resolved.relative_to(self.root).as_posix(),
            "text": chunk,
            "start": start,
            "end": end,
            "total_lines": total,
            "truncated": truncated,
        }

    def search(
        self,
        pattern: str,
        *,
        path=None,
        regex: bool = False,
        ignore_case: bool = True,
        context_lines: int = DEFAULT_CONTEXT_LINES,
        max_matches: int = DEFAULT_MAX_MATCHES,
    ) -> dict:
        """grep/ctrl-F over one artifact, or over every artifact of the scope."""
        if not isinstance(pattern, str) or not pattern:
            raise ArtifactError("empty pattern")
        flags = re.IGNORECASE if ignore_case else 0
        try:
            compiled = re.compile(pattern if regex else re.escape(pattern), flags)
        except re.error as exc:
            raise ArtifactError(f"invalid regex: {exc}") from exc

        context = max(0, int(context_lines or 0))
        limit = max(1, min(int(max_matches or DEFAULT_MAX_MATCHES), MAX_MATCH_LIMIT))

        targets = [self.resolve(path)] if path is not None else self._iter_files()

        matches: list[dict] = []
        total = 0
        for file in targets:
            try:
                lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            rel = file.relative_to(self.root).as_posix()
            for index, line in enumerate(lines):
                if not compiled.search(line):
                    continue
                total += 1
                if len(matches) < limit:
                    matches.append(
                        {
                            "path": rel,
                            "line": index + 1,
                            "text": line,
                            "before": lines[max(0, index - context) : index],
                            "after": lines[index + 1 : index + 1 + context],
                        }
                    )
        return {
            "matches": matches,
            "total": total,
            "shown": len(matches),
            "truncated": total > len(matches),
        }


def _default_extension(tool_name: str) -> str:
    return "md" if tool_name in _MARKDOWN_TOOLS else "txt"


def _jsonable_args(args) -> dict:
    """Best-effort JSON-safe rendering of a tool's call arguments."""
    if not isinstance(args, dict):
        return {}
    out = {}
    for key, value in args.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        else:
            out[key] = str(value)[:200]
    return out


def _plain_truncation(text: str, cap: int, preview: str) -> str:
    """Fallback used when spilling is disabled or impossible."""
    total = f"{len(text):,}".replace(",", ".")
    shown = f"{len(preview):,}".replace(",", ".")
    lines = max(1, len(text.splitlines()))
    note = (
        f"\n\n⚠️ Saída truncada: mostrando {shown} de {total} caracteres "
        f"({lines} linhas no total). O restante não está disponível."
    )
    return preview + note


def _artifact_banner(text: str, ref: ArtifactRef, preview: str) -> str:
    """Preview + instructions telling the agent how to retrieve the full text."""
    total_c = f"{len(text):,}".replace(",", ".")
    shown_c = f"{len(preview):,}".replace(",", ".")
    total_l = f"{ref.lines:,}".replace(",", ".")
    rel = ref.rel_path
    note = (
        f"\n\n⚠️ Saída truncada: mostrando {shown_c} de {total_c} caracteres "
        f"({total_l} linhas no total).\n"
        f"O conteúdo completo foi salvo em: {rel}\n"
        f"Para procurar um trecho (busca tipo grep):\n"
        f'    search_artifact(path="{rel}", pattern="<termo>")\n'
        f"Para ler um intervalo de linhas:\n"
        f'    read_artifact(path="{rel}", start_line=1, end_line=200)'
    )
    return preview + note


def cap_output(
    text,
    *,
    tool_name: str,
    store: ArtifactStore | None,
    cap_chars: int,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
    extension: str | None = None,
    args: dict | None = None,
):
    """Cap a tool output, spilling the full text to `store` when it is exceeded.

    Returns the text unchanged when it fits; otherwise a preview plus a banner
    pointing at the spilled file (or a plain-truncation note when spilling is
    unavailable).
    """
    if not isinstance(text, str) or not cap_chars or cap_chars <= 0:
        return text
    if len(text) <= cap_chars:
        return text

    preview_chars = max(0, min(int(preview_chars), int(cap_chars)))
    preview = text[:preview_chars]

    ref: ArtifactRef | None = None
    if store is not None and getattr(store, "enabled", False):
        try:
            ref = store.save(
                text,
                tool_name=tool_name,
                extension=extension or _default_extension(tool_name),
                args=args,
            )
        except Exception as exc:  # noqa: BLE001 - fall back to plain truncation
            logger.warning("Artifact spill failed for %s: %s", tool_name, exc)
            ref = None

    if ref is None:
        return _plain_truncation(text, cap_chars, preview)
    return _artifact_banner(text, ref, preview)


def install_output_cap(
    tools,
    store: ArtifactStore | None,
    *,
    default_cap: int = DEFAULT_TOOL_OUTPUT_MAX_CHARS,
    preview_chars: int = DEFAULT_PREVIEW_CHARS,
    overrides: dict | None = None,
):
    """Wrap every tool's `forward` so its output is capped and spilled.

    `overrides` maps a tool name to a custom cap.  Idempotent: a tool that was
    already wrapped is left untouched.  Tools with a non-positive cap are
    skipped (their output is passed through unchanged).
    """
    overrides = overrides or {}
    for tool in tools:
        name = getattr(tool, "name", "")
        if getattr(tool, "_eq_output_cap", None) is not None:
            continue
        cap = overrides.get(name, default_cap)
        if not cap or cap <= 0:
            continue

        original = tool.forward

        def _make_wrapper(original, name, cap):
            @functools.wraps(original)
            def _forward(*args, **kwargs):
                result = original(*args, **kwargs)
                call_args = {}
                if args:
                    call_args["args"] = args
                call_args.update(kwargs)
                return cap_output(
                    result,
                    tool_name=name,
                    store=store,
                    cap_chars=cap,
                    preview_chars=preview_chars,
                    args=call_args,
                )

            return _forward

        tool.forward = _make_wrapper(original, name, cap)
        tool._eq_output_cap = cap
        tool._eq_output_cap_preview = preview_chars
    return tools
