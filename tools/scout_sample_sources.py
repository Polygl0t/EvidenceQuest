"""Scout long-lived archival sources when authoring new EvidenceQuest tasks.

Given a topic, this tool pulls **one random page per source** out of the
long-lived families recommended for the benchmark, and extracts the kinds of facts
EvidenceQuest questions are woven from (numbers, dates, quantities, named entities)
so an author can turn them into samples afterwards.

Usage:
    # One random page per source:
    python tools/scout_sample_sources.py --query "café no Paraná"

    # Only the statistic and patent families, reproducible:
    python tools/scout_sample_sources.py --query "café no Paraná" \\
        --sources statistics patents --seed 7

    # Readable review sheet instead of JSON Lines:
    python tools/scout_sample_sources.py --query "café no Paraná" \\
        --format markdown --out seeds/cafe.md

    # Snapshot a specific page instead of letting the tool search for one:
    python tools/scout_sample_sources.py --query "censo 2022" \\
        --wayback-url https://www.ibge.gov.br/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from html import unescape
from pathlib import Path
from urllib.parse import urlparse

import arxiv
import requests
from ddgs import DDGS
from markdownify import markdownify

USER_AGENT = "EvidenceQuest-sample-scout/0.1 (+https://github.com/Polygl0t/EvidenceQuest)"
DEFAULT_TIMEOUT = 30.0
DEFAULT_EXCERPT_CHARS = 800
DEFAULT_RESULTS_PER_LOOKUP = 25
DEFAULT_FETCH_ATTEMPTS = 6
MAX_FACTS = 15
_MAX_HTML_BYTES = 250_000
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_REQUEST_GAP = 1.0  # seconds between two requests to the same host
_ARXIV_MIN_RELEVANCE = 0.5  # share of query terms an arXiv hit must contain

_IBGE_AGREGADOS_URL = "https://servicodados.ibge.gov.br/api/v3/agregados"
_IBGE_LOCALIDADES_URL = "https://servicodados.ibge.gov.br/api/v1/localidades"
_SIDRA_URL = "https://apisidra.ibge.gov.br/values"
_CROSSREF_URL = "https://api.crossref.org/works"
# SciELO's DOI prefix: Brazilian journals, the Crossref records the benchmark cites.
_CROSSREF_BRAZIL_PREFIX = "10.1590"
_GOOGLE_PATENTS_URL = "https://patents.google.com/xhr/query"
_IA_SEARCH_URL = "https://archive.org/advancedsearch.php"
_IA_METADATA_URL = "https://archive.org/metadata"
_WAYBACK_AVAILABILITY_URL = "https://archive.org/wayback/available"

# Fact-extraction heuristics.  Everything is bounded to stay linear on long
# texts; the patterns only need to surface *candidate* facts for a human.
_MONTHS = (
    "janeiro|fevereiro|março|marco|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro"
)
_FACT_PATTERNS = (
    re.compile(rf"\b\d{{1,2}}(?:º|°)?\s+de\s+(?:{_MONTHS})\s+de\s+\d{{4}}\b", re.I),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(
        r"\b\d[\d.,]*\s*(?:%|km²|km2|m²|m2|ha\b|hectares?|habitantes?|hab\.|"
        r"metros?|kg|quilogramas?|t\b|toneladas?|US\$|R\$|USD|milhões|bilhões)",
        re.I,
    ),
    re.compile(r"\b\d{1,3}(?:\.\d{3})+(?:,\d+)?\b"),
    re.compile(r"\b(?:1[5-9]\d{2}|20\d{2})\b"),
    re.compile(
        r"\b[A-ZÀ-Þ][\wÀ-ÿ'’-]{2,}"
        r"(?:\s+(?:de|da|do|das|dos|e|of|the|and|von|van)\s+|\s+)"
        r"[A-ZÀ-Þ][\wÀ-ÿ'’-]{2,}"
    ),
)


class SourceError(RuntimeError):
    """A source could not be reached, or matched nothing for the query."""


@dataclass
class Context:
    """Shared HTTP and sampling configuration for every fetcher."""

    session: requests.Session
    timeout: float = DEFAULT_TIMEOUT
    excerpt_chars: int = DEFAULT_EXCERPT_CHARS
    wayback_urls: list[str] = field(default_factory=list)
    wayback_from: date = date(2010, 1, 1)
    wayback_to: date = date(2026, 1, 1)
    _cache: dict = field(default_factory=dict, repr=False)


@dataclass
class Seed:
    """One randomly picked page plus the facts it could contribute."""

    source: str
    family: str
    source_detail: str
    query: str
    title: str
    url: str
    excerpt: str
    facts: list[str] = field(default_factory=list)
    answer_type_hint: str = "exact"
    # Harness tool calls that retrieve this page/value (what an agent would run).
    tool_calls: list[str] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    retrieved_at: str = ""

    def __post_init__(self) -> None:
        if not self.retrieved_at:
            self.retrieved_at = _timestamp()

    @property
    def seed_id(self) -> str:
        """Stable identifier of the scouted page (not a sample `id`)."""
        raw = f"{self.source}|{self.url}|{self.query}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def to_record(self) -> dict:
        """Return the JSON-serialisable seed record."""
        record = {"kind": "evidencequest-seed", "seed_id": self.seed_id}
        record.update(asdict(self))
        return record


@dataclass(frozen=True)
class Source:
    """A registered fetcher and the metadata needed to report on it."""

    name: str
    family: str
    detail: str
    fetch: Callable[[str, random.Random, Context], Seed]


def _timestamp() -> str:
    """Return the current local timestamp with its UTC offset."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _collapse(text: str | None) -> str:
    """Collapse all whitespace in `text` into single spaces."""
    return " ".join((text or "").split())


def _strip_tags(html: str) -> str:
    """Convert an HTML fragment to plain text, falling back to a tag strip."""
    try:
        return markdownify(html)
    except Exception:  # pragma: no cover - markdownify rarely fails, stay safe
        return re.sub(r"<[^>]+>", " ", html)


def _dedupe(values: list[str]) -> list[str]:
    """Drop case-insensitive duplicates while preserving order."""
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(value)
    return unique


def extract_facts(text: str | None, limit: int = MAX_FACTS) -> list[str]:
    """Extract candidate numeric, date and entity facts from `text`.

    Args:
        text: Any plain text (an article extract, a snippet, a description).
        limit: Maximum number of facts to return.

    Returns:
        De-duplicated facts in order of first appearance, most answer-like
        types (dates, quantities) first.
    """
    found: list[str] = []
    for pattern in _FACT_PATTERNS:
        for match in pattern.finditer(text or ""):
            value = _collapse(match.group(0)).strip(" .,;:")
            if 1 < len(value) <= 60:
                found.append(value)
        if len(found) >= limit * 4:  # enough raw material, stop scanning
            break
    return _dedupe(found)[:limit]


def _throttle(ctx: Context, url: str) -> None:
    """Keep a minimum gap between two requests to the same host.

    Several of the scouted APIs are undocumented and rate-limit bursts, so the
    tool stays polite by default instead of hammering a host.
    """
    host = urlparse(url).netloc
    previous = ctx._cache.get(f"last_request:{host}")
    if previous is not None:
        remaining = _REQUEST_GAP - (time.monotonic() - previous)
        if remaining > 0:
            time.sleep(remaining)
    ctx._cache[f"last_request:{host}"] = time.monotonic()


def _fold(text: str) -> str:
    """Lowercase `text` and strip accents, for tolerant term matching."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def get_json(
    url: str,
    params=None,
    *,
    ctx: Context,
    attempts: int = 3,
) -> tuple[object | None, str | None]:
    """GET `url` and decode JSON, retrying transient failures.

    Returns:
        `(payload, None)` on success, `(None, friendly_message)` otherwise.
        Errors are returned rather than raised so callers can degrade.
    """
    last_error = ""
    for attempt in range(1, attempts + 1):
        _throttle(ctx, url)
        try:
            with ctx.session.get(url, params=params, timeout=ctx.timeout) as response:
                if response.status_code in {404, 410}:
                    return None, f"{url} returned {response.status_code}"
                if response.status_code in _RETRYABLE_STATUS:
                    last_error = f"HTTP {response.status_code}"
                    if attempt == attempts:
                        break
                    time.sleep(min(2**attempt, 8))  # 429/503 mean "come back later"
                    continue
                response.raise_for_status()
                return response.json(), None
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == attempts:
                break
            time.sleep(1.5 * attempt)
    return None, f"{url} unreachable after {attempts} attempts ({last_error})"


def get_html(
    url: str, *, ctx: Context, limit: int = _MAX_HTML_BYTES
) -> tuple[str | None, str | None]:
    """GET `url` and read at most `limit` bytes of its body.

    Returns:
        `(html, None)` on success, `(None, friendly_message)` otherwise.
    """
    try:
        _throttle(ctx, url)
        with ctx.session.get(url, timeout=ctx.timeout, stream=True) as response:
            response.raise_for_status()
            raw = response.raw.read(limit, decode_content=True)
    except requests.RequestException as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return raw.decode("utf-8", errors="replace"), None


def _html_title(html: str) -> str:
    """Return the collapsed contents of the HTML `<title>` element, if any."""
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    return _collapse(unescape(match.group(1))) if match else ""


def _first(payload, key: str, default=None):
    """Return `key` from a mapping, tolerating `None` payloads."""
    return payload.get(key, default) if isinstance(payload, dict) else default


def fetch_wikipedia(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random Portuguese Wikipedia article among the search hits for `query`."""
    api = "https://pt.wikipedia.org/w/api.php"
    payload, error = get_json(
        api,
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 10,
            "srnamespace": 0,
            "format": "json",
            "formatversion": 2,
        },
        ctx=ctx,
    )
    if error:
        raise SourceError(error)
    hits = _first(payload, "query", {}).get("search", [])
    if not hits:
        raise SourceError(f"no pt.wikipedia.org article matched {query!r}")
    hit = rng.choice(hits)
    title = hit["title"]

    details, error = get_json(
        api,
        {
            "action": "query",
            "prop": "extracts|info|pageprops",
            "explaintext": 1,
            "inprop": "url",
            "pprop": "wikibase_item",
            "redirects": 1,
            "titles": title,
            "format": "json",
            "formatversion": 2,
        },
        ctx=ctx,
    )
    pages = _first(_first(details, "query", {}), "pages", []) or []
    page = pages[0] if pages else {}
    body = _collapse(page.get("extract")) or _collapse(
        re.sub(r"<[^>]+>", " ", hit.get("snippet", ""))
    )
    url = page.get("fullurl") or f"https://pt.wikipedia.org/wiki/{title.replace(' ', '_')}"

    return Seed(
        source="wikipedia",
        family="wikipedia",
        source_detail="pt.wikipedia.org",
        tool_calls=[f"wikipedia_search(query={title!r})"],
        query=query,
        title=title,
        url=url,
        excerpt=body[: ctx.excerpt_chars],
        facts=extract_facts(f"{title}. {body}"),
        answer_type_hint="entity",
        provenance={
            "search_hits": len(hits),
            "pageid": page.get("pageid"),
            "wordcount": hit.get("wordcount"),
            "wikibase_item": _first(page.get("pageprops", {}), "wikibase_item"),
            "article_chars": len(body),
        },
    )


def fetch_arxiv(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random arXiv preprint among the search hits for `query`.

    arXiv is English-only and matches terms literally, so Portuguese topics often find
    nothing; the facts it yields (dates, ids, author counts) are language-neutral.
    """
    terms = [_fold(term) for term in re.split(r"\W+", query) if len(term) > 2]
    search_query = " AND ".join(f"all:{term}" for term in terms) or f"all:{query}"
    client = arxiv.Client(page_size=DEFAULT_RESULTS_PER_LOOKUP, delay_seconds=1.0, num_retries=2)
    try:
        results = list(
            client.results(arxiv.Search(query=search_query, max_results=DEFAULT_RESULTS_PER_LOOKUP))
        )
        if not results:  # multi-word Portuguese topics often need the raw query
            search_query = f"all:{query}"
            results = list(
                client.results(
                    arxiv.Search(query=search_query, max_results=DEFAULT_RESULTS_PER_LOOKUP)
                )
            )
    except Exception as exc:  # noqa: BLE001 - arXiv surfaces many transport errors
        raise SourceError(f"arXiv request failed ({type(exc).__name__}: {exc})") from exc
    results = [paper for paper in results if _arxiv_relevant(paper, terms)]
    if not results:
        raise SourceError(
            f"no arXiv preprint about {', '.join(terms) or query!r} — arXiv is English-only "
            "and matches terms literally"
        )
    paper = rng.choice(results)
    summary = _collapse(paper.summary)

    return Seed(
        source="arxiv",
        family="arxiv",
        source_detail="export.arxiv.org",
        tool_calls=[f"arxiv_search(query={paper.get_short_id()!r})"],
        query=query,
        title=_collapse(paper.title),
        url=paper.entry_id,
        excerpt=summary[: ctx.excerpt_chars],
        facts=extract_facts(f"{paper.title}. {summary}. {paper.comment or ''}"),
        answer_type_hint="entity",
        provenance={
            "arxiv_id": paper.get_short_id(),
            "published": paper.published.date().isoformat() if paper.published else None,
            "updated": paper.updated.date().isoformat() if paper.updated else None,
            "primary_category": paper.primary_category,
            "categories": list(paper.categories),
            "authors": len(paper.authors),
            "doi": paper.doi,
            "journal_ref": paper.journal_ref,
            "comment": paper.comment,
            "search_query": search_query,
            "search_hits": len(results),
        },
    )


def _arxiv_relevant(paper: arxiv.Result, terms: list[str]) -> bool:
    """Return whether `paper` mentions enough of `terms` to be usable material."""
    if not terms:
        return True
    haystack = _fold(f"{paper.title} {paper.summary}")
    hits = sum(1 for term in terms if term in haystack)
    return hits >= max(1, int(len(terms) * _ARXIV_MIN_RELEVANCE))


def fetch_crossref(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random Crossref work for `query`, Brazilian (SciELO) journals first.

    Records carry the facts bibliometric tasks are woven from: author count, page
    range and page count, volume, publication year and journal.
    """
    params = {
        "query.bibliographic": query,
        "rows": DEFAULT_RESULTS_PER_LOOKUP,
        "select": "DOI,title,author,issued,container-title,volume,issue,page,publisher,type",
    }
    items: list[dict] = []
    scope = ""
    for candidate_scope, extra in (
        (f"prefix:{_CROSSREF_BRAZIL_PREFIX}", {"filter": f"prefix:{_CROSSREF_BRAZIL_PREFIX}"}),
        ("all", {}),
    ):
        scope = candidate_scope
        payload, error = get_json(_CROSSREF_URL, {**params, **extra}, ctx=ctx)
        if error:
            raise SourceError(error)
        items = [
            item
            for item in _first(_first(payload, "message", {}), "items", []) or []
            if item.get("DOI") and item.get("title")
        ]
        if items:
            break
    if not items:
        raise SourceError(f"no Crossref work matched {query!r}")
    item = rng.choice(items)

    doi = item["DOI"]
    title = _collapse(item["title"][0])
    authors = item.get("author") or []
    names = [
        _collapse(f"{author.get('given', '')} {author.get('family', '')}") or author.get("name", "")
        for author in authors
    ]
    year = _crossref_year(item.get("issued"))
    journal = _collapse((item.get("container-title") or [""])[0])
    pages = str(item.get("page") or "")
    page_count = _page_count(pages)
    details = [
        f"Autores ({len(authors)}): {'; '.join(name for name in names if name)}" if authors else "",
        f"Ano: {year}" if year else "",
        f"Publicado em: {journal}" if journal else "",
        f"Volume: {item['volume']}" if item.get("volume") else "",
        (f"Páginas: {pages}" + (f" ({page_count} páginas)" if page_count else "")) if pages else "",
    ]
    excerpt = ". ".join(part for part in details if part)
    counts = [f"{len(authors)} autores"] if authors else []
    counts += [f"{page_count} páginas"] if page_count else []

    return Seed(
        source="crossref",
        family="crossref",
        source_detail=f"api.crossref.org ({scope})",
        query=query,
        title=title,
        url=f"https://doi.org/{doi}",
        excerpt=excerpt[: ctx.excerpt_chars],
        facts=_dedupe(counts + extract_facts(f"{title}. {excerpt}")),
        answer_type_hint="integer",
        tool_calls=[f"crossref_search(doi={doi!r})"],
        provenance={
            "doi": doi,
            "type": item.get("type"),
            "author_count": len(authors),
            "year": year,
            "container": journal,
            "publisher": item.get("publisher"),
            "volume": item.get("volume"),
            "issue": item.get("issue"),
            "pages": pages or None,
            "page_count": page_count,
            "search_scope": scope,
            "search_hits": len(items),
            "api_url": f"{_CROSSREF_URL}/{doi}",
        },
    )


def _crossref_year(issued) -> int | None:
    """Publication year from a Crossref `issued` date block."""
    parts = _first(issued, "date-parts", []) or []
    if parts and isinstance(parts[0], list) and parts[0] and isinstance(parts[0][0], int):
        return parts[0][0]
    return None


def _page_count(pages: str) -> int | None:
    """`end - start + 1` for a page range such as `477-486` or `e477-e486`."""
    match = re.fullmatch(r"[A-Za-z]?(\d+)\s*[-–]\s*[A-Za-z]?(\d+)", pages.strip())
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    return end - start + 1 if end >= start else None


_IA_FIELDS = ("identifier", "title", "year", "date", "creator", "language", "collection")


def fetch_internet_archive(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random Portuguese-language Internet Archive text matching `query`."""
    search_terms = f"({query}) AND mediatype:(texts) AND language:(por)"
    params: list[tuple[str, object]] = [("q", search_terms)]
    params += [("fl[]", name) for name in _IA_FIELDS]
    params += [("rows", DEFAULT_RESULTS_PER_LOOKUP), ("page", 1), ("sort[]", "random")]
    params += [("output", "json")]

    payload, error = get_json(_IA_SEARCH_URL, params, ctx=ctx)
    if error:
        raise SourceError(error)
    docs = _first(_first(payload, "response", {}), "docs", [])
    if not docs:
        raise SourceError(f"no Portuguese archive.org text matched {query!r}")
    doc = rng.choice(docs)
    identifier = doc["identifier"]

    metadata, error = get_json(f"{_IA_METADATA_URL}/{identifier}", ctx=ctx)
    item = _first(metadata, "metadata", {}) if not error else {}
    description = _collapse(
        re.sub(r"<[^>]+>", " ", " ".join(_as_list(_first(item, "description"))) or "")
    )
    title = _collapse(" ".join(_as_list(_first(item, "title"))) or doc.get("title") or identifier)
    excerpt = description or _collapse(" ".join(_as_list(_first(item, "subject"))))

    return Seed(
        source="internet_archive",
        family="internet_archive",
        source_detail="archive.org (language:por)",
        tool_calls=[f"visit_webpage(url='https://archive.org/details/{identifier}')"],
        query=query,
        title=title,
        url=f"https://archive.org/details/{identifier}",
        excerpt=excerpt[: ctx.excerpt_chars] or "(no description on the item page)",
        facts=extract_facts(f"{title}. {description}. {doc.get('year') or ''}"),
        answer_type_hint="integer" if doc.get("year") else "entity",
        provenance={
            "identifier": identifier,
            "year": doc.get("year") or _first(item, "year"),
            "date": _first(item, "date"),
            "creator": _first(item, "creator"),
            "collection": _first(item, "collection"),
            "search_hits": _first(_first(payload, "response", {}), "numFound"),
            "metadata_url": f"{_IA_METADATA_URL}/{identifier}",
        },
    )


def _as_list(value) -> list:
    """Coerce an Internet Archive metadata value into a list."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def fetch_wayback(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random historical snapshot of a (Portuguese) page related to `query`.

    Candidate URLs come from `--wayback-url` when given, otherwise from a web
    search restricted to Brazil/Portuguese; Portuguese-looking sites are tried first.  The snapshot timestamp is drawn
    uniformly from the `--wayback-from`/`--wayback-to` window, which is what
    makes the result usable for `TEMPORAL-SNAPSHOT` questions.
    """
    candidates = ctx.wayback_urls or _web_search_urls(query, rng, ctx)
    if not candidates:
        raise SourceError("no candidate URL found (pass --wayback-url to pin one)")
    preferred = [url for url in candidates if _looks_portuguese(url)]
    ordered = preferred + [url for url in candidates if url not in preferred]

    wanted = _random_day(rng, ctx.wayback_from, ctx.wayback_to)
    snapshot_url = ""
    closest: dict = {}
    target = ordered[0]
    last_error = ""
    for target in ordered[:DEFAULT_FETCH_ATTEMPTS]:
        snapshot_url, closest, last_error = _wayback_snapshot(target, wanted, ctx)
        if snapshot_url:
            break
    if not snapshot_url:
        raise SourceError(f"no snapshot for {len(ordered)} candidate page(s) ({last_error})")

    html, error = get_html(snapshot_url, ctx=ctx)
    text = _strip_tags(html) if html else ""
    title = _html_title(html) if html else ""
    if not title:
        title = _collapse(target)
    detected = detect_language(text) if text else "unknown"

    return Seed(
        source="wayback",
        family="wayback",
        source_detail="web.archive.org",
        tool_calls=[f"visit_webpage(url={snapshot_url!r})"],
        query=query,
        title=title,
        url=snapshot_url,
        excerpt=_collapse(text)[: ctx.excerpt_chars] if text else "(snapshot body not retrieved)",
        facts=extract_facts(text),
        answer_type_hint="entity",
        provenance={
            "original_url": target,
            "requested_timestamp": wanted.isoformat(),
            "snapshot_timestamp": closest.get("timestamp"),
            "snapshot_status": closest.get("status"),
            "language_detected": detected,
            "candidates_considered": len(ordered),
            "html_retrieved": error is None,
            "html_error": error,
        },
    )


def _wayback_snapshot(target: str, wanted: date, ctx: Context) -> tuple[str, dict, str]:
    """Return `(snapshot_url, closest_snapshot, error)` for `target` near `wanted`."""
    payload, error = get_json(
        _WAYBACK_AVAILABILITY_URL,
        {"url": target, "timestamp": wanted.strftime("%Y%m%d")},
        ctx=ctx,
    )
    if error:
        return "", {}, error
    closest = _first(_first(payload, "archived_snapshots", {}), "closest") or {}
    if not closest.get("available") or not closest.get("url"):
        return "", closest, f"no snapshot of {target}"
    url = closest["url"].replace("http://web.archive.org", "https://web.archive.org")
    return url, closest, ""


def _looks_portuguese(url: str) -> bool:
    """Guess whether a URL belongs to a Portuguese-language site."""
    lowered = url.lower()
    return any(token in lowered for token in (".br/", ".br:", ".pt/", "/pt/", "/pt-", "pt."))


_PT_MARKERS = (" de ", " da ", " do ", " que ", " não ", " com ", " uma ", " para ", " dos ")
_EN_MARKERS = (" the ", " of ", " and ", " that ", " with ", " is ", " for ", " was ", " are ")


def detect_language(text: str, min_hits: int = 8) -> str:
    """Guess a page's language from function words.

    Returns:
        `"pt"`, `"en"` or `"unknown"` when the text is too short or mixed to
        call.  Recorded in the provenance of web snapshots, whose language cannot
        be requested from the API itself, so non-Portuguese pages are easy to spot.
    """
    lowered = f" {text.casefold()} "
    pt_hits = sum(lowered.count(marker) for marker in _PT_MARKERS)
    en_hits = sum(lowered.count(marker) for marker in _EN_MARKERS)
    if max(pt_hits, en_hits) < min_hits:
        return "unknown"
    if pt_hits > en_hits * 1.2:
        return "pt"
    if en_hits > pt_hits * 1.2:
        return "en"
    return "unknown"


def _web_search_urls(query: str, rng: random.Random, ctx: Context) -> list[str]:
    """Return candidate URLs for `query` from a (Brazil-biased) web search, best-effort."""
    skipped = ("wikipedia.org", "arxiv.org", "archive.org", "google.com")
    hits: list[dict] = []
    last_error = "no results"
    for attempt_region in ("br-pt", None):  # `None` lets the backend pick the region
        try:
            hits = DDGS().text(query, region=attempt_region, max_results=10) or []
        except Exception as exc:  # noqa: BLE001 - the search backend raises varied errors
            last_error = f"{type(exc).__name__}: {exc}"
            hits = []
        if hits:
            break
    if not hits:
        raise SourceError(f"web search found nothing for {query!r} ({last_error})")
    urls = [
        hit["href"]
        for hit in hits
        if hit.get("href", "").startswith("http")
        and not hit["href"].lower().endswith(".pdf")
        and not any(domain in hit["href"] for domain in skipped)
    ]
    rng.shuffle(urls)
    return urls


def _random_day(rng: random.Random, start: date, end: date) -> date:
    """Return a uniformly random day in `[start, end]`."""
    if end <= start:
        return start
    return start + timedelta(days=rng.randrange((end - start).days + 1))


def fetch_ibge(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random IBGE table cell (aggregate x variable x period x place).

    Reads the agregados API (`servicodados.ibge.gov.br`) first, which lists every IBGE
    table; when that host does not answer, falls back to SIDRA
    (`apisidra.ibge.gov.br`) for the tables behind `ibge_dados`, which serves the same
    values.  Either way the seed lists the `ibge_municipios` / `ibge_dados` calls that
    retrieve the value whenever `ibge_dados` covers the table.
    """
    try:
        return _fetch_ibge_servicodados(query, rng, ctx)
    except SourceError as exc:
        primary = str(exc)
    try:
        return _fetch_ibge_sidra(query, rng, ctx, fallback_reason=primary)
    except SourceError as exc:
        raise SourceError(f"servicodados: {primary}; SIDRA fallback: {exc}") from exc


def _fetch_ibge_servicodados(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random cell of any IBGE aggregate through the agregados API."""
    catalog = _ibge_catalog(ctx)
    if not catalog:
        raise SourceError("could not list IBGE aggregates")

    tables = _ibge_query_tables(query, catalog) or catalog
    for _ in range(DEFAULT_FETCH_ATTEMPTS):
        aggregate_id, aggregate_name, survey, table_url = rng.choice(tables)
        metadata, error = get_json(f"{_IBGE_AGREGADOS_URL}/{aggregate_id}/metadados", ctx=ctx)
        if error:
            continue
        variables = _first(metadata, "variaveis", []) or []
        if not variables:
            continue
        variable = rng.choice(variables)
        period = _ibge_period(metadata, rng)
        locality, place = _ibge_locality(metadata, rng, ctx)
        if not period or not locality:
            continue
        cell = _ibge_value(aggregate_id, variable, period, locality, ctx)
        if not cell:
            continue
        value, unit = cell
        municipality = _ibge_municipality(locality, place)
        query_url = (
            f"{_IBGE_AGREGADOS_URL}/{aggregate_id}/periodos/{period}"
            f"/variaveis/{variable['id']}?localidades={locality}"
        )
        return Seed(
            source="ibge",
            family="statistics",
            source_detail=f"IBGE SIDRA — {survey or 'agregado'} (tabela {aggregate_id})",
            query=query,
            title=f"{variable['nome']} — {place} ({period})",
            url=table_url or f"https://sidra.ibge.gov.br/tabela/{aggregate_id}",
            excerpt=(
                f"Variável: {variable['nome']} ({variable.get('unidade')}). "
                f"Aggregado: {aggregate_name}. Pesquisa: {survey}. "
                f"Localidade: {place}. Período: {period}. Valor: {value} "
                f"{variable.get('unidade') or ''}."
            ),
            facts=extract_facts(f"{variable['nome']} {place} {period} {value} {unit or ''}")
            or [value],
            answer_type_hint="integer" if value.lstrip("-").isdigit() else "quantity",
            tool_calls=_ibge_tool_calls(aggregate_id, variable["id"], period, municipality)
            or [f"visit_webpage(url={query_url!r})"],
            provenance={
                "api": "servicodados",
                "aggregate_id": aggregate_id,
                "aggregate_name": aggregate_name,
                "survey": survey,
                "variable_id": variable["id"],
                "variable_name": variable["nome"],
                "unit": variable.get("unidade"),
                "period": period,
                "locality": place,
                "value": value,
                "api_url": query_url,
                "sidra_table": table_url,
            },
        )
    raise SourceError("no IBGE table cell could be read after several attempts")


def _ibge_municipality(locality: str, place: str) -> dict | None:
    """`{code, nome, uf}` for an `N6[<code>]` locality labelled `Name (UF)`."""
    match = re.fullmatch(r"N6\[(\d{7})\]", locality or "")
    label = re.fullmatch(r"(.*\S)\s+\(([A-Z]{2})\)", place or "")
    if not match or not label:
        return None
    return {"code": match.group(1), "nome": label.group(1), "uf": label.group(2)}


_HARNESS_CACHE: dict = {}


def _harness_ibge():
    """`(indicators, ufs)` from the harness (`evidencequest.tools`), or `None`."""
    if "ibge" not in _HARNESS_CACHE:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
            from evidencequest.tools import _IBGE_INDICADORES, _IBGE_UFS
        except Exception:  # noqa: BLE001 - the scout also runs without the harness
            _HARNESS_CACHE["ibge"] = None
        else:
            _HARNESS_CACHE["ibge"] = (_IBGE_INDICADORES, _IBGE_UFS)
    return _HARNESS_CACHE["ibge"]


def _ibge_indicator(table, variable, period) -> str | None:
    """The `ibge_dados` indicator that reads `table`/`variable` for `period`, if any."""
    harness = _harness_ibge()
    if harness is None:
        return None
    indicators, _ufs = harness
    try:
        year = int(str(period)[:4])
    except ValueError:
        return None
    for name, spec in indicators.items():
        low, high = spec["anos"]
        if str(spec["variavel"]) != str(variable) or not low <= year <= high:
            continue
        # `populacao` reads the 2022 census from 4714 and earlier censuses from 200.
        tables = {str(spec["agregado"])} | ({"200"} if name == "populacao" else set())
        if str(table) in tables:
            return name
    return None


def _ibge_tool_calls(table, variable, period, municipality: dict | None) -> list[str]:
    """The `ibge_municipios` + `ibge_dados` calls that retrieve one municipal value."""
    indicator = _ibge_indicator(table, variable, period)
    if indicator is None or municipality is None:
        return []
    nome, uf = municipality["nome"], municipality["uf"]
    return [
        f"ibge_municipios(nome={nome!r}, uf={uf!r})",
        f"ibge_dados(indicador={indicator!r}, ano={int(str(period)[:4])}, "
        f"municipio={nome!r}, uf={uf!r})",
    ]


def _sidra_tables() -> list[tuple[str, str, str]]:
    """`(table, variable, indicator)` for every table/variable behind `ibge_dados`."""
    harness = _harness_ibge()
    if harness is None:
        raise SourceError(
            "the SIDRA fallback takes its table list from the harness; run the scout "
            "from the repository with `evidencequest` importable"
        )
    indicators, _ufs = harness
    pairs: list[tuple[str, str, str]] = []
    for name, spec in sorted(indicators.items()):
        pairs.append((str(spec["agregado"]), str(spec["variavel"]), name))
        if name == "populacao":
            pairs.append(("200", str(spec["variavel"]), name))  # the earlier censuses
    return pairs


def _sidra_dims(rows: list[dict]) -> tuple[str, str, str]:
    """Which SIDRA dimension (`D1`..`D3`) holds the locality, the variable and the period."""
    header = rows[0] if rows else {}
    level = str((rows[1] if len(rows) > 1 else {}).get("NN") or "")
    loc = var = None
    for d in ("1", "2", "3"):
        name = str(header.get(f"D{d}N") or "")
        if name.startswith("Variável"):
            var = d
        elif level and name == level:
            loc = d
    if loc and var:
        return loc, var, ({"1", "2", "3"} - {loc, var}).pop()
    return "1", "2", "3"


def _sidra_periods(table: str, variable: str, ctx: Context) -> list[str]:
    """Periods SIDRA publishes for `table`/`variable` (one national-level query, cached)."""
    key = f"sidra_periods:{table}:{variable}"
    if key not in ctx._cache:
        rows, error = get_json(f"{_SIDRA_URL}/t/{table}/n1/all/v/{variable}/p/all", ctx=ctx)
        periods: set[str] = set()
        if error is None and isinstance(rows, list) and len(rows) > 1:
            _loc, _var, per = _sidra_dims(rows)
            periods = {str(row.get(f"D{per}C")) for row in rows[1:]}
        ctx._cache[key] = sorted(period for period in periods if period.isdigit())
    return list(ctx._cache[key])


def _fetch_ibge_sidra(
    query: str, rng: random.Random, ctx: Context, fallback_reason: str = ""
) -> Seed:
    """Pick a random municipal value of an `ibge_dados` table through SIDRA."""
    pairs = _sidra_tables()
    indicators, ufs = _harness_ibge()
    tokens = {_fold(token) for token in re.split(r"\W+", query) if len(token) > 3}
    labels = {name: _fold(f"{name} {spec.get('nome', '')}") for name, spec in indicators.items()}
    candidates = [pair for pair in pairs if any(token in labels[pair[2]] for token in tokens)]
    candidates = candidates or pairs
    last_error = "no value found"
    for _ in range(DEFAULT_FETCH_ATTEMPTS):
        table, variable, indicator = rng.choice(candidates)
        low, high = indicators[indicator]["anos"]
        periods = [p for p in _sidra_periods(table, variable, ctx) if low <= int(p) <= high]
        if not periods:
            last_error = f"no period of table {table}, variable {variable} in {low}-{high}"
            continue
        period = rng.choice(periods)
        path = f"t/{table}/n6/in n3 {rng.choice(sorted(ufs))}/v/{variable}/p/{period}"
        rows, error = get_json(f"{_SIDRA_URL}/{path}", ctx=ctx)
        if error or not isinstance(rows, list) or len(rows) < 2:
            last_error = error or f"SIDRA returned no rows for {path}"
            continue
        loc, var, _per = _sidra_dims(rows)
        cells = [
            row
            for row in rows[1:]
            if str(row.get("V") or "") not in {"", "-", "...", "..", "X"}
            and re.fullmatch(r"\d{7}", str(row.get(f"D{loc}C") or ""))
        ]
        if not cells:
            last_error = f"SIDRA has no values for {path}"
            continue
        row = rng.choice(cells)
        code = str(row[f"D{loc}C"])
        label = re.fullmatch(r"(.*\S)\s+-\s+([A-Z]{2})", str(row.get(f"D{loc}N") or ""))
        municipality = (
            {"code": code, "nome": label.group(1), "uf": label.group(2)} if label else None
        )
        place = (
            f"{municipality['nome']} ({municipality['uf']})"
            if municipality
            else str(row.get(f"D{loc}N"))
        )
        value, unit = str(row["V"]), str(row.get("MN") or "")
        variable_name = str(row.get(f"D{var}N") or indicator)
        single_url = f"{_SIDRA_URL}/t/{table}/n6/{code}/v/{variable}/p/{period}"
        return Seed(
            source="ibge",
            family="statistics",
            source_detail=f"IBGE SIDRA (tabela {table}; agregados API unavailable)",
            query=query,
            title=f"{variable_name} — {place} ({period})",
            url=f"https://sidra.ibge.gov.br/tabela/{table}",
            excerpt=(
                f"Variável: {variable_name} ({unit}). Tabela: {table}. Localidade: {place} "
                f"(código {code}). Período: {period}. Valor: {value} {unit}."
            ),
            facts=extract_facts(f"{variable_name} {place} {period} {value} {unit}") or [value],
            answer_type_hint="integer" if value.lstrip("-").isdigit() else "quantity",
            tool_calls=_ibge_tool_calls(table, variable, period, municipality)
            or [f"visit_webpage(url={single_url!r})"],
            provenance={
                "api": "sidra",
                "fallback_reason": fallback_reason or None,
                "aggregate_id": table,
                "variable_id": variable,
                "variable_name": variable_name,
                "indicator": indicator,
                "unit": unit,
                "period": period,
                "locality": place,
                "municipality_code": code,
                "value": value,
                "api_url": single_url,
                "sidra_table": f"https://sidra.ibge.gov.br/tabela/{table}",
            },
        )
    raise SourceError(f"no SIDRA value could be read ({last_error})")


def _ibge_catalog(ctx: Context) -> list[tuple[str, str, str, str]]:
    """Return `(aggregate_id, name, survey, sidra_url)` for every IBGE aggregate."""
    if "ibge_catalog" not in ctx._cache:
        payload, error = get_json(_IBGE_AGREGADOS_URL, ctx=ctx)
        catalog: list[tuple[str, str, str, str]] = []
        if error is None:
            for survey in payload or []:
                survey_name = _first(survey, "nome", "")
                for aggregate in _first(survey, "agregados", []) or []:
                    catalog.append(
                        (
                            aggregate["id"],
                            _first(aggregate, "nome", ""),
                            survey_name,
                            f"https://sidra.ibge.gov.br/tabela/{aggregate['id']}",
                        )
                    )
        ctx._cache["ibge_catalog"] = (catalog, error)
    catalog, error = ctx._cache["ibge_catalog"]
    if not catalog and error:
        raise SourceError(error)
    return list(catalog)


def _ibge_query_tables(query: str, catalog: list[tuple[str, str, str, str]]):
    """Rank aggregates whose name or survey shares a word with `query`."""
    tokens = {_fold(token) for token in re.split(r"\W+", query) if len(token) > 3}
    if not tokens:
        return []
    return [
        table
        for table in catalog
        if any(token in _fold(f"{table[1]} {table[2]}") for token in tokens)
    ]


def _ibge_period(metadata, rng: random.Random) -> str | None:
    """Pick a period the aggregate publishes, preferring its latest one."""
    frequency = _first(_first(metadata, "periodicidade", {}), "frequencia", "")
    start = _first(_first(metadata, "periodicidade", {}), "inicio")
    end = _first(_first(metadata, "periodicidade", {}), "fim") or start
    if not start or frequency in {"mensal", "trimestral", "semestral"}:
        return None  # only yearly-style reference periods keep the prompt short
    return str(rng.choice([period for period in (end, start) if period]))


def _ibge_locality(metadata, rng: random.Random, ctx: Context) -> tuple[str | None, str]:
    """Return a `localidades=` parameter plus the place name it stands for."""
    levels = _first(_first(metadata, "nivelTerritorial", {}), "Administrativo", []) or []
    for level in [item for item in ("N6", "N3", "N2", "N1") if item in levels]:
        if level == "N1":
            return "N1[all]", "Brasil"
        if level == "N2":
            region = _random_entry(f"{_IBGE_LOCALIDADES_URL}/regioes", ctx, rng)
            if region:
                return f"N2[{region['id']}]", region["nome"]
        if level == "N3":
            state = _random_entry(f"{_IBGE_LOCALIDADES_URL}/estados", ctx, rng)
            if state:
                return f"N3[{state['id']}]", state["nome"]
        state = _random_entry(f"{_IBGE_LOCALIDADES_URL}/estados", ctx, rng)
        city = _random_entry(f"{_IBGE_LOCALIDADES_URL}/estados/{state['id']}/municipios", ctx, rng)
        if state and city:
            return f"N6[{city['id']}]", f"{city['nome']} ({state['sigla']})"
    return None, ""


def _random_entry(url: str, ctx: Context, rng: random.Random) -> dict | None:
    """Fetch a small IBGE locality list (cached) and pick one entry from it."""
    if url not in ctx._cache:
        payload, error = get_json(url, ctx=ctx)
        ctx._cache[url] = payload if error is None and isinstance(payload, list) else []
    entries = ctx._cache[url]
    return rng.choice(entries) if entries else None


def _ibge_value(
    aggregate_id: str,
    variable: dict,
    period: str,
    locality: str,
    ctx: Context,
) -> tuple[str, str | None] | None:
    """Read one numeric cell from SIDRA, or `None` when it has no value."""
    url = f"{_IBGE_AGREGADOS_URL}/{aggregate_id}/periodos/{period}/variaveis/{variable['id']}"
    payload, error = get_json(url, {"localidades": locality}, ctx=ctx)
    if error or not isinstance(payload, list):
        return None
    for block in payload:
        for resultado in _first(block, "resultados", []) or []:
            for series in _first(resultado, "series", []) or []:
                for year, value in (_first(series, "serie", {}) or {}).items():
                    if year == period and value not in {None, "", "-", "..."}:
                        return str(value), _first(block, "unidade")
    return None


def fetch_patents(query: str, rng: random.Random, ctx: Context) -> Seed:
    """Pick a random Brazilian (Portuguese-language) patent from Google Patents for `query`."""
    search = f"q={query}&country=BR&language=PORTUGUESE&num={DEFAULT_RESULTS_PER_LOOKUP}"
    payload, error = get_json(_GOOGLE_PATENTS_URL, {"url": search}, ctx=ctx, attempts=4)
    if error:
        hint = ""
        if "503" in error or "429" in error:
            hint = ". Google Patents rate-limits bursts — retry later or skip --sources patents"
        raise SourceError(error + hint)
    patents = _patent_candidates(payload)
    if not patents:
        raise SourceError(f"no Brazilian patent matched {query!r}")
    patent = rng.choice(patents)

    number = patent["publication_number"]
    family_countries = (
        _first(_first(patent.get("family_metadata", {}), "aggregated", {}), "country_status", [])
        or []
    )
    authors = [name.strip() for name in (patent.get("inventor") or "").split(";") if name.strip()]
    facts = extract_facts(
        " ".join(
            [
                patent.get("title") or "",
                patent.get("assignee") or "",
                patent.get("snippet") or "",
                patent.get("priority_date") or "",
                patent.get("filing_date") or "",
                patent.get("publication_date") or "",
            ]
        )
    )

    return Seed(
        source="patents",
        family="patents",
        source_detail="Google Patents (BR)",
        tool_calls=[f"visit_webpage(url='https://patents.google.com/patent/{number}/pt')"],
        query=query,
        title=_collapse(patent.get("title")) or number,
        url=f"https://patents.google.com/patent/{number}/pt",
        excerpt=_collapse(patent.get("snippet"))[: ctx.excerpt_chars],
        facts=facts,
        answer_type_hint="date",
        provenance={
            "publication_number": number,
            "assignee": patent.get("assignee"),
            "inventors": authors,
            "inventor_count": len(authors),
            "priority_date": patent.get("priority_date"),
            "filing_date": patent.get("filing_date"),
            "publication_date": patent.get("publication_date"),
            "family_countries": len(family_countries),
            "document_language": patent.get("language"),
            "pdf": patent.get("pdf"),
        },
    )


def _patent_candidates(payload) -> list[dict]:
    """Flatten a Google Patents XHR response into a list of patent documents."""
    candidates: list[dict] = []
    clusters = _first(_first(payload, "results", {}), "cluster", []) or []
    for cluster in clusters:
        for entry in cluster.get("result", []) or []:
            patent = entry.get("patent")
            if patent and patent.get("publication_number"):
                candidates.append(patent)
    return candidates


SOURCES: tuple[Source, ...] = (
    Source("wikipedia", "wikipedia", "pt.wikipedia.org", fetch_wikipedia),
    Source("arxiv", "arxiv", "arXiv API (English-only)", fetch_arxiv),
    Source("crossref", "crossref", "Crossref API (SciELO 10.1590 first)", fetch_crossref),
    Source(
        "internet_archive", "internet_archive", "archive.org texts (por)", fetch_internet_archive
    ),
    Source("wayback", "wayback", "web.archive.org (pt page)", fetch_wayback),
    Source("ibge", "statistics", "IBGE agregados API, SIDRA fallback", fetch_ibge),
    Source("patents", "patents", "Google Patents (BR)", fetch_patents),
)


def select_sources(families: list[str] | None) -> list[Source]:
    """Return the registered sources of the given `families` (all when `None`)."""
    wanted_families = set(families or [source.family for source in SOURCES])
    unknown = wanted_families - {source.family for source in SOURCES}
    if unknown:
        raise ValueError(f"unknown source family/families: {', '.join(sorted(unknown))}")
    return [source for source in SOURCES if source.family in wanted_families]


def scout(
    query: str,
    sources: list[Source],
    *,
    rng: random.Random,
    ctx: Context,
    per_source: int = 1,
) -> tuple[list[Seed], list[str]]:
    """Fetch `per_source` random pages from every source for one `query`.

    Returns:
        `(seeds, warnings)`.  A failing source is reported in `warnings` and
        does not stop the remaining sources.
    """
    seeds: list[Seed] = []
    warnings: list[str] = []
    for source in sources:
        for attempt in range(1, per_source + 1):
            try:
                seeds.append(source.fetch(query, rng, ctx))
            except SourceError as exc:
                warnings.append(f"{source.name} (attempt {attempt}): {exc}")
                break
            except Exception as exc:  # noqa: BLE001 - unexpected source bugs stay contained
                warnings.append(f"{source.name}: unexpected {type(exc).__name__}: {exc}")
                break
    return seeds, warnings


def render_jsonl(seeds: list[Seed]) -> str:
    """Render seeds as JSON Lines, one page per line."""
    return "".join(json.dumps(seed.to_record(), ensure_ascii=False) + "\n" for seed in seeds)


def render_markdown(seeds: list[Seed], queries: list[str]) -> str:
    """Render seeds as a review sheet for manual sample authoring."""
    lines = [
        f"# Scouted sources for {', '.join(queries)}",
        "",
        f"{len(seeds)} random page(s)",
        "",
        "Verify every fact against a second source before writing a sample, and keep the",
        "sample `id` as the md5 of the prompt (the `seed_id` below identifies the page).",
        "",
    ]
    for index, seed in enumerate(seeds, start=1):
        lines += [
            f"## {index}. {seed.title}",
            "",
            f"- **source**: `{seed.source}` ({seed.source_detail})",
            f"- **answer_type_hint**: `{seed.answer_type_hint}`",
            f"- **tool_calls**: {', '.join(f'`{call}`' for call in seed.tool_calls) or '-'}",
            f"- **url**: {seed.url}",
            f"- **seed_id**: `{seed.seed_id}`",
            f"- **retrieved_at**: {seed.retrieved_at}",
            "",
            "**Candidate facts**",
            "",
        ]
        lines += [f"- {fact}" for fact in seed.facts] or ["- (none extracted)"]
        lines += [
            "",
            "**Excerpt**",
            "",
            f"> {seed.excerpt or '(empty)'}",
            "",
            "**Provenance**",
            "",
            "```json",
        ]
        lines += [json.dumps(seed.provenance, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Pick one random page per source family the harness's tools can reach "
            "(Portuguese Wikipedia, arXiv, Crossref, IBGE, Portuguese archives and "
            "patents) and extract the facts an EvidenceQuest sample could be woven from."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  python tools/scout_sample_sources.py --query "café no Paraná"\n'
            '  python tools/scout_sample_sources.py --query "café no Paraná" '
            "--sources statistics patents --seed 7\n"
            '  python tools/scout_sample_sources.py --query "censo 2022" '
            "--format markdown --out seeds/censo.md\n"
        ),
    )
    parser.add_argument(
        "--query",
        action="append",
        help="topic to scout; repeat the flag to scout several topics",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        choices=sorted({source.family for source in SOURCES}),
        help="source families to use (default: all)",
    )
    parser.add_argument(
        "--per-source",
        type=int,
        default=1,
        help="random pages to fetch per source (default: 1)",
    )
    parser.add_argument("--seed", type=int, help="random seed, for reproducible runs")
    parser.add_argument(
        "--wayback-url",
        action="append",
        default=[],
        help="pin the page to snapshot; repeat for several candidates",
    )
    parser.add_argument(
        "--wayback-from",
        default="2010-01-01",
        help="earliest snapshot date, YYYY-MM-DD (default: 2010-01-01)",
    )
    parser.add_argument(
        "--wayback-to",
        default=date.today().isoformat(),
        help="latest snapshot date, YYYY-MM-DD (default: today)",
    )
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT, help="HTTP timeout in seconds"
    )
    parser.add_argument(
        "--excerpt-chars",
        type=int,
        default=DEFAULT_EXCERPT_CHARS,
        help=f"maximum excerpt length (default: {DEFAULT_EXCERPT_CHARS})",
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "markdown"),
        default="jsonl",
        help="output format (default: jsonl)",
    )
    parser.add_argument("--out", help="write to this file instead of stdout")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with status 1 if any source failed",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="print the registered sources and exit",
    )
    return parser


def _print_sources() -> None:
    """Print the source registry as a small table."""
    print(f"{'name':<20} {'family':<17} detail")
    for source in SOURCES:
        print(f"{source.name:<20} {source.family:<17} {source.detail}")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit status."""
    args = build_parser().parse_args(argv)
    if args.list_sources:
        _print_sources()
        return 0
    if not args.query:
        print("error: --query is required", file=sys.stderr)
        return 2
    if args.per_source < 1:
        print("error: --per-source must be at least 1", file=sys.stderr)
        return 2

    try:
        sources = select_sources(args.sources)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not sources:
        print("error: no source matches the given --sources", file=sys.stderr)
        return 2

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "pt-BR,pt;q=0.9"})
    ctx = Context(
        session=session,
        timeout=args.timeout,
        excerpt_chars=args.excerpt_chars,
        wayback_urls=list(args.wayback_url),
        wayback_from=_parse_day(args.wayback_from),
        wayback_to=_parse_day(args.wayback_to),
    )

    rng = random.Random(args.seed)
    all_seeds: list[Seed] = []
    all_warnings: list[str] = []
    for query in args.query:
        seeds, warnings = scout(query, sources, rng=rng, ctx=ctx, per_source=args.per_source)
        all_seeds.extend(seeds)
        all_warnings.extend(warnings)

    for warning in all_warnings:
        print(f"[warn] {warning}", file=sys.stderr)

    if not all_seeds:
        print("error: no source returned a page; see the warnings above", file=sys.stderr)
        return 2

    print(
        f"[ok] {len(all_seeds)} seed(s) for {len(args.query)} query(ies); "
        f"{len(all_warnings)} warning(s)",
        file=sys.stderr,
    )

    rendered = (
        render_jsonl(all_seeds)
        if args.format == "jsonl"
        else render_markdown(all_seeds, args.query)
    )

    if args.out:
        destination = Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
        print(f"[ok] wrote {destination}", file=sys.stderr)
    else:
        sys.stdout.write(rendered)

    return 1 if args.strict and all_warnings else 0


def _parse_day(value: str) -> date:
    """Parse a `YYYY-MM-DD` argument into a date."""
    try:
        return date.fromisoformat(value)
    except ValueError:
        print(f"warning: ignoring unparsable date {value!r}, using 2010-01-01", file=sys.stderr)
        return date(2010, 1, 1)


if __name__ == "__main__":
    raise SystemExit(main())
