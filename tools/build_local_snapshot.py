"""Build the local-mode snapshot from `data/eval.jsonl`.

Usage:
    # First we gather inventory only (e.g., which services, request keys and IBGE tables the
    # sources need).
    python tools/build_local_snapshot.py inventory --eval data/eval.jsonl -o inventory.json
    # Later, we fetch gold sources, confounders and IBGE bulk tables, then write
    # snapshot.parquet / provenance.parquet / golden.parquet / manifest.json.
    python tools/build_local_snapshot.py build --eval data/eval.jsonl --out local_snapshot \\
        --contact you@example.org [--harvest 'results/**/tool_calls.jsonl']

Every raw response is cached under `--cache` (default `.cache/local_build/`), keyed by
request, before it is used.  An interrupted build therefore resumes where it stopped, and
the same cache rebuilds the same snapshot offline.  `--offline` refuses to touch the
network at all and only uses the cache.  A request that cannot be fetched (host down,
not cached offline) is recorded in `build_review.md` instead of aborting the build; a
host that stops answering is given up after a few attempts (circuit breaker).

What is stored, per `docs/`:

- gold sources: every URL in `sources`, fetched as the matching tool would receive it
  (MediaWiki `prop=info` + `prop=extracts` for Wikipedia titles, plus the article HTML for
  `visit_webpage`; Crossref `/works/{doi}`; the arXiv Atom feed for `id_list=<id>` plus
  the abstract page; the page itself for any other URL).  IBGE source URLs are captured
  as golden samples (they are served by slicing the bulk tables);
- confounders, 5-10 per source: Wikipedia `opensearch`/`list=search` neighbours,
  disambiguation and same-category pages; web-search results for queries derived from the
  source title and note (with the engine's own snippets); arXiv same-author / same-topic /
  nearby-id papers; Crossref same-journal-and-year and near-title works;
- IBGE bulk tables: every cited table, plus the tables behind `ibge_dados`, whole, for all
  periods and the municipal, state and national levels, from both SIDRA and agregados;
  the localidades lists; and error probes (unknown table / period / variable).  When
  `servicodados.ibge.gov.br` (agregados + localidades) is unreachable, or with
  `--ibge-source sidra`, the agregados rows and localidades lists are derived from SIDRA
  (`apisidra.ibge.gov.br`) instead, and manifest.json records it under `ibge`;
- optionally, `harvested` items: the URLs and queries agents used in real traces.

Provenance (task ids, role, answer-leak flags) goes to `provenance.parquet` only.  The
answer-leak scan flags confounders whose text contains a task's ground truth or a value
from its source notes; review `leak_review.md` (or pass `--drop-flagged`).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidencequest.local import rows as R  # noqa: E402
from evidencequest.local import schema  # noqa: E402
from evidencequest.local.canon import (  # noqa: E402
    canonical_arxiv_id,
    canonical_doi,
    canonical_url,
    canonical_wiki_title,
    classify_url,
)
from evidencequest.local.ibge import (  # noqa: E402
    VALUE_PLACEHOLDER,
    agregados_bulk_key,
    error_key,
    sidra_bulk_key,
)
from evidencequest.local.inventory import (  # noqa: E402
    build_inventory,
    ibge_tables,
    inventory_report,
    load_tasks,
)

log = logging.getLogger("build_local_snapshot")

# Wikipedia edition the harness's `wikipedia_search` reads (`evidencequest.tools`); kept
# here as a literal so the builder does not import the agent stack.
WIKIPEDIA_EDITION = "pt"

WIKI_INFO_PROPS = (
    "protection|talkid|watched|watchers|visitingwatchers|notificationtimestamp|subjectid|"
    "url|readable|preload|displaytitle|varianttitles"
)
SIDRA = "https://apisidra.ibge.gov.br/values"
AGREGADOS = "https://servicodados.ibge.gov.br/api/v3"
LOCALIDADES = "https://servicodados.ibge.gov.br/api/v1/localidades"
CROSSREF = "https://api.crossref.org/works"
ARXIV_API = "https://export.arxiv.org/api/query"
# Minimum seconds between two requests to the same host (arXiv asks for 3 s).
HOST_INTERVAL = {"export.arxiv.org": 3.0, "arxiv.org": 3.0, "serpapi.com": 1.0}
DEFAULT_INTERVAL = 0.2
# Levels stored for every IBGE table: Brazil, states, municipalities.
IBGE_LEVELS = ("1", "3", "6")


@dataclass
class Fetched:
    url: str
    status: int
    content_type: str
    text: str
    fetched_at: str

    def json(self):
        return json.loads(self.text)


class FetchError(RuntimeError):
    """A request could not be answered (network failure, host down, not cached offline).

    The build records these as misses (`build_review.md`) instead of aborting.
    """


class OfflineCacheMiss(FetchError):
    pass


class HostUnavailable(FetchError):
    """The host is skipped (`--skip-host`) or stopped answering (circuit breaker open)."""


class Fetcher:
    """GET with an on-disk cache, per-host spacing, retries and a contact User-Agent.

    Args:
        cache_dir:  Where raw responses are stored (one JSON file per request).
        contact:    E-mail put in the User-Agent (arXiv, Crossref and Wikipedia ask for one).
        offline:    Only serve from the cache; a miss raises :class:`OfflineCacheMiss`.
        page_user_agent: User-Agent for plain page fetches (`visit_webpage` pages).  `None`
                    sends requests' default, exactly like the live `visit_webpage` tool.
        skip_hosts: Hosts never contacted (and never read from the cache): every request
                    to them raises :class:`HostUnavailable` at once.
        down_after: Consecutive network failures (no HTTP answer at all) after which a
                    host is declared down for the rest of the build; later requests to it
                    raise :class:`HostUnavailable` immediately instead of waiting for
                    timeouts again.  A host that answers (any status) resets the count.
        connect_timeout: Seconds to wait for the TCP/TLS connection (a silent host costs
                    this much per attempt, not the 60 s read timeout).
    """

    def __init__(
        self,
        cache_dir: Path,
        contact: str,
        offline: bool = False,
        page_user_agent: str | None = None,
        retries: int = 3,
        skip_hosts=(),
        down_after: int = 3,
        connect_timeout: float = 15.0,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.retries = retries
        self.api_user_agent = f"EvidenceQuest-snapshot-builder/1.0 (mailto:{contact})"
        self.page_user_agent = page_user_agent
        self._last: dict[str, float] = {}
        self._session = None
        self.stats = defaultdict(int)
        self.skip_hosts = {h.lower() for h in skip_hosts}
        self.down_after = down_after
        self.connect_timeout = connect_timeout
        self._failures: dict[str, int] = defaultdict(int)
        self.down_hosts: set[str] = set()

    def cached(self, url: str, params: dict | None = None, method: str = "GET") -> bool:
        """True when this request would be answered from the cache."""
        return (
            self.host(url) not in self.skip_hosts and self._key(url, params, method, None).exists()
        )

    @staticmethod
    def host(url: str) -> str:
        return urllib.parse.urlsplit(url).netloc.lower()

    def available(self, url_or_host: str) -> bool:
        """False when requests to this host are skipped or the host was declared down."""
        host = self.host(url_or_host) if "/" in url_or_host else url_or_host.lower()
        return host not in self.skip_hosts and host not in self.down_hosts

    # Secrets are not part of the request's identity: a new key must not invalidate the cache.
    _SECRET_PARAMS = frozenset({"api_key"})

    def _key(self, url: str, params: dict | None, method: str, body: Any) -> Path:
        public = sorted((k, v) for k, v in (params or {}).items() if k not in self._SECRET_PARAMS)
        ident = json.dumps(
            [method, url, public, body],
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        digest = hashlib.sha256(ident.encode()).hexdigest()
        return self.cache_dir / digest[:2] / f"{digest}.json"

    def get(
        self,
        url: str,
        params: dict | None = None,
        *,
        api: bool = True,
        method: str = "GET",
        json_body: Any = None,
        headers: dict | None = None,
        cache_errors: bool = True,
    ) -> Fetched:
        host = self.host(url)
        if host in self.skip_hosts:
            raise HostUnavailable(f"{host} is skipped (not contacted): {url}")
        path = self._key(url, params, method, json_body)
        if path.exists():
            self.stats["cache_hits"] += 1
            return Fetched(**json.loads(path.read_text(encoding="utf-8")))
        if self.offline:
            raise OfflineCacheMiss(f"{method} {url} {params or ''} is not in the cache")
        if host in self.down_hosts:
            raise HostUnavailable(f"{host} is down (no answer to earlier requests): {url}")
        result = self._fetch(
            url, params, api=api, method=method, json_body=json_body, headers=headers
        )
        if result.status != 200 and not cache_errors:
            return result
        for name in self._SECRET_PARAMS:  # never write keys to disk (response.url has them)
            result.url = re.sub(rf"([?&]{name}=)[^&]*", r"\1REDACTED", result.url)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result.__dict__, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        return result

    def _fetch(self, url, params, *, api, method, json_body, headers) -> Fetched:
        import requests

        if self._session is None:
            self._session = requests.Session()
        host = self.host(url)
        all_headers = dict(headers or {})
        agent = self.api_user_agent if api else self.page_user_agent
        if agent:
            all_headers.setdefault("User-Agent", agent)
        last_exc = None
        for attempt in range(self.retries + 1):
            wait = HOST_INTERVAL.get(host, DEFAULT_INTERVAL) - (
                time.monotonic() - self._last.get(host, 0.0)
            )
            if wait > 0:
                time.sleep(wait)
            try:
                response = self._session.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    headers=all_headers,
                    timeout=(self.connect_timeout, 60),
                )
                self._last[host] = time.monotonic()
            except requests.RequestException as exc:
                self._last[host] = time.monotonic()
                last_exc = exc
                self._failures[host] += 1
                if self._failures[host] >= self.down_after:
                    self.down_hosts.add(host)
                    log.warning(
                        "%s: %d consecutive network failures; treating the host as down "
                        "for the rest of the build (%s).",
                        host,
                        self._failures[host],
                        exc,
                    )
                    raise HostUnavailable(f"{host} is down: GET {url}: {exc}") from exc
                time.sleep(2**attempt)
                continue
            self._failures[host] = 0
            if response.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                time.sleep(float(response.headers.get("Retry-After") or 2**attempt * 2))
                continue
            self.stats["fetched"] += 1
            return Fetched(
                url=response.url,
                status=response.status_code,
                content_type=response.headers.get("Content-Type", ""),
                text=response.text,
                fetched_at=datetime.now(UTC).isoformat(),
            )
        raise FetchError(f"GET {url} failed after {self.retries + 1} attempts: {last_exc}")


class Collector:
    def __init__(self):
        self.rows: dict[tuple[str, str], dict] = {}
        self.provenance: dict[tuple[str, str, str], dict] = {}
        self.golden: dict[tuple[str, str], dict] = {}
        self.misses: list[dict] = []

    def add(self, row: dict, role: str, task_ids=(), source_url: str = "", note: str = ""):
        key = (row["service"], row["request_key"])
        self.rows.setdefault(key, row)
        pkey = (row["doc_id"], role, source_url)
        if pkey in self.provenance:
            prev = self.provenance[pkey]
            prev["task_ids"] = sorted(set(prev["task_ids"]) | set(task_ids))
        else:
            self.provenance[pkey] = R.provenance_row(row, role, task_ids, source_url, note)
        return row

    def has(self, service: str, key: str) -> bool:
        return (service, key) in self.rows

    def miss(self, service: str, key: str, url: str, reason: str, task_ids=()):
        self.misses.append(
            {
                "service": service,
                "request_key": key,
                "url": url,
                "reason": reason,
                "task_ids": sorted(set(task_ids)),
            }
        )


def _nonempty_list(text: str) -> bool:
    text = text.strip()
    return text.startswith("[") and text not in ("[]", "[ ]")


def _single_page(data: dict) -> dict | None:
    pages = ((data or {}).get("query") or {}).get("pages") or {}
    for page in pages.values():
        return page
    return None


class Builder:
    def __init__(
        self,
        fetcher: Fetcher,
        collector: Collector,
        *,
        max_confounders: int = 8,
        web_search: str = "auto",
        serpapi_key: str | None = None,
        ibge_source: str = "auto",
        serpapi_fallback: int = 0,
    ):
        self.f = fetcher
        self.c = collector
        # DuckDuckGo queries that came back empty are re-asked to SerpAPI (Google), at most
        # `serpapi_fallback` new SerpAPI calls per build (cached answers are free).
        self.serpapi_fallback = serpapi_fallback if serpapi_key else 0
        self.search_stats: dict[str, int] = defaultdict(int)
        self._serpapi_exhausted = ""
        self.max_confounders = max_confounders
        self.web_search = web_search
        self.serpapi_key = serpapi_key
        self.ibge_source = ibge_source
        self.agregados_failure = ""
        self.localidades_derived: list[str] = []
        self.golden_skipped = 0
        self.error_probes_skipped: list[str] = []

    def page(
        self,
        url: str,
        role: str,
        task_ids=(),
        source_url: str = "",
        snippet: str = "",
        title: str | None = None,
    ) -> dict | None:
        key = canonical_url(url)
        if self.c.has(schema.WEB, key):
            row = self.c.rows[(schema.WEB, key)]
            self.c.add(row, role, task_ids, source_url)
            return row
        try:
            got = self.f.get(url, api=False)
        except OfflineCacheMiss:
            raise
        except Exception as exc:  # noqa: BLE001
            if role in ("gold", "harvested"):
                self.c.miss(schema.WEB, key, url, f"{type(exc).__name__}: {exc}", task_ids)
            return None
        row = R.web_row(
            url,
            got.status,
            got.content_type,
            got.text,
            fetched_at=got.fetched_at,
            snippet=snippet,
            title=title,
        )
        self.c.add(row, role, task_ids, source_url)
        # Requests followed a redirect: the final URL serves the same page.
        if canonical_url(got.url) != key and not self.c.has(schema.WEB, canonical_url(got.url)):
            alias = R.web_row(
                got.url,
                got.status,
                got.content_type,
                got.text,
                fetched_at=got.fetched_at,
                snippet=snippet,
                title=title,
            )
            self.c.add(alias, role, task_ids, source_url)
        return row

    def _wapi(self, lang: str, params: dict) -> dict:
        got = self.f.get(f"https://{lang}.wikipedia.org/w/api.php", {**params, "format": "json"})
        self._stamp = got.fetched_at
        return got.json() if got.status == 200 else {}

    def wiki_page(
        self,
        lang: str,
        title: str,
        role: str,
        task_ids=(),
        source_url: str = "",
        with_html: bool = True,
    ) -> str | None:
        """Store one article (info + extracts + redirects [+ HTML]); return its title."""
        norm = canonical_wiki_title(title)
        info_resp = self._wapi(
            lang,
            {
                "action": "query",
                "prop": "info",
                "titles": norm,
                "inprop": WIKI_INFO_PROPS,
                "redirects": 1,
            },
        )
        info = _single_page(info_resp)
        fetched_at = self._stamp
        if not info or "missing" in info or "invalid" in info:
            if role in ("gold", "harvested"):
                self.c.miss(
                    schema.WIKIPEDIA, f"{lang}:{norm}", source_url or norm, "missing page", task_ids
                )
            return None
        target = info["title"]
        ext_resp = self._wapi(
            lang,
            {
                "action": "query",
                "prop": "extracts",
                "titles": target,
                "explaintext": 1,
                "exsectionformat": "wiki",
                "redirects": 1,
            },
        )
        extracts = _single_page(ext_resp) or {
            "pageid": info.get("pageid"),
            "ns": 0,
            "title": target,
            "extract": "",
        }
        red_resp = self._wapi(
            lang,
            {
                "action": "query",
                "prop": "redirects",
                "titles": target,
                "rdlimit": "max",
                "rdnamespace": 0,
            },
        )
        redirects = [r["title"] for r in (_single_page(red_resp) or {}).get("redirects") or []]
        if canonical_wiki_title(norm) != canonical_wiki_title(target):
            redirects.append(norm)
        row = R.wikipedia_row(lang, info, extracts, redirects, fetched_at=fetched_at)
        self.c.add(row, role, task_ids, source_url)
        if with_html:
            self.page(
                info.get("fullurl") or f"https://{lang}.wikipedia.org/wiki/{target}",
                role,
                task_ids,
                source_url,
            )
        return target

    def wiki_confounders(self, lang: str, title: str, task_ids, source_url: str) -> None:
        candidates: list[str] = []
        os_resp = self.f.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            {
                "action": "opensearch",
                "search": title,
                "limit": 10,
                "namespace": 0,
                "format": "json",
            },
        )
        if os_resp.status == 200:
            data = os_resp.json()
            if isinstance(data, list) and len(data) > 1:
                candidates += data[1]
        search = self._wapi(
            lang,
            {
                "action": "query",
                "list": "search",
                "srsearch": title,
                "srlimit": 10,
                "srnamespace": 0,
            },
        )
        candidates += [h["title"] for h in (search.get("query") or {}).get("search") or []]
        base = re.sub(r"\s*\(.*\)$", "", title)
        candidates += [
            f"{base} (desambiguação)" if lang == "pt" else f"{base} (disambiguation)",
            base,
        ]
        cats = self._wapi(
            lang,
            {
                "action": "query",
                "prop": "categories",
                "titles": title,
                "clshow": "!hidden",
                "cllimit": 10,
            },
        )
        for cat in ((_single_page(cats) or {}).get("categories") or [])[:2]:
            members = self._wapi(
                lang,
                {
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": cat["title"],
                    "cmlimit": 10,
                    "cmnamespace": 0,
                },
            )
            candidates += [
                m["title"] for m in (members.get("query") or {}).get("categorymembers") or []
            ]
        seen = {canonical_wiki_title(title)}
        taken = 0
        for cand in candidates:
            norm = canonical_wiki_title(cand)
            if norm in seen or taken >= self.max_confounders:
                continue
            seen.add(norm)
            if self.wiki_page(lang, norm, "confounder", task_ids, source_url):
                taken += 1

    def crossref_work(self, doi: str, role: str, task_ids=(), source_url: str = "") -> dict | None:
        key = canonical_doi(doi)
        if self.c.has(schema.CROSSREF, key):
            row = self.c.rows[(schema.CROSSREF, key)]
            self.c.add(row, role, task_ids, source_url)
            return row
        got = self.f.get(f"{CROSSREF}/{urllib.parse.quote(key, safe='/')}")
        if got.status != 200:
            if role in ("gold", "harvested"):
                self.c.miss(schema.CROSSREF, key, source_url or key, f"HTTP {got.status}", task_ids)
            return None
        row = R.crossref_row(key, got.text, fetched_at=got.fetched_at)
        self.c.add(row, role, task_ids, source_url)
        return row

    def crossref_confounders(self, gold: dict, task_ids, source_url: str) -> None:
        message = (json.loads(gold["body"]) or {}).get("message") or {}
        title = " ".join(str((message.get("title") or [""])[0]).split())
        container = (message.get("container-title") or [""])[0]
        year = ((message.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        queries = []
        if title:
            queries.append({"query.bibliographic": title, "rows": 10})
        if container and year:
            queries.append(
                {
                    "filter": f"container-title:{container},from-pub-date:{year},"
                    f"until-pub-date:{year}",
                    "rows": 10,
                }
            )
        taken = 0
        for params in queries:
            got = self.f.get(CROSSREF, params)
            if got.status != 200:
                continue
            for item in (got.json().get("message") or {}).get("items") or []:
                doi = canonical_doi(item.get("DOI", ""))
                if not doi or doi == gold["request_key"] or self.c.has(schema.CROSSREF, doi):
                    continue
                if taken >= self.max_confounders:
                    return
                body = {
                    "status": "ok",
                    "message-type": "work",
                    "message-version": "1.0.0",
                    "message": {k: v for k, v in item.items() if k != "score"},
                }
                self.c.add(
                    R.crossref_row(doi, body, fetched_at=got.fetched_at),
                    "confounder",
                    task_ids,
                    source_url,
                )
                taken += 1

    def arxiv_paper(
        self, arxiv_id: str, role: str, task_ids=(), source_url: str = ""
    ) -> dict | None:
        key = canonical_arxiv_id(arxiv_id)
        if self.c.has(schema.ARXIV, key):
            row = self.c.rows[(schema.ARXIV, key)]
            self.c.add(row, role, task_ids, source_url)
            return row
        got = self.f.get(ARXIV_API, {"id_list": key, "max_results": 1})
        row = R.arxiv_row(key, got.text, fetched_at=got.fetched_at) if got.status == 200 else None
        if row is None or not row["title"]:
            if role in ("gold", "harvested"):
                self.c.miss(schema.ARXIV, key, source_url or key, f"HTTP {got.status}", task_ids)
            return None
        self.c.add(row, role, task_ids, source_url)
        self.page(f"https://arxiv.org/abs/{key}", role, task_ids, source_url)
        return row

    def arxiv_confounders(self, gold: dict, task_ids, source_url: str) -> None:
        from evidencequest.local.services import _arxiv_fields, _first_atom_entry

        fields = _arxiv_fields(_first_atom_entry(gold["body"]))
        first_author = (fields["au"].split(";")[0] or "").strip().split(" ")[-1]
        words = re.findall(r"[A-Za-z]{5,}", fields["ti"])[:4]
        queries = []
        if first_author:
            queries.append(f"au:{first_author}")
        if words:
            queries.append(" AND ".join(f"ti:{w}" for w in words[:3]))
        ids: list[str] = []
        for query in queries:
            got = self.f.get(ARXIV_API, {"search_query": query, "max_results": 5})
            if got.status == 200:
                ids += re.findall(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", got.text)
        m = re.fullmatch(r"(\d{4})\.(\d{4,5})", gold["request_key"])
        if m:
            width = len(m.group(2))
            for delta in (-2, -1, 1, 2):
                ids.append(f"{m.group(1)}.{int(m.group(2)) + delta:0{width}d}")
        taken = 0
        for ident in ids:
            key = canonical_arxiv_id(ident)
            if key == gold["request_key"] or self.c.has(schema.ARXIV, key):
                continue
            if taken >= self.max_confounders:
                break
            if self.arxiv_paper(key, "confounder", task_ids, source_url):
                taken += 1

    def _serpapi_params(self, query: str) -> dict:
        # Same Brazil/Portuguese parameters as the harness's `web_search` tool.
        return {
            "q": query,
            "api_key": self.serpapi_key,
            "engine": "google",
            "google_domain": "google.com.br",
            "gl": "br",
            "hl": "pt",
        }

    def _serpapi(self, query: str) -> list[dict]:
        """Google organic results through SerpAPI (errors such as 'out of searches' are
        not cached, so a later run with credits can fill them in)."""
        got = self.f.get(
            "https://serpapi.com/search.json", self._serpapi_params(query), cache_errors=False
        )
        if got.status != 200:
            try:
                reason = got.json().get("error") or got.text[:200]
            except ValueError:
                reason = got.text[:200]
            if got.status in (401, 403, 429):
                self._serpapi_exhausted = f"HTTP {got.status}: {reason}"
            log.warning("SerpAPI failed for %r: HTTP %s %s", query, got.status, reason)
            return []
        return [
            {
                "title": r.get("title", ""),
                "link": r.get("link", ""),
                "snippet": r.get("snippet", ""),
            }
            for r in got.json().get("organic_results") or []
        ]

    def _ddg(self, query: str) -> list[dict]:
        """DuckDuckGo through `ddgs` (no HTTP endpoint to cache): cache the result list.

        A failed or empty search is cached as `[]` too (so reruns are deterministic);
        `--serpapi-fallback` gives those queries a second chance on Google.
        """
        path = self.f._key("ddgs", {"q": query, "region": "br-pt"}, "DDGS", None)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if self.f.offline:
            raise OfflineCacheMiss(f"ddgs {query!r} is not in the cache")
        from ddgs import DDGS

        time.sleep(1.0)
        try:
            raw = DDGS().text(query, region="br-pt", max_results=10)
        except Exception as exc:  # noqa: BLE001
            log.warning("ddgs failed for %r: %s", query, exc)
            raw = []
        results = [
            {"title": r.get("title", ""), "link": r.get("href", ""), "snippet": r.get("body", "")}
            for r in raw
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
        return results

    def web_results(self, query: str) -> list[dict]:
        """Organic results (title, link, snippet) of the live search engine, cached."""
        mode = self.web_search
        if mode == "auto":
            mode = "serpapi" if self.serpapi_key else "ddg"
        if mode == "none":
            return []
        if mode == "serpapi":
            return self._serpapi(query)
        results = self._ddg(query)
        if results:
            self.search_stats["ddg"] += 1
            return results
        self.search_stats["ddg_empty"] += 1
        if not self.serpapi_fallback:
            return []
        # Second chance on Google.  Already-answered queries cost nothing; new calls are
        # capped by the budget, and queries are visited in a fixed order (gold sources
        # first, then harvested searches), so the budget goes to the same queries each run.
        url, params = "https://serpapi.com/search.json", self._serpapi_params(query)
        if self.f.cached(url, params):
            self.search_stats["serpapi_fallback_cached"] += 1
            return self._serpapi(query)
        if (
            self.f.offline
            or self._serpapi_exhausted
            or self.search_stats["serpapi_fallback_new"] >= self.serpapi_fallback
        ):
            self.search_stats["serpapi_fallback_skipped"] += 1
            return []
        self.search_stats["serpapi_fallback_new"] += 1
        results = self._serpapi(query)
        log.info(
            "  SerpAPI fallback %d/%d: %r -> %d results",
            self.search_stats["serpapi_fallback_new"],
            self.serpapi_fallback,
            query,
            len(results),
        )
        return results

    def web_confounders(self, query: str, task_ids, source_url: str, role="confounder") -> None:
        taken = 0
        for result in self.web_results(query):
            link = result.get("link")
            if not link or taken >= max(self.max_confounders, 10):
                continue
            service, key = classify_url(link)
            if service == schema.WIKIPEDIA:
                lang, title = key.split(":", 1)
                if self.wiki_page(lang, title, role, task_ids, source_url):
                    # Keep the engine's own snippet for the article URL.
                    row = self.c.rows.get((schema.WEB, canonical_url(link)))
                    if row is not None and not row["snippet"]:
                        row["snippet"] = result.get("snippet", "")
                    taken += 1
                continue
            if service != schema.WEB:
                continue
            if self.page(
                link,
                role,
                task_ids,
                source_url,
                snippet=result.get("snippet", ""),
                title=result.get("title") or None,
            ):
                taken += 1

    # Two IBGE hosts serve the same tables: SIDRA (`apisidra.ibge.gov.br`) and the
    # agregados/localidades APIs (`servicodados.ibge.gov.br`).  When servicodados cannot be
    # reached (`--ibge-source sidra`, or `auto` once the host stops answering), every
    # agregados bulk response and the localidades lists are *derived* from SIDRA data:
    # same numbers, reshaped into the agregados JSON layout.  Derived rows say so in
    # provenance.parquet and manifest.json (`ibge.agregados_source`).

    def _agregados_up(self) -> bool:
        return self.ibge_source != "sidra" and self.f.available(AGREGADOS)

    def _agregados_failed(self, exc: Exception) -> None:
        if not self.agregados_failure:
            log.warning(
                "servicodados.ibge.gov.br unavailable (%s); deriving agregados and localidades "
                "from SIDRA from now on.",
                exc,
            )
        self.agregados_failure = str(exc)
        # One failure is enough: do not pay the timeouts again for every bulk combination.
        self.f.down_hosts.add(Fetcher.host(AGREGADOS))

    def _sidra_get(self, path: str):
        """GET a SIDRA `/values` path; `None` (and a recorded miss) when it cannot be fetched."""
        url = f"{SIDRA}/{path}"
        try:
            got = self.f.get(url)
        except FetchError as exc:
            self.c.miss(schema.IBGE_SIDRA, path, url, str(exc))
            return None
        return got if got.status == 200 and _nonempty_list(got.text) else None

    def _sidra_catalogue(self, table: str, wanted: dict) -> tuple[list[str], list[str]]:
        """Variables and periods of a table, from one national-level SIDRA query."""
        got = self._sidra_get(f"t/{table}/n1/all/v/all/p/all")
        known: dict[str, set[str]] = defaultdict(set)
        if got is not None:
            data = got.json()
            dims = sidra_dimensions(data)
            for row in data[1:]:
                known[str(row.get(f"D{dims['variable']}C") or "")].add(
                    str(row.get(f"D{dims['period']}C") or "")
                )
        variables = sorted(
            set(wanted["variables"]) & set(known) if known else set(wanted["variables"]),
            key=int,
        )
        periods = set().union(*(known[v] for v in variables)) if known else set()
        periods = {p for p in periods if p.isdigit()} or set(wanted["periods"])
        return variables, sorted(periods, key=int)

    def ibge_bulk(self, tables: dict[str, dict]) -> dict[str, Any]:
        """Download whole tables; returns a summary for the manifest."""
        summary = {}
        for table, wanted in sorted(tables.items(), key=lambda kv: int(kv[0])):
            periods = variables = None
            if self._agregados_up():
                try:
                    meta = self.f.get(f"{AGREGADOS}/agregados/{table}/metadados")
                    periods_resp = self.f.get(f"{AGREGADOS}/agregados/{table}/periodos")
                except FetchError as exc:
                    self._agregados_failed(exc)
                else:
                    for name, got in (("metadados", meta), ("periodos", periods_resp)):
                        if got.status == 200:
                            self.c.add(
                                R.ibge_row(
                                    schema.IBGE_AGREGADOS,
                                    f"agregados/{table}/{name}",
                                    got.text,
                                    url=got.url,
                                    fetched_at=got.fetched_at,
                                ),
                                "bulk",
                            )
                    periods = sorted(
                        {str(p["id"]) for p in periods_resp.json()}
                        if periods_resp.status == 200
                        else set(wanted["periods"]),
                        key=int,
                    )
                    known_vars = (
                        {str(v["id"]) for v in meta.json().get("variaveis") or []}
                        if meta.status == 200
                        else set()
                    )
                    variables = sorted(
                        set(wanted["variables"]) & known_vars
                        if known_vars
                        else set(wanted["variables"]),
                        key=int,
                    )
            if periods is None:
                variables, periods = self._sidra_catalogue(table, wanted)
            stored = derived = 0
            for variable in variables:
                for period in periods:
                    for level in IBGE_LEVELS:
                        skey = sidra_bulk_key(table, level, variable, period)
                        sidra = self._sidra_get(skey)
                        if sidra is not None:
                            self.c.add(
                                R.ibge_row(
                                    schema.IBGE_SIDRA,
                                    skey,
                                    sidra.text,
                                    url=sidra.url,
                                    fetched_at=sidra.fetched_at,
                                ),
                                "bulk",
                            )
                            stored += 1
                        akey = agregados_bulk_key(table, level, variable, period)
                        aurl = (
                            f"{AGREGADOS}/agregados/{table}/periodos/{period}/variaveis/{variable}"
                        )
                        if self._agregados_up():
                            try:
                                agreg = self.f.get(aurl, {"localidades": f"N{level}[all]"})
                            except FetchError as exc:
                                self._agregados_failed(exc)
                            else:
                                if agreg.status == 200 and _nonempty_list(agreg.text):
                                    self.c.add(
                                        R.ibge_row(
                                            schema.IBGE_AGREGADOS,
                                            akey,
                                            agreg.text,
                                            url=agreg.url,
                                            fetched_at=agreg.fetched_at,
                                        ),
                                        "bulk",
                                    )
                                    stored += 1
                                continue
                        if sidra is None:
                            continue
                        body = sidra_to_agregados(sidra.json())
                        if not body:
                            continue
                        self.c.add(
                            R.ibge_row(
                                schema.IBGE_AGREGADOS,
                                akey,
                                body,
                                url=f"{aurl}?localidades=N{level}[all]",
                                fetched_at=sidra.fetched_at,
                            ),
                            "bulk",
                            note=f"derived from SIDRA {sidra.url}",
                        )
                        stored += 1
                        derived += 1
            summary[table] = {
                "variables": variables,
                "periods": periods,
                "levels": list(IBGE_LEVELS),
                "bulk_items": stored,
                "agregados_derived_from_sidra": derived,
            }
        self.ibge_localidades()
        return summary

    def ibge_localidades(self) -> None:
        """The localidades lists: live when servicodados answers, else derived from SIDRA."""
        wanted = (
            ("localidades/municipios", None),
            ("localidades/municipios?view=nivelado", {"view": "nivelado"}),
            ("localidades/estados", None),
        )
        missing = []
        for key, params in wanted:
            path = key.split("?")[0][len("localidades/") :]
            if self._agregados_up():
                try:
                    got = self.f.get(f"{LOCALIDADES}/{path}", params)
                except FetchError as exc:
                    self._agregados_failed(exc)
                else:
                    if got.status == 200:
                        self.c.add(
                            R.ibge_row(
                                schema.IBGE_LOCALIDADES,
                                key,
                                got.text,
                                url=got.url,
                                fetched_at=got.fetched_at,
                            ),
                            "bulk",
                        )
                    continue
            missing.append(key)
        if not missing:
            return
        sidra = self._sidra_get(SIDRA_MUNICIPIOS)
        if sidra is None:
            for key in missing:
                self.c.miss(
                    schema.IBGE_LOCALIDADES,
                    key,
                    f"{LOCALIDADES}/{key[len('localidades/') :]}",
                    "servicodados unavailable and the SIDRA municipality list could not be fetched",
                )
            return
        derived = derive_localidades(sidra.json())
        for key in missing:
            self.c.add(
                R.ibge_row(
                    schema.IBGE_LOCALIDADES,
                    key,
                    derived[key],
                    url=f"{LOCALIDADES}/{key[len('localidades/') :]}",
                    fetched_at=sidra.fetched_at,
                ),
                "bulk",
                note=f"derived from SIDRA {sidra.url} and the static UF table",
            )
        self.localidades_derived = sorted(missing)

    def ibge_error_probes(self, table: str, variable: str, period: str) -> None:
        """Capture the live error shapes for unknown table / period / variable.

        Probes against an unavailable host are skipped: the server then answers with the
        built-in error shapes of `evidencequest.local.ibge`.
        """
        probes = {
            schema.IBGE_SIDRA: {
                "unknown_table": ("999999", f"{SIDRA}/t/999999/n1/all/v/{variable}/p/{period}"),
                "invalid_period": ("1899", f"{SIDRA}/t/{table}/n1/all/v/{variable}/p/1899"),
                "invalid_variable": ("999999", f"{SIDRA}/t/{table}/n1/all/v/999999/p/{period}"),
            },
            schema.IBGE_AGREGADOS: {
                "unknown_table": (
                    "999999",
                    f"{AGREGADOS}/agregados/999999/periodos/{period}/"
                    f"variaveis/{variable}?localidades=N1[all]",
                ),
                "invalid_period": (
                    "1899",
                    f"{AGREGADOS}/agregados/{table}/periodos/1899/"
                    f"variaveis/{variable}?localidades=N1[all]",
                ),
                "invalid_variable": (
                    "999999",
                    f"{AGREGADOS}/agregados/{table}/periodos/"
                    f"{period}/variaveis/999999?localidades=N1[all]",
                ),
            },
        }
        for service, kinds in probes.items():
            for kind, (value, url) in kinds.items():
                if service == schema.IBGE_AGREGADOS and not self._agregados_up():
                    self.error_probes_skipped.append(f"{service}:{kind}")
                    continue
                try:
                    got = self.f.get(url)
                except FetchError as exc:
                    if service == schema.IBGE_AGREGADOS:
                        self._agregados_failed(exc)
                    self.error_probes_skipped.append(f"{service}:{kind}")
                    continue
                body = got.text.replace(value, VALUE_PLACEHOLDER)
                self.c.add(
                    R.ibge_row(
                        service,
                        error_key(kind),
                        body,
                        url=url,
                        status=got.status,
                        content_type=got.content_type,
                        fetched_at=got.fetched_at,
                    ),
                    "bulk",
                )
                self.c.golden[("error_probe", url)] = R.golden_row(
                    "error_probe",
                    service,
                    url,
                    got.status,
                    got.content_type,
                    got.text,
                    got.fetched_at,
                )

    def golden(self, service: str, url: str, task_ids=()) -> None:
        """Capture the live response of an IBGE source URL (skipped when the host is down)."""
        if ("source", url) in self.c.golden:
            return
        if service != schema.IBGE_SIDRA and not self._agregados_up():
            self.golden_skipped += 1
            return
        try:
            got = self.f.get(url)
        except FetchError as exc:
            if service != schema.IBGE_SIDRA:
                self._agregados_failed(exc)
                self.golden_skipped += 1
            else:
                self.c.miss(service, url, url, str(exc), task_ids)
            return
        self.c.golden[("source", url)] = R.golden_row(
            "source", service, url, got.status, got.content_type, got.text, got.fetched_at
        )

    def ibge_status(self) -> dict[str, Any]:
        """What the manifest records about the IBGE sources used."""
        live = self.ibge_source != "sidra" and not self.agregados_failure
        return {
            "source": self.ibge_source,
            "agregados_source": "servicodados" if live else "derived_from_sidra",
            "servicodados_error": self.agregados_failure or None,
            "localidades_derived": self.localidades_derived,
            "golden_samples_skipped": self.golden_skipped,
            "error_probes_skipped": self.error_probes_skipped,
        }


SIDRA_MUNICIPIOS = "t/4714/n6/all/v/93/p/2022"  # every municipality (Censo 2022)
_REGIONS = {
    "1": ("N", "Norte"),
    "2": ("NE", "Nordeste"),
    "3": ("SE", "Sudeste"),
    "4": ("S", "Sul"),
    "5": ("CO", "Centro-Oeste"),
}


def sidra_dimensions(data: list[dict]) -> dict[str, str]:
    """Which SIDRA dimension (`D1`..`D3`) holds the locality, the variable and the period.

    SIDRA orders the dimensions as the query does; the builder's queries are
    `n…/v…/p…`, so the default is locality=1, variable=2, period=3.  The header row is
    checked in case SIDRA orders them differently.
    """
    dims = {"locality": "1", "variable": "2", "period": "3"}
    if not data:
        return dims
    header = data[0]
    level_name = str((data[1] if len(data) > 1 else {}).get("NN") or "")
    found = {}
    for d in ("1", "2", "3"):
        name = str(header.get(f"D{d}N") or "")
        if name.startswith("Variável"):
            found["variable"] = d
        elif level_name and name == level_name:
            found["locality"] = d
    if len(found) == 2:
        found["period"] = ({"1", "2", "3"} - set(found.values())).pop()
        return found
    return dims


def sidra_to_agregados(data: list[dict]) -> list[dict]:
    """Reshape a SIDRA bulk response (one table/level/variable/period) like agregados.

    Gives `[{"id", "variavel", "unidade", "resultados": [{"classificacoes": [], "series":
    [{"localidade": {"id", "nivel": {"id": "N6", "nome": "Município"}, "nome"}, "serie":
    {period: value}}]}]}]` — the layout of
    `/api/v3/agregados/{t}/periodos/{p}/variaveis/{v}?localidades=N{L}[all]`.  Values are
    SIDRA's strings (including `-`, `...`, `X`), as agregados returns them.
    """
    if not data or len(data) < 2:
        return []
    dims = sidra_dimensions(data)
    loc, var, per = dims["locality"], dims["variable"], dims["period"]
    out: dict[str, dict] = {}
    for row in data[1:]:
        vid = str(row.get(f"D{var}C") or "")
        block = out.setdefault(
            vid,
            {
                "id": vid,
                "variavel": row.get(f"D{var}N"),
                "unidade": row.get("MN"),
                "resultados": [{"classificacoes": [], "series": []}],
            },
        )
        code = str(row.get(f"D{loc}C") or "")
        name = re.sub(r"\s+\(([A-Z]{2})\)$", r" - \1", str(row.get(f"D{loc}N") or ""))
        block["resultados"][0]["series"].append(
            {
                "localidade": {
                    "id": code,
                    "nivel": {"id": f"N{row.get('NC')}", "nome": row.get("NN")},
                    "nome": name,
                },
                "serie": {str(row.get(f"D{per}C") or ""): row.get("V")},
            }
        )
    return list(out.values())


def derive_localidades(sidra_municipios: list[dict]) -> dict[str, list[dict]]:
    """Localidades lists from a SIDRA municipality listing plus the static UF table.

    The municipality ids, names and states are exact; the micro/mesorregião and região
    imediata/intermediária levels are not in SIDRA's listing and are `null` (full view) or
    absent (`view=nivelado`).
    """
    from evidencequest.tools import _IBGE_UFS

    def uf_obj(code: str) -> dict:
        sigla, nome = _IBGE_UFS[code]
        rsig, rnome = _REGIONS[code[0]]
        return {
            "id": int(code),
            "sigla": sigla,
            "nome": nome,
            "regiao": {"id": int(code[0]), "sigla": rsig, "nome": rnome},
        }

    estados = [uf_obj(code) for code in sorted(_IBGE_UFS, key=lambda c: _IBGE_UFS[c][1])]
    dims = sidra_dimensions(sidra_municipios)
    loc = dims["locality"]
    municipios: dict[str, str] = {}
    for row in sidra_municipios[1:]:
        code = str(row.get(f"D{loc}C") or "")
        if len(code) != 7 or code[:2] not in _IBGE_UFS:
            continue
        name = re.sub(r"\s+(?:-\s+[A-Z]{2}|\([A-Z]{2}\))$", "", str(row.get(f"D{loc}N") or ""))
        municipios[code] = name
    full, nivelado = [], []
    for code in sorted(municipios, key=int):
        uf = uf_obj(code[:2])
        full.append(
            {
                "id": int(code),
                "nome": municipios[code],
                "microrregiao": {
                    "id": None,
                    "nome": None,
                    "mesorregiao": {"id": None, "nome": None, "UF": uf},
                },
                "regiao-imediata": None,
            }
        )
        nivelado.append(
            {
                "municipio-id": int(code),
                "municipio-nome": municipios[code],
                "UF-id": uf["id"],
                "UF-sigla": uf["sigla"],
                "UF-nome": uf["nome"],
                "regiao-id": uf["regiao"]["id"],
                "regiao-sigla": uf["regiao"]["sigla"],
                "regiao-nome": uf["regiao"]["nome"],
            }
        )
    return {
        "localidades/municipios": full,
        "localidades/municipios?view=nivelado": nivelado,
        "localidades/estados": estados,
    }


def _number_variants(value: str) -> set[str]:
    text = str(value).strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return {text} if len(text) >= 4 else set()
    integer, _, frac = text.partition(".")
    digits = integer.lstrip("-")
    if len(digits) < 3:
        return set()  # small values match by chance everywhere
    groups = []
    rest = digits
    while len(rest) > 3:
        groups.insert(0, rest[-3:])
        rest = rest[:-3]
    groups.insert(0, rest)
    sign = "-" if integer.startswith("-") else ""
    out = {text}
    for sep in (".", ",", " ", " "):
        grouped = sign + sep.join(groups)
        out.add(grouped + (("," if sep == "." else ".") + frac if frac else ""))
    return out


def task_values(task: dict) -> set[str]:
    """Ground truth + the values written in the source notes (operands)."""
    values = set(_number_variants(task.get("ground_truth", "")))
    for source in task.get("sources") or []:
        for m in re.finditer(
            r"(?<![\w.,])(\d{1,3}(?:[.,]\d{3})+|\d{3,})(?:[.,]\d+)?(?![\w])",
            source.get("note") or "",
        ):
            raw = m.group(0)
            if re.fullmatch(r"(19|20)\d\d", raw):
                continue  # years are everywhere
            normalized = re.sub(r"[.,](?=\d{3}\b)", "", raw).replace(",", ".")
            values |= _number_variants(normalized)
    return values


def leak_scan(collector: Collector, tasks: dict[str, dict], context: int = 80) -> list[dict]:
    """Flag confounder/harvested rows whose text contains a value of one of their tasks."""
    flags = []
    by_doc = defaultdict(list)
    for prov in collector.provenance.values():
        by_doc[prov["doc_id"]].append(prov)
    for row in collector.rows.values():
        provs = by_doc.get(row["doc_id"], [])
        if not provs or any(p["role"] in ("gold", "bulk") for p in provs):
            continue
        text = " ".join(
            [row.get("title") or "", row.get("search_text") or "", row.get("markdown") or ""]
        )
        if row["service"] == schema.CROSSREF:
            text += " " + row["body"]
        task_ids = sorted({t for p in provs for t in p["task_ids"]})
        for task_id in task_ids:
            task = tasks.get(task_id)
            if task is None:
                continue
            for value in sorted(task_values(task)):
                if value not in text:  # cheap pre-check; the regex below is ~20x slower
                    continue
                for m in re.finditer(rf"(?<![\d.,]){re.escape(value)}(?![\d])", text):
                    snippet = text[max(0, m.start() - context) : m.end() + context]
                    flags.append(
                        {
                            "doc_id": row["doc_id"],
                            "service": row["service"],
                            "request_key": row["request_key"],
                            "task_id": task_id,
                            "value": value,
                            "context": re.sub(r"\s+", " ", snippet),
                        }
                    )
                    break
    flags_by_doc = defaultdict(list)
    for f in flags:
        flags_by_doc[f["doc_id"]].append(f)
    for prov in collector.provenance.values():
        hits = flags_by_doc.get(prov["doc_id"])
        if hits:
            prov["leak_flag"] = True
            prov["leak_context"] = " | ".join(
                f"[{h['task_id']}] {h['value']}: {h['context']}" for h in hits
            )[:2000]
    return flags


_HARVEST = {
    "visit_webpage": re.compile(r"visit_webpage\(\s*(?:url\s*=\s*)?[\"']([^\"']+)[\"']"),
    "wikipedia_search": re.compile(r"wikipedia_search\(\s*(?:query\s*=\s*)?[\"']([^\"']+)[\"']"),
    "crossref_doi": re.compile(r"crossref_search\([^)]*doi\s*=\s*[\"']([^\"']+)[\"']"),
    "arxiv_id": re.compile(
        r"arxiv_search\(\s*(?:query\s*=\s*)?[\"'](\d{4}\.\d{4,5}(?:v\d+)?)[\"']"
    ),
    "web_search": re.compile(r"web_search\(\s*(?:query\s*=\s*)?[\"']([^\"']+)[\"']"),
}


def harvest_requests(patterns: list[str]) -> dict[str, list[tuple[str, str]]]:
    """(kind -> [(value, task_id)]) from `tool_calls.jsonl` files matching `patterns`."""
    found: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for pattern in patterns:
        for path in sorted(glob.glob(pattern, recursive=True)):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        call = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    code = str(call.get("arguments") or "")
                    for kind, regex in _HARVEST.items():
                        for m in regex.finditer(code):
                            found[kind].add((m.group(1).strip(), str(call.get("id"))))
    return {k: sorted(v) for k, v in found.items()}


def tool_indicator_tables() -> dict[str, dict[str, list[str]]]:
    """Tables/variables behind `ibge_dados` indicators (so every indicator works locally)."""
    from evidencequest.tools import _IBGE_INDICADORES

    tables: dict[str, dict[str, set]] = defaultdict(
        lambda: {"variables": set(), "periods": set(), "levels": set()}
    )
    for spec in _IBGE_INDICADORES.values():
        tables[str(spec["agregado"])]["variables"].add(str(spec["variavel"]))
    tables["200"]["variables"].add("93")
    return {t: {k: sorted(v) for k, v in info.items()} for t, info in tables.items()}


def merge_tables(*parts: dict) -> dict[str, dict[str, list[str]]]:
    merged: dict[str, dict[str, set]] = defaultdict(
        lambda: {"variables": set(), "periods": set(), "levels": set()}
    )
    for part in parts:
        for table, info in part.items():
            for key in ("variables", "periods", "levels"):
                merged[table][key].update(info.get(key) or [])
    return {t: {k: sorted(v) for k, v in info.items()} for t, info in merged.items()}


def _title_from_note(note: str) -> str:
    quoted = re.findall(r"«([^»]+)»|\"([^\"]+)\"", note)
    for a, b in quoted:
        if a or b:
            return a or b
    return re.split(r"[:—(;]", note, maxsplit=1)[0].strip()


def build(args) -> dict[str, Any]:
    tasks_list = load_tasks(args.eval)
    if args.limit_tasks:
        tasks_list = tasks_list[: args.limit_tasks]
    tasks = {str(t["id"]): t for t in tasks_list}
    inventory = build_inventory(tasks_list)
    ibge_source = getattr(args, "ibge_source", "auto")
    skip_hosts = list(getattr(args, "skip_host", None) or [])
    if ibge_source == "sidra":
        skip_hosts.append(Fetcher.host(AGREGADOS))
    fetcher = args.fetcher or Fetcher(
        Path(args.cache), args.contact, offline=args.offline, page_user_agent=args.page_user_agent
    )
    fetcher.skip_hosts.update(h.lower() for h in skip_hosts)
    collector = Collector()
    builder = Builder(
        fetcher,
        collector,
        max_confounders=args.max_confounders,
        web_search=args.web_search,
        serpapi_key=os.getenv("SERPAPI_API_KEY"),
        serpapi_fallback=getattr(args, "serpapi_fallback", 0),
        ibge_source=ibge_source,
    )

    log.info("Inventory: %d distinct requests from %d tasks.", len(inventory), len(tasks))

    def guarded(service: str, key: str, url: str, task_ids, fn, *a, **kw):
        """Run one fetch step; a network failure becomes a recorded miss, not an abort."""
        try:
            return fn(*a, **kw)
        except FetchError as exc:
            log.warning("  miss: %s %s (%s)", service, key, exc)
            collector.miss(service, key, url, str(exc), task_ids)
            return None
        except Exception as exc:  # one odd page must not end a multi-hour build
            log.warning(
                "  miss: %s %s (unexpected %s: %s)",
                service,
                key,
                type(exc).__name__,
                exc,
                exc_info=log.isEnabledFor(logging.DEBUG),
            )
            collector.miss(service, key, url, f"{type(exc).__name__}: {exc}", task_ids)
            return None

    # Gold sources.
    for n, item in enumerate(inventory, 1):
        ids = item.task_ids
        if n % 25 == 0:
            log.info("  gold %d/%d", n, len(inventory))
        g = (item.service, item.request_key, item.url, ids)
        if item.service == schema.WIKIPEDIA:
            lang, title = item.request_key.split(":", 1)
            target = guarded(*g, builder.wiki_page, lang, title, "gold", ids, item.url)
            if target and args.max_confounders:
                guarded(*g, builder.wiki_confounders, lang, target, ids, item.url)
        elif item.service == schema.CROSSREF:
            row = guarded(*g, builder.crossref_work, item.request_key, "gold", ids, item.url)
            if row and args.max_confounders:
                guarded(*g, builder.crossref_confounders, row, ids, item.url)
        elif item.service == schema.ARXIV:
            row = guarded(*g, builder.arxiv_paper, item.request_key, "gold", ids, item.url)
            if row and args.max_confounders:
                guarded(*g, builder.arxiv_confounders, row, ids, item.url)
        elif item.service in (schema.IBGE_SIDRA, schema.IBGE_AGREGADOS, schema.IBGE_LOCALIDADES):
            builder.golden(item.service, item.url, ids)
        else:
            guarded(*g, builder.page, item.url, "gold", ids, item.url)

    # Web-search confounders (queries from source titles and notes).
    if args.web_search != "none" and args.max_confounders:
        for item in inventory:
            if item.service in (schema.IBGE_SIDRA, schema.IBGE_AGREGADOS, schema.IBGE_LOCALIDADES):
                continue
            queries = []
            if item.service == schema.WIKIPEDIA:
                queries.append(item.request_key.split(":", 1)[1])
            for note in item.notes[:1]:
                queries.append(_title_from_note(note))
            for query in dict.fromkeys(q for q in queries if q and len(q) > 3):
                guarded(
                    "web_search",
                    query,
                    item.url,
                    item.task_ids,
                    builder.web_confounders,
                    query,
                    item.task_ids,
                    item.url,
                )

    # IBGE bulk tables (cited ∪ ibge_dados indicators) and error probes.
    tables = merge_tables(ibge_tables(inventory), tool_indicator_tables())
    ibge_summary = builder.ibge_bulk(tables)
    builder.ibge_error_probes("200", "93", "2000")
    if builder.ibge_status()["agregados_source"] != "servicodados":
        log.info(
            "IBGE: agregados and localidades derived from SIDRA (%d golden samples and %d "
            "agregados error probes skipped).",
            builder.golden_skipped,
            len(builder.error_probes_skipped),
        )

    # Harvested requests from real traces.
    if args.harvest:
        harvested = harvest_requests(args.harvest)
        log.info("Harvest: %s.", ", ".join(f"{len(v)} {k}" for k, v in sorted(harvested.items())))
        for url, tid in harvested.get("visit_webpage", []):
            service, key = classify_url(url)
            if service == schema.WEB:
                guarded(service, key, url, [tid], builder.page, url, "harvested", [tid], url)
            elif service == schema.WIKIPEDIA:
                guarded(
                    service,
                    key,
                    url,
                    [tid],
                    builder.wiki_page,
                    *key.split(":", 1),
                    "harvested",
                    [tid],
                    url,
                )

        def wiki_search(query: str, tid: str) -> None:
            got = fetcher.get(
                f"https://{WIKIPEDIA_EDITION}.wikipedia.org/w/api.php",
                {
                    "action": "opensearch",
                    "search": query,
                    "limit": 1,
                    "namespace": 0,
                    "format": "json",
                },
            )
            titles = got.json()[1] if got.status == 200 else []
            if titles:
                builder.wiki_page(WIKIPEDIA_EDITION, titles[0], "harvested", [tid], query)

        for query, tid in harvested.get("wikipedia_search", []):
            guarded(schema.WIKIPEDIA, query, query, [tid], wiki_search, query, tid)
        for doi, tid in harvested.get("crossref_doi", []):
            guarded(
                schema.CROSSREF,
                doi,
                doi,
                [tid],
                builder.crossref_work,
                doi,
                "harvested",
                [tid],
                doi,
            )
        for ident, tid in harvested.get("arxiv_id", []):
            guarded(
                schema.ARXIV,
                ident,
                ident,
                [tid],
                builder.arxiv_paper,
                ident,
                "harvested",
                [tid],
                ident,
            )
        if args.harvest_web_search:
            for query, tid in harvested.get("web_search", [])[: args.harvest_web_search]:
                guarded(
                    "web_search",
                    query,
                    query,
                    [tid],
                    builder.web_confounders,
                    query,
                    [tid],
                    query,
                    role="harvested",
                )

    if builder.search_stats:
        log.info("Web searches: %s", dict(sorted(builder.search_stats.items())))
    if builder._serpapi_exhausted:
        log.warning("SerpAPI stopped answering: %s", builder._serpapi_exhausted)
    log.info("Network phase done. Answer-leak scan over %d rows...", len(collector.rows))
    started = time.monotonic()
    flags = leak_scan(collector, tasks)
    log.info("  %d leak flags (%.0f s).", len(flags), time.monotonic() - started)
    dropped = 0
    if args.drop_flagged and flags:
        flagged = {f["doc_id"] for f in flags}
        for key in [k for k, row in collector.rows.items() if row["doc_id"] in flagged]:
            del collector.rows[key]
            dropped += 1
        collector.provenance = {
            k: p for k, p in collector.provenance.items() if p["doc_id"] not in flagged
        }

    eval_sha = schema.sha256_file(args.eval)
    log.info("Writing %s (%d rows)...", args.out, len(collector.rows))
    manifest = R.write_snapshot(
        args.out,
        list(collector.rows.values()),
        list(collector.provenance.values()),
        list(collector.golden.values()),
        snapshot_date=args.snapshot_date,
        extra={
            "eval": {"path": str(Path(args.eval).name), "sha256": eval_sha, "tasks": len(tasks)},
            "ibge_tables": ibge_summary,
            "ibge": builder.ibge_status(),
            "build": {
                "max_confounders": args.max_confounders,
                "web_search": args.web_search,
                "search_stats": dict(sorted(builder.search_stats.items())),
                "harvest": bool(args.harvest),
                "leak_flags": len(flags),
                "dropped_flagged": dropped,
                "misses": len(collector.misses),
            },
        },
    )
    write_reports(Path(args.out), flags, collector.misses, builder.ibge_status())
    log.info(
        "Wrote %s: %d rows (%s); %d leak flags, %d misses.",
        args.out,
        manifest["files"][schema.SNAPSHOT_FILE]["rows"],
        manifest["rows_per_service"],
        len(flags),
        len(collector.misses),
    )
    return manifest


def write_reports(
    out: Path, flags: list[dict], misses: list[dict], ibge: dict | None = None
) -> None:
    lines = ["# Snapshot build review", ""]
    if ibge and ibge.get("agregados_source") != "servicodados":
        lines += [
            "## IBGE: agregados and localidades derived from SIDRA",
            "",
            f"- IBGE source mode: `{ibge['source']}`"
            + (
                f"; servicodados error: {ibge['servicodados_error']}"
                if ibge.get("servicodados_error")
                else ""
            ),
            "- `ibge_agregados` bulk rows were rebuilt from the SIDRA bulk rows (same values, "
            "agregados JSON layout; `classificacoes` empty).",
            f"- Localidades lists derived from SIDRA + the static UF table: "
            f"{', '.join(f'`{k}`' for k in ibge.get('localidades_derived') or []) or 'none'} "
            "(micro/mesorregião and região imediata are null).",
            f"- Golden samples of agregados/localidades source URLs skipped: "
            f"{ibge.get('golden_samples_skipped', 0)} (not comparable with the live API).",
            f"- Agregados error probes skipped (the server uses its built-in error shapes): "
            f"{', '.join(ibge.get('error_probes_skipped') or []) or 'none'}.",
            "",
        ]
    lines += [f"## Answer-leak flags ({len(flags)})", ""]
    if not flags:
        lines.append("None.")
    for f in flags:
        lines.append(
            f"- `{f['service']}` `{f['request_key']}` — task `{f['task_id']}`, value "
            f"`{f['value']}`: …{f['context']}…"
        )
    lines += ["", f"## Sources that could not be fetched ({len(misses)})", ""]
    if not misses:
        lines.append("None.")
    for m in misses:
        lines.append(
            f"- `{m['service']}` `{m['request_key']}` ({m['url']}): {m['reason']} "
            f"— tasks {', '.join(m['task_ids']) or '-'}"
        )
    (out / "build_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory", help="List the requests the snapshot must serve.")
    inv.add_argument("--eval", default=str(ROOT / "data" / "eval.jsonl"))
    inv.add_argument("-o", "--output", default=None, help="JSON file (default: stdout).")

    b = sub.add_parser("build", help="Fetch everything and write the snapshot.")
    b.add_argument("--eval", default=str(ROOT / "data" / "eval.jsonl"))
    b.add_argument("--out", default="local_snapshot")
    b.add_argument("--cache", default=str(ROOT / ".cache" / "local_build"))
    b.add_argument(
        "--contact",
        default=os.getenv("EVIDENCEQUEST_CONTACT", ""),
        help="Contact e-mail for the User-Agent (arXiv/Crossref/Wikipedia policy).",
    )
    b.add_argument("--offline", action="store_true", help="Use the cache only.")
    b.add_argument("--max-confounders", type=int, default=8)
    b.add_argument("--web-search", default="auto", choices=["auto", "serpapi", "ddg", "none"])
    b.add_argument(
        "--serpapi-fallback",
        type=int,
        default=0,
        metavar="N",
        help="With --web-search ddg: re-ask DuckDuckGo queries that returned nothing to "
        "SerpAPI (Google; needs SERPAPI_API_KEY), at most N new SerpAPI searches per build.",
    )
    b.add_argument(
        "--harvest",
        nargs="*",
        default=[],
        help="Glob(s) of tool_calls.jsonl files from real runs to harvest.",
    )
    b.add_argument(
        "--harvest-web-search",
        type=int,
        default=0,
        help="Also replay up to N harvested web_search queries.",
    )
    b.add_argument(
        "--drop-flagged",
        action="store_true",
        help="Drop confounders flagged by the answer-leak scan.",
    )
    b.add_argument(
        "--ibge-source",
        default="auto",
        choices=["auto", "sidra"],
        help="auto: agregados/localidades from servicodados.ibge.gov.br, derived from SIDRA "
        "if that host does not answer; sidra: never contact servicodados, derive everything "
        "from SIDRA (apisidra.ibge.gov.br).",
    )
    b.add_argument(
        "--skip-host",
        action="append",
        default=[],
        help="Never contact this host (repeatable); its requests are recorded as misses.",
    )
    b.add_argument("--snapshot-date", default=None)
    b.add_argument("--page-user-agent", default=None)
    b.add_argument("--limit-tasks", type=int, default=0, help="Debug: first N tasks only.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "inventory":
        report = inventory_report(load_tasks(args.eval))
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return 0

    schema.require_local_extra("pyarrow")
    if not args.contact and not args.offline:
        parser.error(
            "--contact (or EVIDENCEQUEST_CONTACT) is required: arXiv, Crossref and "
            "Wikipedia ask API clients for a reachable contact."
        )
    args.fetcher = None
    build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
