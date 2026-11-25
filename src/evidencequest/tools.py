"""
Custom tools for the EvidenceQuest evaluation harness.

Ten tools are defined here:
- `RegionDuckDuckGoSearchTool`: free DuckDuckGo search with a `region` code.
- `RegionGoogleSearchTool`: Google search (SerpAPI/Serper) with country and
  domain parameters.
- `RegionWikipediaSearchTool`: Wikipedia search with exact-title guidance,
  automatic title resolution and an output cap.
- `ArxivSearchTool`: arXiv search returning paper metadata (title, authors,
  date, ID, categories) and abstracts.
- `IbgeMunicipiosTool`: resolve a Brazilian municipality name to its IBGE code.
- `IbgeDadosTool`: fetch IBGE census / population-estimate / GDP values for a
  municipality (or a whole state, for rankings), with full provenance.
- `CrossrefSearchTool`: look up a DOI or search Crossref metadata (title,
  authors, publication year) — the bibliometric source family.
- `SearchArtifactTool`: grep-like search inside a spilled (oversized) output.
- `ReadArtifactTool`: read a line range of a spilled output.
- `ListArtifactsTool`: list the spilled outputs available for the current task.

All other tools (PythonInterpreterTool, FinalAnswerTool, VisitWebpageTool)
come from smolagents.default_tools.
"""

import os
import re
import threading
import time
import unicodedata
from datetime import datetime

from smolagents.default_tools import (
    DuckDuckGoSearchTool,
    GoogleSearchTool,
    VisitWebpageTool,
    WikipediaSearchTool,
)
from smolagents.tools import Tool

from .artifacts import (
    DEFAULT_CONTEXT_LINES,
    DEFAULT_MAX_MATCHES,
    DEFAULT_READ_MAX_CHARS,
)

# arXiv IDs come in a modern ("1605.08386", optionally "arXiv:1605.08386") and
# a legacy ("math.CO/0211159", "quant-ph/0201082v1") form, each with an
# optional version suffix.  A query matching this pattern is treated as a
# request for that exact paper instead of a free-text search.
_ARXIV_ID_RE = re.compile(
    r"^(?:arxiv:)?(?:\d{4}\.\d{4,5}|[a-z][a-z-]*(?:\.[a-z]{2})?/\d{7})(?:v\d+)?$",
    re.IGNORECASE,
)

# Accepted `sort_by` values (case and separators are ignored) mapped to the
# matching `arxiv.SortCriterion` member name.
_ARXIV_SORT_CRITERIA = {
    "relevance": "Relevance",
    "submitted": "SubmittedDate",
    "submitteddate": "SubmittedDate",
    "newest": "SubmittedDate",
    "updated": "LastUpdatedDate",
    "updateddate": "LastUpdatedDate",
    "lastupdated": "LastUpdatedDate",
    "lastupdateddate": "LastUpdatedDate",
}

# Upper bound on `max_results`.  The arXiv API is rate-limited and every
# result is rendered into the agent's context, so a whole result set is never
# fetched, however large a value the model passes.
_MAX_ARXIV_RESULTS = 50

_STRING_OUTPUT_NOTE = (
    " The output is Markdown text (a plain string, never a dict or a JSON object): print it "
    "and read the values from that text (`splitlines()`, `re.findall`) instead of indexing "
    "it like `output['field']`."
)

# Live endpoints.  Each tool takes an optional `base_url` (default `None` = live): in
# local mode the live URL is still built exactly as before (it is what the tools print as
# provenance) and only the transport is rewritten onto the local mock server, whose
# routes mirror the live ones under a per-service prefix (see `evidencequest.local`).
_SERPAPI_URL = "https://serpapi.com/search.json"
_SERPER_URL = "https://google.serper.dev/search"

# The benchmark is Brazilian Portuguese: search results and Wikipedia articles are taken
# from the Portuguese-language side of each service.
WIKIPEDIA_EDITION = "pt"  # pt.wikipedia.org
_SEARCH_HL = "pt"  # Google interface language (`hl`)

_LOCAL_ROUTES = (
    ("https://apisidra.ibge.gov.br/values", "/sidra/values"),
    ("https://servicodados.ibge.gov.br/api", "/ibge/api"),
    ("https://api.crossref.org/works", "/crossref/works"),
    (_SERPAPI_URL, "/serpapi/search.json"),
    (_SERPER_URL, "/serper/search"),
)


def _local_url(url: str, base_url: str | None) -> str:
    """Rewrite a live URL onto the local server at `base_url` (identity when `None`)."""
    if not base_url:
        return url
    base = base_url.rstrip("/")
    for live, route in _LOCAL_ROUTES:
        if url == live or url.startswith(live + "/") or url.startswith(live + "?"):
            return base + route + url[len(live) :]
    raise ValueError(f"No local route for {url!r}")


_SEARCH_ROUTING_NOTE = (
    " For bibliographic facts about a published work — DOI, author list and author count, "
    "publication year, journal, volume, first page or page range — call `crossref_search` "
    "instead (with the DOI, or with a `query` such as '<title> <first author>'): web "
    "snippets usually omit the page range and the full author list. Use this tool for "
    "news, institutions, legislation, local pages and general background."
)


def _no_search_results_message(
    query: str, *, filter_year: int | None = None, reason: str | None = None
) -> str:
    """Observation returned (never raised) when a web search yields nothing.

    Raising would abort the agent's whole code step; a plain string lets the
    model read it and move on.  Starts with "Nenhum resultado" so the local
    verifier still classifies it as a failed lookup.
    """
    year_note = f" com filtro de ano={filter_year}" if filter_year is not None else ""
    reason_note = f" (a busca falhou: {reason})" if reason else ""
    year_hint = ", remova o filtro de ano" if filter_year is not None else ""
    return (
        f"Nenhum resultado encontrado para '{query}'{year_note}{reason_note}. "
        f"Tente outra consulta de busca (mais curta, com outros termos ou sinônimos){year_hint} "
        "ou use outra ferramenta (por exemplo, wikipedia_search ou visit_webpage)."
    )


class RegionDuckDuckGoSearchTool(DuckDuckGoSearchTool):
    """DuckDuckGo search tool with a configurable region.

    Extends DuckDuckGoSearchTool to allow searching with a specific
    region code (default `"br-pt"`, Brazilian Portuguese), which biases
    search results toward content relevant to that region.  Output strings
    (header and error messages) are in Portuguese, like the benchmark.

    Args:
        region:      ddgs region code, country first (default `"br-pt"`).
        max_results: Maximum number of search results to return
                     (default `15`).  DuckDuckGo's free API caps around
                     ~20 per query.
        rate_limit:  Maximum queries per second (default `1.0`, i.e. one
                     query per second).
        **kwargs:    Forwarded to DuckDuckGoSearchTool.
    """

    name = "web_search"
    description = DuckDuckGoSearchTool.description + _SEARCH_ROUTING_NOTE

    def __init__(
        self,
        region: str = "br-pt",
        max_results: int = 15,
        rate_limit: float | None = 1.0,
        **kwargs,
    ):
        super().__init__(max_results=max_results, rate_limit=rate_limit, **kwargs)
        self.region = region

    def forward(self, query: str) -> str:
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        self._enforce_rate_limit()
        try:
            results = self.ddgs.text(query, region=self.region, max_results=self.max_results)
        except (RatelimitException, TimeoutException) as exc:
            # Transient backend failure: report it, but never crash the code step.
            return _no_search_results_message(query, reason=f"{type(exc).__name__}: {exc}")
        except DDGSException:
            # ddgs raises `DDGSException("No results found.")` when every backend
            # came back empty.
            return _no_search_results_message(query)
        if not results:
            return _no_search_results_message(query)
        postprocessed_results = [
            f"[{result['title']}]({result['href']})\n{result['body']}" for result in results
        ]
        header = "## Resultados da Pesquisa"
        return header + "\n\n" + "\n\n".join(postprocessed_results)


class RegionGoogleSearchTool(GoogleSearchTool):
    """Google search tool biased toward Brazil.

    Extends :class:`GoogleSearchTool` to bias results toward a specific
    country (`gl`, default Brazil) and (for the SerpAPI provider) Google
    domain (default `"google.com.br"`); the interface language (`hl`) is
    Portuguese, like the benchmark.  The stock
    smolagents tool hardcodes `google_domain="google.com"` and exposes no
    region control.

    Requires an API key in the environment: `SERPAPI_API_KEY` (provider
    `"serpapi"`) or `SERPER_API_KEY` (provider `"serper"`).

    Args:
        provider:      Search API backend. `"serpapi"` or `"serper"`
                       (default `"serpapi"`).
        region:        Country/geolocation code for the `gl` parameter
                       (default `"br"`).
        google_domain: Google domain for the SerpAPI provider (e.g.
                       `"google.com.br"`).  Ignored by `"serper"`.
        request_timeout: Seconds to wait for the search API before retrying
                         once and then returning an empty result
                         (default `30.0`).
        api_key:       Explicit API key (default: read from the environment).
        base_url:      Local-mode server URL (default `None` = live API).  With a
                       `base_url` no API key is required: the local server ignores it.
    """

    name = "web_search"
    description = GoogleSearchTool.description + _SEARCH_ROUTING_NOTE

    def __init__(
        self,
        provider: str = "serpapi",
        region: str = "br",
        google_domain: str = "google.com.br",
        request_timeout: float = 30.0,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        if api_key is None and base_url is None:
            super().__init__(provider=provider)
        else:
            # Same attributes as GoogleSearchTool.__init__, without its environment check.
            Tool.__init__(self)
            self.provider = provider
            self.organic_key = "organic_results" if provider == "serpapi" else "organic"
            env_name = "SERPAPI_API_KEY" if provider == "serpapi" else "SERPER_API_KEY"
            self.api_key = api_key or os.getenv(env_name) or "local"
        self.base_url = base_url
        self.region = region
        self.google_domain = google_domain
        self.request_timeout = request_timeout

    def _request_failed_message(self, query: str, filter_year: int | None, reason: str) -> str:
        """Build the empty-result message for a failed request."""
        return _no_search_results_message(query, filter_year=filter_year, reason=reason)

    def forward(self, query: str, filter_year: int | None = None) -> str:
        import requests

        if self.provider == "serpapi":
            params = {
                "q": query,
                "api_key": self.api_key,
                "engine": "google",
                "google_domain": self.google_domain,
                "gl": self.region,
                "hl": _SEARCH_HL,
            }
            base_url = _local_url(_SERPAPI_URL, self.base_url)
        else:
            params = {
                "q": query,
                "api_key": self.api_key,
                "gl": self.region,
                "hl": _SEARCH_HL,
            }
            base_url = _local_url(_SERPER_URL, self.base_url)
        if filter_year is not None:
            params["tbs"] = f"cdr:1,cd_min:01/01/{filter_year},cd_max:12/31/{filter_year}"

        # Timeout + one retry: a transient network failure must never hang the
        # harness.  HTTP errors (e.g. a bad API key) are permanent and still
        # raise, preserving the original behavior.
        results = None
        for attempt in range(2):
            try:
                response = requests.get(base_url, params=params, timeout=self.request_timeout)
            except requests.Timeout:
                if attempt == 0:
                    continue
                return self._request_failed_message(query, filter_year, "timeout")
            except requests.RequestException as exc:
                if attempt == 0:
                    continue
                return self._request_failed_message(
                    query, filter_year, f"{type(exc).__name__}: {exc}"
                )
            if response.status_code == 200:
                results = response.json()
                break
            raise ValueError(response.json())

        if results is None:
            return self._request_failed_message(query, filter_year, "unknown")

        header = "## Resultados da Pesquisa"

        if not results.get(self.organic_key):
            return _no_search_results_message(query, filter_year=filter_year)

        date_label = "Data de publicação: "
        source_label = "Fonte: "

        web_snippets = []
        for idx, page in enumerate(results[self.organic_key]):
            date_published = ""
            if "date" in page:
                date_published = "\n" + date_label + page["date"]

            source = ""
            if "source" in page:
                source = "\n" + source_label + page["source"]

            snippet = ""
            if "snippet" in page:
                snippet = "\n" + page["snippet"]

            redacted_version = (
                f"{idx}. [{page['title']}]({page['link']}){date_published}{source}\n{snippet}"
            )
            web_snippets.append(redacted_version)

        return header + "\n\n" + "\n\n".join(web_snippets)


class LocalVisitWebpageTool(VisitWebpageTool):
    """`visit_webpage` served by the local snapshot server instead of the open web.

    Same name, inputs, description, output format and error messages as
    smolagents' :class:`VisitWebpageTool`; the page markdown comes from the server's
    `/web/fetch` route (rendered once, with the pinned `markdownify`, when the snapshot
    was built).  A page that is not in the snapshot answers like a live 404.

    Args:
        base_url:          Local server URL, e.g. `http://127.0.0.1:8765`.
        max_output_length: Same truncation as the live tool.
    """

    def __init__(self, base_url: str, max_output_length: int = 40000):
        super().__init__(max_output_length=max_output_length)
        self.base_url = base_url

    def forward(self, url: str) -> str:
        import requests
        from requests.exceptions import RequestException

        try:
            # Reject malformed URLs with exactly the live tool's error (no request made).
            requests.Request("GET", url).prepare()
            response = requests.get(
                f"{self.base_url.rstrip('/')}/web/fetch", params={"url": url}, timeout=20
            )
            if response.status_code != 200:
                status = response.status_code
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
                if not isinstance(payload, dict):
                    payload = {}
                if "unexpected_error" in payload:
                    # The live tool could not convert this page to markdown.
                    return f"An unexpected error occurred: {payload['unexpected_error']}"
                reason = payload.get("reason") or response.reason
                kind = "Client" if 400 <= status < 500 else "Server"
                # Same text as `requests.Response.raise_for_status()` on the live URL.
                return f"Error fetching the webpage: {status} {kind} Error: {reason} for url: {url}"
            markdown_content = re.sub(r"\n{3,}", "\n\n", response.text.strip())
            return self._truncate_content(markdown_content, self.max_output_length)
        except requests.exceptions.Timeout:
            return "The request timed out. Please try again later or check the URL."
        except RequestException as e:
            return f"Error fetching the webpage: {str(e)}"
        except Exception as e:
            return f"An unexpected error occurred: {str(e)}"


class RegionWikipediaSearchTool(WikipediaSearchTool):
    """Wikipedia search tool with automatic title resolution.

    Extends :class:`WikipediaSearchTool` in three ways:

    1. The tool description tells the agent that `query` is matched against
       Wikipedia article *titles* (not free text), so a short, title-like
       query (e.g. `"Ayrton Senna"`) works best.
    2. When the exact title does not exist, the tool runs a Wikipedia
       opensearch and, failing that, a full-text search, and **automatically
       fetches the closest matching article** instead of dead-ending with
       "No Wikipedia page found".  Only when no candidate exists at all does
       it return the (suggestion-bearing) not-found message.
    3. The article text returned is capped at `max_chars` characters so a
       single large page cannot blow up the agent's context window.

    Args:
        user_agent:     Custom user-agent string (required by Wikipedia's API
                        policy).
        content_type:   `"summary"` or `"text"` (default `"text"`).
        extract_format: `"WIKI"` or `"HTML"` (default `"WIKI"`).
        max_chars:      Maximum number of characters of article text to return
                        (default `50000`; `0` or `None` disables the cap).
        base_url:       Local-mode server URL (default `None` = live Wikipedia).
    """

    name = "wikipedia_search"
    description = (
        "Fetches a Wikipedia article by title and returns its text (or summary) together "
        "with its URL. The query is matched against article titles, so pass a short, "
        "title-like phrase (e.g. 'Ayrton Senna' or 'Great Pyramid of Giza'), not a sentence "
        "or a question. If the exact title is not found, the closest matching article is "
        "fetched automatically, so partial or slightly misspelled titles still work."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": (
                "The Wikipedia article title to fetch. Use a short, title-like phrase; if "
                "the exact title is not found, the closest matching article is fetched "
                "automatically."
            ),
        }
    }

    def __init__(
        self,
        user_agent: str = "Smolagents (myemail@example.com)",
        content_type: str = "text",
        extract_format: str = "WIKI",
        max_chars: int | None = 50000,
        base_url: str | None = None,
    ):
        super().__init__(
            user_agent=user_agent,
            language=WIKIPEDIA_EDITION,
            content_type=content_type,
            extract_format=extract_format,
        )
        self.max_chars = max_chars
        self.base_url = base_url
        if base_url:
            # wikipedia-api (pinned 0.15.0) has no endpoint option; its HTTP client builds
            # the URL in `_build_url`, which a subclass can point at the local server.
            self.wiki = _local_wikipedia(base_url, self.user_agent, self.extract_format)

    def forward(self, query: str) -> str:
        try:
            page, requested = self._resolve_page(query)

            if page is None:
                return self._no_page_found(query)

            title = page.title
            url = page.fullurl

            if self.content_type == "summary":
                text = page.summary
            elif self.content_type == "text":
                text = page.text
            else:
                return "⚠️ Invalid `content_type`. Use either 'summary' or 'text'."

            text = self._cap_text(text)

            resolved_note = ""
            if self._norm_title(title) != self._norm_title(requested):
                resolved_note = f"*(título exato: «{title}»)*\n\n"

            return (
                f"✅ **Wikipedia Page:** {title}\n\n{resolved_note}"
                f"**Content:** {text}\n\n🔗 **Read more:** {url}"
            )

        except Exception as e:
            return f"Error fetching Wikipedia summary: {str(e)}"

    def _resolve_page(self, query: str):
        """Return `(page, requested_title)`, resolving the closest title on a miss.

        Tries the exact title first; on a miss it falls back to Wikipedia's
        opensearch suggestions and then to a full-text search, returning the
        first candidate that exists.  Near-miss titles (e.g. "Capão Alto (Santa
        Catarina)") and queries padded with extra words (e.g. "cidade de
        Uruçuí") therefore resolve in a single call instead of costing the
        agent another step.
        """
        page = self.wiki.page(query)
        if page.exists():
            return page, query
        candidates = self._suggest_titles(query, limit=5) + self._search_titles(query, limit=5)
        for title in candidates:
            candidate = self.wiki.page(title)
            if candidate.exists():
                return candidate, query
        return None, query

    def _cap_text(self, text: str) -> str:
        """Cap the article text at `self.max_chars` characters (when set)."""
        if not self.max_chars or not isinstance(text, str) or len(text) <= self.max_chars:
            return text
        marker = "\n\n[… artigo truncado para caber na janela de contexto]"
        return text[: self.max_chars].rstrip() + marker

    @staticmethod
    def _norm_title(text: str) -> str:
        """Normalize a title for equality comparison (case/accents/whitespace)."""
        decomposed = unicodedata.normalize("NFKD", str(text))
        ascii_ish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        return re.sub(r"[^a-z0-9]+", " ", ascii_ish.lower()).strip()

    def _api_get(self, params: dict):
        """GET the Portuguese Wikipedia's MediaWiki API with the tool's User-Agent."""
        import requests

        endpoint = (
            f"{self.base_url.rstrip('/')}/wikipedia/{WIKIPEDIA_EDITION}/w/api.php"
            if self.base_url
            else f"https://{WIKIPEDIA_EDITION}.wikipedia.org/w/api.php"
        )
        response = requests.get(
            endpoint,
            params=params,
            timeout=10,
            headers={"User-Agent": self.user_agent},
        )
        response.raise_for_status()
        return response.json()

    def _suggest_titles(self, query: str, limit: int = 8) -> list[str]:
        """Return up to `limit` closest Wikipedia article titles for `query`.

        Uses the MediaWiki opensearch API, which performs a fuzzy *title*
        search, so descriptive queries such as "Ayrton Senna Birthday" still
        surface the exact title "Ayrton Senna".
        """
        params = {
            "action": "opensearch",
            "search": query,
            "limit": limit,
            "namespace": 0,
            "format": "json",
        }
        try:
            data = self._api_get(params)
        except Exception:
            return []
        # MediaWiki opensearch returns [query, [titles], [descriptions], [urls]].
        if not isinstance(data, list) or len(data) < 2 or not isinstance(data[1], list):
            return []
        return [title for title in data[1] if title]

    def _search_titles(self, query: str, limit: int = 5) -> list[str]:
        """Return up to `limit` article titles ranking best for `query` (full-text)."""
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "srnamespace": 0,
            "format": "json",
        }
        try:
            data = self._api_get(params)
        except Exception:
            return []
        hits = ((data or {}).get("query") or {}).get("search") or []
        return [hit["title"] for hit in hits if isinstance(hit, dict) and hit.get("title")]

    def _no_page_found(self, query: str) -> str:
        """Build the not-found message, with title suggestions when available."""
        suggestions = self._suggest_titles(query)
        if suggestions:
            joined = ", ".join(repr(title) for title in suggestions)
            return (
                f"Nenhuma página da Wikipédia encontrada para '{query}'. "
                f"Tente um destes títulos exatos: {joined}."
            )
        return (
            f"Nenhuma página da Wikipédia encontrada para '{query}'. "
            "Use um título de artigo exato e curto (ex.: 'Ayrton Senna'), não uma frase."
        )


def _local_wikipedia(base_url: str, user_agent: str, extract_format):
    """A `wikipediaapi.Wikipedia` whose MediaWiki API URL points at the local server."""
    import wikipediaapi

    class _LocalWikipedia(wikipediaapi.Wikipedia):
        def _build_url(self, language: str) -> str:  # noqa: D401 - library hook
            return f"{base_url.rstrip('/')}/wikipedia/{language}/w/api.php"

    return _LocalWikipedia(
        user_agent=user_agent, language=WIKIPEDIA_EDITION, extract_format=extract_format
    )


def _collapse_whitespace(text: str) -> str:
    """Collapse every run of whitespace in `text` into a single space."""
    return re.sub(r"\s+", " ", str(text)).strip()


def _format_date(value: datetime | None) -> str:
    """Format an arXiv timestamp as `YYYY-MM-DD` (empty string when absent)."""
    return value.strftime("%Y-%m-%d") if isinstance(value, datetime) else ""


class ArxivSearchTool(Tool):
    """arXiv search tool returning paper metadata and abstracts.

    Wraps the `arxiv` package (https://pypi.org/project/arxiv/), i.e. the
    public arXiv API.  Each matching paper is rendered as a markdown block
    with its title, authors, publication date, arXiv ID, categories, journal
    reference / DOI (when the paper has them) and a truncated abstract, so
    the agent can read the facts it needs without visiting the paper page.

    The `query` input takes either a free-text or fielded arXiv query
    (`ti:`, `au:`, `abs:`, `cat:`, combined with `AND`/`OR`/`ANDNOT`), or a
    single arXiv ID (e.g. `1605.08386v1`, `arXiv:1605.08386`,
    `math.CO/0211159`), in which case that exact paper is fetched.

    arXiv's terms of use ask for no more than one request every three
    seconds.  One `arxiv.Client` is reused across calls so the package's
    built-in rate limiting applies to the whole run.

    Args:
        max_results:        Number of papers returned when the agent does not
                            ask for a specific amount (default `5`).
        abstract_max_chars: Maximum number of characters of each abstract to
                            include (default `1200`).  Abstracts are a full
                            paragraph, so they are capped to keep the
                            agent's context small.
        base_url:           Local-mode server URL (default `None` = live arXiv).
    """

    name = "arxiv_search"
    description = (
        "Searches arXiv, the open-access preprint server for physics, mathematics, computer "
        "science, quantitative biology/finance/statistics and economics, and returns each "
        "matching paper's title, authors, publication date, arXiv ID, categories and abstract. "
        "Use it to find research papers, or to check a paper's title, authors, publication "
        "date, abstract or journal reference. The `query` accepts the arXiv field syntax, "
        "plain keywords, or a single arXiv ID (e.g. '1605.08386v1') to fetch that exact paper. "
        "Prefer the field syntax: plain keywords are ranked poorly by the arXiv API, so search "
        "a known title as 'ti:\"Attention Is All You Need\"' and other topics as "
        "'all:\"Markov bases\"' or 'au:del_maestro AND cat:cs.LG'."
    ) + _STRING_OUTPUT_NOTE
    inputs = {
        "query": {
            "type": "string",
            "description": (
                "The arXiv query: an arXiv field query (ti:/au:/abs:/cat:, e.g. "
                "'ti:\"Attention Is All You Need\"'), keywords, or a single arXiv ID to fetch "
                "that exact paper."
            ),
        },
        "max_results": {
            "type": "integer",
            "description": (
                "How many papers to return. Optional; when omitted, the tool's own default is used."
            ),
            "nullable": True,
        },
        "sort_by": {
            "type": "string",
            "description": (
                "Result ordering. Optional: 'relevance' (default), 'submitted_date' (newest "
                "papers first) or 'last_updated_date'."
            ),
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(
        self,
        max_results: int = 5,
        abstract_max_chars: int = 1200,
        base_url: str | None = None,
    ):
        super().__init__()
        import arxiv

        self.max_results = max_results
        self.abstract_max_chars = abstract_max_chars
        self.base_url = base_url
        # One client for the whole run: it keeps the HTTP connection pool
        # alive and makes arXiv's rate limit apply across successive searches
        # rather than per call.
        if base_url:
            # The local server has no rate limit; the pause would only slow runs down.
            self.client = arxiv.Client(delay_seconds=0.0)
            self.client.query_url_format = f"{base_url.rstrip('/')}/arxiv/api/query?{{}}"
        else:
            self.client = arxiv.Client()

    def forward(
        self,
        query: str,
        max_results: int | None = None,
        sort_by: str | None = None,
    ) -> str:
        import arxiv

        query = (query or "").strip()
        if not query:
            # An empty arXiv query is not "no results": the API answers it
            # with the whole database, so it must be rejected explicitly.
            return self._empty_query_message()

        limit = self._resolve_max_results(max_results)
        criterion = self._sort_criterion(sort_by)

        try:
            if _ARXIV_ID_RE.match(query):
                # An arXiv ID is an exact-paper lookup, not a text search.
                paper_id = re.sub(r"^arxiv:", "", query, flags=re.IGNORECASE)
                search = arxiv.Search(id_list=[paper_id], max_results=limit, sort_by=criterion)
            else:
                search = arxiv.Search(query=query, max_results=limit, sort_by=criterion)
            results = list(self.client.results(search))
        except Exception as exc:
            # ArxivError (raised once the client's retries are exhausted),
            # connection errors, malformed feeds, ...
            return self._failed_message(query, f"{type(exc).__name__}: {exc}")

        if not results:
            return self._no_results_message(query)

        blocks = [self._format_result(index, result) for index, result in enumerate(results, 1)]
        header = "## Resultados da busca no arXiv"
        return header + "\n\n" + "\n\n".join(blocks)

    def _resolve_max_results(self, max_results: int | None) -> int:
        """Clamp the requested result count into `[1, _MAX_ARXIV_RESULTS]`.

        The arguments are written by the model, so a non-numeric value falls
        back to the tool's configured default instead of failing the step.
        """
        try:
            requested = int(max_results)
        except (TypeError, ValueError):
            requested = self.max_results
        return max(1, min(requested, _MAX_ARXIV_RESULTS))

    @staticmethod
    def _sort_criterion(sort_by: str | None):
        """Map the `sort_by` input to an `arxiv.SortCriterion` member.

        Unknown values fall back to relevance, the API's own default.
        """
        import arxiv

        key = re.sub(r"[^a-z]", "", (sort_by or "").lower())
        return getattr(arxiv.SortCriterion, _ARXIV_SORT_CRITERIA.get(key, "Relevance"))

    def _format_result(self, index: int, result) -> str:
        """Render a single arXiv result as a compact markdown block."""
        # The API reports entry ids over http; prefer the canonical https URL.
        url = result.entry_id.replace("http://", "https://", 1)
        lines = [f"{index}. [{_collapse_whitespace(result.title)}]({url})"]

        authors = [author.name for author in result.authors]
        if authors:
            shown = authors[:8]
            suffix = ", et al." if len(authors) > len(shown) else ""
            lines.append(f"   Authors: {', '.join(shown)}{suffix}")

        published = _format_date(result.published)
        if published:
            lines.append(f"   Published: {published}")

        entry = f"   arXiv ID: {result.get_short_id()}"
        if result.primary_category:
            entry += f" ({result.primary_category})"
        lines.append(entry)

        categories = ", ".join(result.categories)
        if categories and categories != result.primary_category:
            lines.append(f"   Categories: {categories}")

        if result.journal_ref:
            lines.append(f"   Journal ref: {_collapse_whitespace(result.journal_ref)}")
        if result.doi:
            doi = str(result.doi).strip()
            if not doi.startswith("http"):
                doi = f"https://doi.org/{doi}"
            lines.append(f"   DOI: {doi}")
        if result.comment:
            lines.append(f"   Comment: {_collapse_whitespace(result.comment)}")
        if result.pdf_url:
            lines.append(f"   PDF: {result.pdf_url}")

        lines.append(f"   Abstract: {self._truncate_abstract(result.summary)}")
        return "\n".join(lines)

    def _truncate_abstract(self, summary: str) -> str:
        """Collapse an abstract onto one line and cap its length."""
        text = _collapse_whitespace(summary)
        if len(text) <= self.abstract_max_chars:
            return text
        return text[: self.abstract_max_chars].rstrip() + " […]"

    def _empty_query_message(self) -> str:
        """Build the message for a missing query."""
        return (
            "Nenhuma consulta informada. Passe uma consulta ao arXiv: palavras-chave, uma "
            "consulta com campos (ti:/au:/abs:/cat:) ou um ID de arXiv (ex.: "
            "'1605.08386v1')."
        )

    def _no_results_message(self, query: str) -> str:
        """Build the empty-result message."""
        return (
            f"Nenhum artigo do arXiv encontrado para '{query}'. Use uma consulta menos "
            "restritiva/mais curta, ou um ID de arXiv (ex.: '1605.08386v1')."
        )

    def _failed_message(self, query: str, reason: str) -> str:
        """Build the message for a failed request."""
        return (
            f"Nenhum resultado do arXiv para '{query}' (a busca falhou: {reason}). Tente "
            "novamente ou use web_search."
        )


# IBGE — SIDRA / Agregados API
_IBGE_API = "https://servicodados.ibge.gov.br/api/v3/agregados"
_IBGE_LOCALIDADES = "https://servicodados.ibge.gov.br/api/v1/localidades"

# indicator -> {agregado, variavel, anos: (min, max), nome}.  `populacao` is special:
# the 2022 census (agregado 4714) and the historical censuses (agregado 200)
# live in different tables, so its year selects the table (see `_ibge_resolve`).
_IBGE_INDICADORES: dict[str, dict] = {
    "populacao": {
        "agregado": 4714,
        "variavel": 93,
        "anos": (1970, 2022),
        "nome": "População residente",
    },
    "populacao_estimada": {
        "agregado": 6579,
        "variavel": 9324,
        "anos": (2001, 2026),
        "nome": "População residente estimada",
    },
    "area": {
        "agregado": 4714,
        "variavel": 6318,
        "anos": (2022, 2022),
        "nome": "Área da unidade territorial",
    },
    "densidade": {
        "agregado": 4714,
        "variavel": 614,
        "anos": (2022, 2022),
        "nome": "Densidade demográfica",
    },
    "pib": {
        "agregado": 5938,
        "variavel": 37,
        "anos": (2002, 2023),
        "nome": "Produto Interno Bruto a preços correntes",
    },
    "vab_total": {
        "agregado": 5938,
        "variavel": 498,
        "anos": (2002, 2023),
        "nome": "Valor adicionado bruto total",
    },
    "vab_agropecuaria": {
        "agregado": 5938,
        "variavel": 513,
        "anos": (2002, 2023),
        "nome": "Valor adicionado bruto da agropecuária",
    },
    "vab_industria": {
        "agregado": 5938,
        "variavel": 517,
        "anos": (2002, 2023),
        "nome": "Valor adicionado bruto da indústria",
    },
    "vab_servicos": {
        "agregado": 5938,
        "variavel": 6575,
        "anos": (2002, 2023),
        "nome": "Valor adicionado bruto dos serviços",
    },
    "vab_administracao": {
        "agregado": 5938,
        "variavel": 525,
        "anos": (2002, 2023),
        "nome": "Valor adicionado bruto da administração pública",
    },
    "impostos": {
        "agregado": 5938,
        "variavel": 543,
        "anos": (2002, 2023),
        "nome": "Impostos, líquidos de subsídios, sobre produtos",
    },
}

# Upper bound on how many municipalities a state ranking prints.
_MAX_IBGE_RANKING = 200


def _strip_accents(text: str) -> str:
    """Return `text` without combining diacritics (for name matching)."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _ibge_key(text: str) -> str:
    """Normalize an indicator name into a lookup key ('População' -> 'populacao')."""
    return re.sub(r"[^a-z0-9]+", "_", _strip_accents(text).lower()).strip("_")


def _norm_name(text: str) -> str:
    """Normalize a place name for accent/case-insensitive matching."""
    return re.sub(r"[^a-z0-9]+", " ", _strip_accents(text).lower()).strip()


def _coerce_int(value) -> int | None:
    """Best-effort integer coercion; returns None when impossible."""
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _clamp(value: int, low: int, high: int) -> int:
    """Clamp `value` into the inclusive range `[low, high]`."""
    return max(low, min(value, high))


def _ibge_value_to_float(raw) -> float | None:
    """Parse an IBGE value string into a float (handles '.'/',' separators)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"-", "--", "...", "..", "X"}:
        return None
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _ibge_resolve(indicador: str, ano: int):
    """Map an indicator + year to `(agregado, variavel)`, or `(None, reason)`."""
    key = _ibge_key(indicador)
    spec = _IBGE_INDICADORES.get(key)
    if spec is None:
        return None, "unknown"
    low, high = spec["anos"]
    if not (low <= ano <= high):
        return None, "out_of_range"
    if key == "populacao" and ano != 2022:
        # 1970-2010 censuses: agregado 200, variable 93.
        return (200, 93), None
    return (spec["agregado"], spec["variavel"]), None


_IBGE_CONNECT_TIMEOUT = 5.0
_IBGE_RETRY_DELAY = 3.0
_IBGE_DOWN_COOLDOWN = 60.0
_IBGE_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

# SIDRA serves the same tables as the agregados API (`t/<agregado>`) from a different host.
_SIDRA_API = "https://apisidra.ibge.gov.br/values"
_SIDRA_MUNICIPIOS_URL = f"{_SIDRA_API}/t/4714/n6/all/v/93/p/2022"
_IBGE_SOURCES = ("sidra", "servicodados")

# IBGE state code -> (sigla, name). Static: the 27 UFs do not change.
_IBGE_UFS: dict[str, tuple[str, str]] = {
    "11": ("RO", "Rondônia"),
    "12": ("AC", "Acre"),
    "13": ("AM", "Amazonas"),
    "14": ("RR", "Roraima"),
    "15": ("PA", "Pará"),
    "16": ("AP", "Amapá"),
    "17": ("TO", "Tocantins"),
    "21": ("MA", "Maranhão"),
    "22": ("PI", "Piauí"),
    "23": ("CE", "Ceará"),
    "24": ("RN", "Rio Grande do Norte"),
    "25": ("PB", "Paraíba"),
    "26": ("PE", "Pernambuco"),
    "27": ("AL", "Alagoas"),
    "28": ("SE", "Sergipe"),
    "29": ("BA", "Bahia"),
    "31": ("MG", "Minas Gerais"),
    "32": ("ES", "Espírito Santo"),
    "33": ("RJ", "Rio de Janeiro"),
    "35": ("SP", "São Paulo"),
    "41": ("PR", "Paraná"),
    "42": ("SC", "Santa Catarina"),
    "43": ("RS", "Rio Grande do Sul"),
    "50": ("MS", "Mato Grosso do Sul"),
    "51": ("MT", "Mato Grosso"),
    "52": ("GO", "Goiás"),
    "53": ("DF", "Distrito Federal"),
}

_SIDRA_MUNICIPIOS_SELECTOR = re.compile(r"^N6\[(\d+(?:,\d+)*)\]$")
_SIDRA_STATE_SELECTOR = re.compile(r"^N6\[N3\[(\d+)\]\]$")


class IbgeUnavailableError(RuntimeError):
    """The IBGE API could not be reached (connection failed or timed out)."""


class _SourceUnsupported(Exception):
    """A source cannot express this query; try the next one."""


class _IbgePayload(list):
    """Agregados-shaped payload that remembers the URL it was fetched from."""

    source_url: str | None = None


def _ibge_source_failed(exc: Exception) -> bool:
    """True when `exc` means the source is down (so the next one should be tried)."""
    if isinstance(exc, IbgeUnavailableError):
        return True
    response = getattr(exc, "response", None)
    return response is not None and response.status_code in _IBGE_RETRY_STATUS


def _sidra_to_agregados(data) -> list[dict]:
    """Reshape a SIDRA `/values` answer (header row + flat rows) like an agregados payload."""
    variables: dict[str, dict] = {}
    for row in (data or [])[1:]:
        variable = variables.setdefault(
            str(row.get("D2C") or ""),
            {
                "id": row.get("D2C"),
                "variavel": row.get("D2N"),
                "unidade": row.get("MN"),
                "series": {},
            },
        )
        code = str(row.get("D1C") or "")
        # SIDRA labels single localities "Name (UF)" but lists "Name - UF"; use the latter.
        name = re.sub(r"\s+\((\w{2})\)$", r" - \1", row.get("D1N") or "")
        entry = variable["series"].setdefault(
            code, {"localidade": {"id": code, "nome": name}, "serie": {}}
        )
        entry["serie"][str(row.get("D3C") or "")] = row.get("V")
    return [
        {
            "id": v["id"],
            "variavel": v["variavel"],
            "unidade": v["unidade"],
            "resultados": [{"series": list(v["series"].values())}],
        }
        for v in variables.values()
    ]


def _ibge_error_text(exc: Exception, what: str) -> str:
    """Tool-facing failure message; tells the agent not to hammer a dead API."""
    if isinstance(exc, IbgeUnavailableError):
        return (
            f"{what}: a API do IBGE está inacessível no momento (sem resposta, mesmo após "
            "nova tentativa). Não repita esta chamada; obtenha o dado por outra fonte."
        )
    return f"{what} falhou ({type(exc).__name__}: {str(exc)[:200]})."


class _IbgeClient:
    """HTTP client for IBGE data, with SIDRA first and the agregados API as fallback.

    Both serve the same tables. A source that is down (connect error/timeout, read
    timeout, 429/5xx after one retry) is skipped for `down_cooldown` seconds, and the
    next source in `sources` answers instead; only when all are down does the caller
    get `IbgeUnavailableError`. The (large, static) municipality list is cached once
    per process. A transient failure is retried once after `retry_delay` seconds.

    Args:
        timeout:         Read timeout (seconds) per request.
        connect_timeout: Connect timeout (seconds); short, since a reachable
                         server accepts the connection in well under a second.
        retry_delay:     Pause before the single retry.
        down_cooldown:   How long an unreachable host is not contacted again.
        sources:         Source order, any of `"sidra"`, `"servicodados"`.
        base_url:        Local-mode server URL (default `None` = live IBGE APIs).  Request
                         URLs are rewritten onto it; provenance URLs stay the live ones.
    """

    def __init__(
        self,
        timeout: float = 30.0,
        connect_timeout: float = _IBGE_CONNECT_TIMEOUT,
        retry_delay: float = _IBGE_RETRY_DELAY,
        down_cooldown: float = _IBGE_DOWN_COOLDOWN,
        sources: tuple[str, ...] = _IBGE_SOURCES,
        base_url: str | None = None,
    ):
        if not sources or set(sources) - set(_IBGE_SOURCES):
            raise ValueError(f"sources must be a non-empty subset of {_IBGE_SOURCES}")
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.retry_delay = retry_delay
        self.down_cooldown = down_cooldown
        self.sources = tuple(sources)
        self.base_url = base_url
        self._down_until: dict[str, float] = {}
        self._municipios: list[dict] | None = None
        self._estados: dict[str, dict] | None = None
        self._lock = threading.Lock()
        self._session = None

    def _get_json(self, url: str, params: dict | None = None):
        import urllib.parse

        import requests

        url = _local_url(url, self.base_url)
        host = urllib.parse.urlsplit(url).netloc
        with self._lock:
            if self._session is None:
                session = requests.Session()
                session.headers.update({"User-Agent": "EvidenceQuest/1.0 (IBGE tool)"})
                self._session = session
            session = self._session
            down = self._down_until.get(host, 0.0) > time.monotonic()
        if down:
            raise IbgeUnavailableError(f"{host} marked unreachable; not retrying yet")

        last_exc: requests.RequestException | None = None
        for attempt in range(2):
            try:
                response = session.get(
                    url, params=params, timeout=(self.connect_timeout, self.timeout)
                )
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.json()
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code not in _IBGE_RETRY_STATUS:
                    raise
                last_exc = exc
            if attempt == 0:
                time.sleep(self.retry_delay)

        if isinstance(last_exc, (requests.ConnectionError, requests.Timeout)):
            with self._lock:
                self._down_until[host] = time.monotonic() + self.down_cooldown
            raise IbgeUnavailableError(f"{host} unreachable") from last_exc
        raise last_exc

    def _from_sources(self, handlers: dict):
        """Run `handlers[source]` in `self.sources` order until one is not down."""
        last_down: Exception | None = None
        for source in self.sources:
            try:
                return handlers[source]()
            except _SourceUnsupported:
                continue
            except Exception as exc:  # noqa: BLE001
                if not _ibge_source_failed(exc):
                    raise
                last_down = exc
        if isinstance(last_down, IbgeUnavailableError):
            raise last_down
        raise IbgeUnavailableError(f"all IBGE sources failed: {last_down}") from last_down

    def municipios(self) -> list[dict]:
        """All Brazilian municipalities as `{id, nome, uf, uf_id, uf_nome}` rows."""
        with self._lock:
            if self._municipios is not None:
                return self._municipios
        rows = self._from_sources(
            {"sidra": self._municipios_sidra, "servicodados": self._municipios_servicodados}
        )
        with self._lock:
            if self._municipios is None:
                self._municipios = rows
            return self._municipios

    def _municipios_sidra(self) -> list[dict]:
        data = self._get_json(_SIDRA_MUNICIPIOS_URL) or []
        rows = []
        for item in data[1:]:
            code = str(item.get("D1C") or "")
            match = re.match(r"^(.*\S)\s+-\s+([A-Z]{2})$", item.get("D1N") or "")
            if not code or not match:
                continue
            rows.append(
                {
                    "id": code,
                    "nome": match.group(1),
                    "uf": match.group(2),
                    "uf_id": code[:2],
                    "uf_nome": _IBGE_UFS.get(code[:2], ("", ""))[1],
                }
            )
        if not rows:
            raise IbgeUnavailableError("SIDRA returned no municipalities")
        return rows

    def _municipios_servicodados(self) -> list[dict]:
        data = self._get_json(f"{_IBGE_LOCALIDADES}/municipios", {"view": "nivelado"}) or []
        rows = []
        for item in data:
            rows.append(
                {
                    "id": str(item.get("municipio-id") or ""),
                    "nome": item.get("municipio-nome") or "",
                    "uf": (item.get("UF-sigla") or "").upper(),
                    "uf_id": str(item.get("UF-id") or ""),
                    "uf_nome": item.get("UF-nome") or "",
                }
            )
        return rows

    def estados(self) -> dict[str, dict]:
        """States keyed by 2-letter code: `{sigla: {id, sigla, nome}}`."""
        with self._lock:
            if self._estados is None:
                self._estados = {
                    sigla: {"id": code, "sigla": sigla, "nome": nome}
                    for code, (sigla, nome) in _IBGE_UFS.items()
                }
            return self._estados

    def resolve_uf(self, uf) -> dict | None:
        """Resolve a state from a 2-letter code or a (partial) name."""
        if not uf:
            return None
        estados = self.estados()
        code = str(uf).strip().upper()
        if code in estados:
            return estados[code]
        wanted = _norm_name(uf)
        for info in estados.values():
            if _norm_name(info["nome"]) == wanted:
                return info
        for info in estados.values():
            if wanted and wanted in _norm_name(info["nome"]):
                return info
        return None

    def resolve_municipio(self, nome: str, uf=None, limit: int = 8) -> list[dict]:
        """Return the municipalities whose name best matches `nome`.

        Ranking: exact match > prefix match > substring match.  When `uf` is
        given the search is restricted to that state.
        """
        query = _norm_name(nome)
        uf_info = self.resolve_uf(uf) if uf else None
        uf_code = uf_info["sigla"] if uf_info else (str(uf).strip().upper() if uf else None)

        scored: list[tuple[int, dict]] = []
        for municipio in self.municipios():
            if uf_code and municipio["uf"] != uf_code:
                continue
            name = _norm_name(municipio["nome"])
            if name == query:
                score = 3
            elif query and (name.startswith(query) or query.startswith(name)):
                score = 2
            elif query and query in name:
                score = 1
            else:
                continue
            scored.append((score, municipio))
        scored.sort(key=lambda item: (-item[0], item[1]["nome"]))
        return [municipio for _, municipio in scored[:limit]]

    def fetch_agregado(self, agregado: int, variavel: int, ano: int, localidades: str):
        """Fetch one agregado/variable/period for an agregados-style `localidades` selector.

        Always returns an agregados-shaped payload; `.source_url` names the URL that answered.
        """
        return self._from_sources(
            {
                "sidra": lambda: self._fetch_sidra(agregado, variavel, ano, localidades),
                "servicodados": lambda: self._fetch_servicodados(
                    agregado, variavel, ano, localidades
                ),
            }
        )

    def _fetch_servicodados(self, agregado, variavel, ano, localidades) -> _IbgePayload:
        url = f"{_IBGE_API}/{agregado}/periodos/{ano}/variaveis/{variavel}"
        payload = _IbgePayload(self._get_json(url, {"localidades": localidades}) or [])
        payload.source_url = _ibge_source_url(agregado, variavel, ano, localidades)
        return payload

    def _fetch_sidra(self, agregado, variavel, ano, localidades) -> _IbgePayload:
        if (match := _SIDRA_MUNICIPIOS_SELECTOR.match(localidades)) is not None:
            territory = f"n6/{match.group(1)}"
        elif (match := _SIDRA_STATE_SELECTOR.match(localidades)) is not None:
            territory = f"n6/in%20n3%20{match.group(1)}"
        else:
            raise _SourceUnsupported(localidades)
        url = f"{_SIDRA_API}/t/{agregado}/{territory}/v/{variavel}/p/{ano}"
        try:
            data = self._get_json(url)
        except Exception as exc:  # noqa: BLE001
            # SIDRA answers 400 for an unknown territory/period; the agregados API says "no data".
            response = getattr(exc, "response", None)
            if response is None or response.status_code != 400:
                raise
            data = None
        payload = _IbgePayload(_sidra_to_agregados(data))
        payload.source_url = url
        return payload


# One shared client per process: the municipality list is fetched at most once.
_IBGE_CLIENT = _IbgeClient()
# Local mode: one shared client per server URL, for the same reason.
_LOCAL_IBGE_CLIENTS: dict[str, _IbgeClient] = {}
_LOCAL_IBGE_LOCK = threading.Lock()


def _ibge_client_for(base_url: str | None) -> _IbgeClient:
    """The process-wide IBGE client for live mode, or for the local server at `base_url`."""
    if not base_url:
        return _IBGE_CLIENT
    with _LOCAL_IBGE_LOCK:
        client = _LOCAL_IBGE_CLIENTS.get(base_url)
        if client is None:
            # The local server is never "down"; no retry pause is needed either.
            client = _IbgeClient(base_url=base_url, retry_delay=0.0)
            _LOCAL_IBGE_CLIENTS[base_url] = client
        return client


def _ibge_parse_series(payload) -> list[dict]:
    """Flatten an agregados payload into `{localidade, valor, unidade, ...}` rows."""
    rows: list[dict] = []
    for variable in payload or []:
        nome_variavel = variable.get("variavel") or ""
        unidade = variable.get("unidade") or ""
        for resultado in variable.get("resultados") or []:
            for serie in resultado.get("series") or []:
                localidade = serie.get("localidade") or {}
                valores = serie.get("serie") or {}
                for periodo, valor in valores.items():
                    rows.append(
                        {
                            "localidade": localidade.get("nome") or "",
                            "localidade_id": str(localidade.get("id") or ""),
                            "variavel": nome_variavel,
                            "unidade": unidade,
                            "periodo": str(periodo),
                            "valor": valor,
                        }
                    )
    return rows


def _ibge_source_url(agregado: int, variavel: int, ano: int, localidades: str) -> str:
    """Canonical URL of the IBGE query (used as provenance in the tool output)."""
    return f"{_IBGE_API}/{agregado}/periodos/{ano}/variaveis/{variavel}?localidades={localidades}"


class IbgeMunicipiosTool(Tool):
    """Resolve a Brazilian municipality name to its official IBGE code.

    The 7-digit IBGE code is what every agregados query keys on, but it is not
    something a model can recall reliably.  This tool maps a name (accent- and
    case-insensitive, partial names allowed) to candidate municipalities, each
    with its home state — which is also how a name shared by several states is
    disambiguated.

    Args:
        timeout:  HTTP timeout (seconds) for the IBGE API.
        client:   Optional shared :class:`_IbgeClient` (mainly for tests).
        base_url: Local-mode server URL (default `None` = live IBGE APIs).
    """

    name = "ibge_municipios"
    description = (
        "Resolves a Brazilian municipality name to its official IBGE code (and home state), "
        "which is the identifier required by `ibge_dados`. Use it whenever you know a "
        "municipality by name and need its code, or to disambiguate between municipalities "
        "that share a name in different states (pass `uf`). The lookup is accent- and "
        "case-insensitive and accepts partial names.\n\n"
        "`nome` must be the place name alone, e.g. 'Uruçuí' or 'Baixa Grande do Ribeiro' — "
        "never the task sentence, a superlative or property such as 'terceira maior área "
        "territorial', a whole markdown snippet, an IBGE code, or an empty string. This tool "
        "only matches names; it does not interpret questions. If the task describes a "
        "municipality without naming it, find the name first (e.g. with `web_search`), then "
        "call this tool with that name."
    ) + _STRING_OUTPUT_NOTE
    inputs = {
        "nome": {
            "type": "string",
            "description": (
                "Municipality name only, e.g. 'Uruçuí' (accent/case-insensitive; partial "
                "names allowed). Not a phrase, not a question, not an IBGE code."
            ),
        },
        "uf": {
            "type": "string",
            "description": (
                "Optional 2-letter state code (e.g. 'SP') or state name; pass it when the "
                "same name exists in several states (e.g. 'Bom Jesus')."
            ),
            "nullable": True,
        },
        "limite": {
            "type": "integer",
            "description": "Maximum number of matches to return (default 8).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, timeout: float = 30.0, client=None, base_url: str | None = None):
        super().__init__()
        self.timeout = timeout
        self.base_url = base_url
        self.client = client or _ibge_client_for(base_url)

    def forward(self, nome: str, uf: str | None = None, limite: int | None = None) -> str:
        nome = (nome or "").strip()
        if not nome:
            return "Informe o nome do município, e apenas ele (ex.: 'Uruçuí')."

        limit = _clamp(_coerce_int(limite) or 8, 1, 50)

        try:
            matches = self.client.resolve_municipio(nome, uf=uf, limit=limit)
        except Exception as exc:  # noqa: BLE001
            return _ibge_error_text(exc, f"A busca no IBGE para '{nome}'")

        if not matches:
            where = f" em {uf}" if uf else ""
            return (
                f"Nenhum município encontrado para '{nome}'{where}. "
                "Passe apenas o nome do município (ex.: 'Uruçuí'), não a frase da tarefa, "
                "e confira a grafia (acentos são ignorados); se a tarefa não cita o nome, "
                "descubra-o com web_search e chame esta ferramenta de novo."
            )

        lines = ["## Municípios (IBGE)"]
        for municipio in matches:
            lines.append(
                f"- **{municipio['nome']} ({municipio['uf']})** — código `{municipio['id']}`"
            )

        if len(matches) == 1:
            best = matches[0]
            lines.append("")
            lines.append(
                f"➡️ Use `ibge_dados(indicador=..., ano=..., municipio='{best['nome']}', "
                f"uf='{best['uf']}')` para obter o valor."
            )
        else:
            lines.append("")
            lines.append("Há várias correspondências; passe `uf` para desambiguar.")
        return "\n".join(lines)


class IbgeDadosTool(Tool):
    """Fetch an IBGE indicator for a municipality or for a whole state.

    Accepts a municipality by name or code and returns the requested value with
    its variable name, unit, reference period and the exact source URL.  When
    only a state (`uf`) is given, it returns every municipality of that state
    sorted by the indicator — what the FILTER-AND-INTERSECT / ranking tasks
    ("the municipality with the largest area in Piauí") need.

    Indicators (semantic names; no numeric codes required):
        - `populacao`          resident population (Censo 2022; 1970-2010 use
                                 the historical table)
        - `populacao_estimada` yearly population estimates (2001-2026)
        - `area`               territorial area in km² (Censo 2022)
        - `densidade`          population density in hab/km² (Censo 2022)
        - `pib`                municipal GDP (2002-2023)
        - `vab_total` / `vab_agropecuaria` / `vab_industria` /
          `vab_servicos` / `vab_administracao` / `impostos`
                                 GDP components (2002-2023)

    Args:
        timeout:  HTTP timeout (seconds) for the IBGE API.
        client:   Optional shared :class:`_IbgeClient` (mainly for tests).
        base_url: Local-mode server URL (default `None` = live IBGE APIs).
    """

    name = "ibge_dados"
    description = (
        "Fetches official IBGE statistics for a Brazilian municipality or state: resident "
        "population (Censo 2022, or 1970-2010), yearly population estimates, territorial "
        "area, population density and municipal GDP components. Provide `municipio` (+ `uf` "
        "to disambiguate) or a `codigo` from `ibge_municipios`; alternatively pass only `uf` "
        "to get a ranked table of all municipalities of that state (useful for 'largest "
        "area', 'lowest density', etc.). Returns the value with its unit and the exact IBGE "
        "source URL. Always retrieve values with this tool instead of guessing them."
    ) + _STRING_OUTPUT_NOTE
    inputs = {
        "indicador": {
            "type": "string",
            "description": (
                "Statistic to fetch. One of: populacao, populacao_estimada, area, densidade, "
                "pib, vab_total, vab_agropecuaria, vab_industria, vab_servicos, "
                "vab_administracao, impostos."
            ),
        },
        "ano": {
            "type": "integer",
            "description": (
                "Reference year. Censuses: 2022 (plus 1970/1980/1991/2000/2010 for "
                "`populacao`); estimates: 2001-2026; GDP: 2002-2023."
            ),
        },
        "municipio": {
            "type": "string",
            "description": (
                "Municipality name only, e.g. 'Uruçuí' (resolved internally via "
                "`ibge_municipios`); not a phrase, not a question, not an IBGE code."
            ),
            "nullable": True,
        },
        "codigo": {
            "type": "string",
            "description": "IBGE municipality code (7 digits), e.g. from `ibge_municipios`.",
            "nullable": True,
        },
        "uf": {
            "type": "string",
            "description": (
                "2-letter state code (e.g. 'PI'). With `municipio`/`codigo` it disambiguates; "
                "alone it returns a ranked table of all municipalities of the state."
            ),
            "nullable": True,
        },
        "top_n": {
            "type": "integer",
            "description": "Maximum rows returned in a state ranking (default 20).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, timeout: float = 30.0, client=None, base_url: str | None = None):
        super().__init__()
        self.timeout = timeout
        self.base_url = base_url
        self.client = client or _ibge_client_for(base_url)

    def forward(
        self,
        indicador: str,
        ano,
        municipio: str | None = None,
        codigo=None,
        uf: str | None = None,
        top_n=None,
    ) -> str:
        ano_int = _coerce_int(ano)
        if ano_int is None:
            return "Informe um `ano` (inteiro)."

        mapping, error = _ibge_resolve(indicador, ano_int)
        if error is not None:
            return self._indicator_error(indicador, ano_int, error)
        agregado, variavel = mapping

        # resolve the query scope (single municipality vs state ranking)
        ranking = False
        localidades: str | None = None
        uf_info = None
        try:
            if codigo not in (None, ""):
                localidades = f"N6[{str(codigo).strip()}]"
            elif municipio not in (None, ""):
                matches = self.client.resolve_municipio(municipio, uf=uf)
                if not matches:
                    return f"Nenhum município encontrado para '{municipio}'. Use `ibge_municipios`."
                if len(matches) > 1 and not uf:
                    exact = [m for m in matches if _norm_name(m["nome"]) == _norm_name(municipio)]
                    if len(exact) != 1:
                        return self._ambiguous(matches)
                    chosen = exact[0]
                else:
                    chosen = matches[0]
                localidades = f"N6[{chosen['id']}]"
            elif uf not in (None, ""):
                uf_info = self.client.resolve_uf(uf)
                if uf_info is None:
                    return f"Estado '{uf}' não reconhecido. Use a sigla de 2 letras (ex.: 'PI')."
                localidades = f"N6[N3[{uf_info['id']}]]"
                ranking = True
            else:
                return "Informe `municipio`, `codigo` ou `uf`."
        except Exception as exc:  # noqa: BLE001
            return _ibge_error_text(exc, "A consulta ao IBGE")

        # fetch and format
        try:
            payload = self.client.fetch_agregado(agregado, variavel, ano_int, localidades)
        except Exception as exc:  # noqa: BLE001
            return _ibge_error_text(exc, "A consulta ao IBGE")

        rows = _ibge_parse_series(payload)
        rows = [row for row in rows if _ibge_value_to_float(row["valor"]) is not None]
        if not rows:
            return (
                f"O IBGE não retornou dados de '{indicador}' para {ano_int} "
                f"(localidades={localidades}). Verifique o ano/indicador."
            )

        url = getattr(payload, "source_url", None) or _ibge_source_url(
            agregado, variavel, ano_int, localidades
        )
        variable = rows[0]["variavel"] or indicador
        unit = rows[0]["unidade"] or ""

        if ranking:
            return self._format_ranking(rows, variable, unit, ano_int, uf_info, top_n, url)
        return self._format_single(rows[0], variable, unit, url)

    # formatting helpers
    def _indicator_error(self, indicador, ano: int, error: str) -> str:
        if error == "unknown":
            valid = ", ".join(sorted(_IBGE_INDICADORES))
            return f"Indicador '{indicador}' desconhecido. Válidos: {valid}."
        spec = _IBGE_INDICADORES.get(_ibge_key(indicador), {})
        low, high = spec.get("anos", (None, None))
        return (
            f"O indicador '{indicador}' não tem dados para {ano} (anos disponíveis: {low}-{high})."
        )

    def _ambiguous(self, matches) -> str:
        listing = "\n".join(f"- {m['nome']} ({m['uf']}) — `{m['id']}`" for m in matches)
        header = "Vários municípios correspondem; informe `uf` (ou use `codigo`):"
        return f"{header}\n{listing}"

    def _format_single(self, row, variable, unit, url) -> str:
        valor = row["valor"]
        unit_txt = f" {unit}" if unit else ""
        return (
            f"**{variable}** — {row['localidade']}, {row['periodo']}: **{valor}**{unit_txt}\n"
            f"🔗 Fonte: {url}"
        )

    def _format_ranking(self, rows, variable, unit, ano, uf_info, top_n, url) -> str:
        from_value = _ibge_value_to_float
        rows = sorted(rows, key=lambda row: from_value(row["valor"]) or 0.0, reverse=True)
        limit = _clamp(_coerce_int(top_n) or 20, 1, _MAX_IBGE_RANKING)
        shown = rows[:limit]
        state = f"{uf_info['nome']} ({uf_info['sigla']})" if uf_info else ""
        n = len(rows)
        unit_txt = f" {unit}" if unit else ""

        lines = [f"**{variable}** — {state}, {ano} — {n} municípios", ""]
        for index, row in enumerate(shown, 1):
            lines.append(f"{index}. {row['localidade']} — {row['valor']}{unit_txt}")
        if n > len(shown):
            more = n - len(shown)
            lines.append("")
            lines.append(f"(+{more} municípios)")
        lines.append("")
        lines.append(f"🔗 Fonte: {url}")
        return "\n".join(lines)


# =========================================================================
# Crossref — DOI / bibliographic metadata
# =========================================================================
#
# A handful of tasks cite `api.crossref.org/works/{doi}` records (author lists,
# publication years).  This wraps that API so the agent can read a record —
# above all its author list and author count — without hitting the raw JSON.

_CROSSREF_API = "https://api.crossref.org/works"
# Placeholder contact sent in the User-Agent, which is how Crossref's "polite
# pool" is requested. Replace it with a real, monitored address before running
# at scale (or pass `mailto=` to `CrossrefSearchTool`): Crossref asks for a
# reachable contact.
_CROSSREF_MAILTO = "evidencequest@example.com"
_MAX_CROSSREF_ROWS = 20


class CrossrefSearchTool(Tool):
    """Look up Crossref metadata by DOI, or search by bibliographic query.

    Crossref is the DOI registration agency; its `api.crossref.org/works`
    records back the bibliometric tasks in the benchmark (author lists,
    publication years, volumes, page ranges, titles).  Use the DOI for an exact
    record, or a query to find one.

    Args:
        timeout:  HTTP timeout (seconds).
        mailto:   Contact e-mail sent with requests (Crossref's "polite pool"
                  gives faster, more reliable service); `None` to omit.  The
                  default is a placeholder — set a real address in production.
        rows:     Default number of results for a free-text query.
        base_url: Local-mode server URL (default `None` = live Crossref API).
    """

    name = "crossref_search"
    description = (
        "Looks up scholarly works in Crossref (the DOI metadata registry). Pass `doi` to "
        "fetch the exact record for a DOI, or `query` for a bibliographic search. Each "
        "result lists the title, the full author list with its size, the publication year, "
        "the container (journal/book), the volume, the page range with its length (e.g. "
        "'477-486 (10 páginas)') and the DOI/URL. Use it to count a paper's authors, read "
        "its publication year, its first page or its page count, or identify a work. Prefer "
        "it over `web_search` whenever the task is about a published article, paper, book or "
        "chapter — or gives a DOI or a `doi.org` link — because one record answers those "
        "questions exactly. When the task gives no DOI, pass `query='<article title> <first "
        "author>'` to find the record."
    ) + _STRING_OUTPUT_NOTE
    inputs = {
        "doi": {
            "type": "string",
            "description": "Exact DOI, e.g. '10.1590/s0006-87052010000300006'.",
            "nullable": True,
        },
        "query": {
            "type": "string",
            "description": (
                "Bibliographic query for when the DOI is unknown, e.g. '<article title> <first "
                "author>'; the title alone is often enough."
            ),
            "nullable": True,
        },
        "rows": {
            "type": "integer",
            "description": "Number of results for a query (default 5, max 20).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, timeout=30.0, mailto=_CROSSREF_MAILTO, rows=5, base_url=None):
        super().__init__()
        self.timeout = timeout
        self.mailto = mailto
        self.rows = rows
        self.base_url = base_url
        self._session = None

    def _get_json(self, url: str, params: dict | None = None):
        import requests

        if self._session is None:
            session = requests.Session()
            agent = "EvidenceQuest/1.0"
            if self.mailto:
                agent += f" (mailto:{self.mailto})"
            session.headers.update({"User-Agent": agent})
            self._session = session

        url = _local_url(url, self.base_url)
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = self._session.get(url, params=params, timeout=self.timeout)
                if response.status_code == 404:
                    return None
                response.raise_for_status()
                return response.json()
            except Exception as exc:  # noqa: BLE001 - retried below
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))
        raise last_exc

    def forward(self, doi: str | None = None, query: str | None = None, rows=None) -> str:
        import urllib.parse

        doi = (doi or "").strip()
        query = (query or "").strip()

        if doi:
            doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
            try:
                payload = self._get_json(f"{_CROSSREF_API}/{urllib.parse.quote(doi, safe='/')}")
            except Exception as exc:  # noqa: BLE001
                return self._failed(doi, f"{type(exc).__name__}: {exc}")
            message = (payload or {}).get("message")
            if not message:
                return f"Nenhum registro Crossref encontrado para o DOI '{doi}'."
            return f"## Registro Crossref\n\n{self._format(1, message)}"

        if query:
            try:
                limit = _clamp(_coerce_int(rows) or self.rows, 1, _MAX_CROSSREF_ROWS)
                payload = self._get_json(
                    _CROSSREF_API, {"query.bibliographic": query, "rows": limit}
                )
            except Exception as exc:  # noqa: BLE001
                return self._failed(query, f"{type(exc).__name__}: {exc}")
            items = ((payload or {}).get("message") or {}).get("items") or []
            if not items:
                return f"Nenhum trabalho encontrado no Crossref para '{query}'."
            blocks = [self._format(i, item) for i, item in enumerate(items, 1)]
            return "## Resultados Crossref\n\n" + "\n\n".join(blocks)

        return "Informe um `doi` (busca exata) ou uma `query` (busca bibliográfica)."

    # formatting helpers
    def _failed(self, subject: str, reason: str) -> str:
        return f"A consulta ao Crossref para '{subject}' falhou ({reason}). Tente novamente."

    def _format(self, index: int, item: dict) -> str:
        titles = item.get("title") or []
        title = " ".join(str(titles[0]).split()) if titles else "(sem título)"
        lines = [f"{index}. **{title}**"]

        authors = item.get("author") or []
        if authors:
            names = []
            for author in authors:
                given = (author.get("given") or "").strip()
                family = (author.get("family") or "").strip()
                if family and given:
                    names.append(f"{family}, {given}")
                else:
                    names.append(family or given or (author.get("name") or "").strip())
            lines.append(f"   Autores ({len(authors)}): " + "; ".join(n for n in names if n))

        year = self._year(item.get("issued"))
        if year:
            lines.append(f"   Ano: {year}")

        container = item.get("container-title") or []
        if container:
            lines.append(f"   Publicado em: {container[0]}")

        volume = item.get("volume")
        if volume not in (None, ""):
            lines.append(f"   Volume: {volume}")

        # Page ranges back the "first page" / "page count" tasks, so print the
        # range *and* its length rather than leaving the agent to subtract.
        pages = self._page_label(item.get("page"))
        if pages:
            lines.append(f"   Páginas: {pages}")

        item_doi = item.get("DOI")
        if item_doi:
            lines.append(f"   DOI: {item_doi}")
        url = item.get("URL")
        if url:
            lines.append(f"   URL: {url}")
        return "\n".join(lines)

    @staticmethod
    def _year(issued) -> int | None:
        """Extract the publication year from a Crossref `issued` date block."""
        if not isinstance(issued, dict):
            return None
        parts = issued.get("date-parts") or []
        if parts and isinstance(parts[0], list) and parts[0]:
            return _coerce_int(parts[0][0])
        return None

    @staticmethod
    def _page_label(page) -> str | None:
        """Render a Crossref `page` field as `start-end (n páginas)` when it is a range.

        Crossref stores ranges verbatim (`"477-486"`, sometimes with article-number
        prefixes such as `"e477-e486"`); a single page or an unparseable value is
        printed unchanged.
        """
        if page in (None, ""):
            return None
        text = str(page).strip()
        match = re.match(r"^([A-Za-z]?\d+)\s*[-–]\s*([A-Za-z]?\d+)$", text)
        if not match:
            return text
        start = _coerce_int(re.sub(r"\D", "", match.group(1)))
        end = _coerce_int(re.sub(r"\D", "", match.group(2)))
        if start is None or end is None or end < start:
            return text
        count = end - start + 1
        return f"{start}-{end} ({count} {'página' if count == 1 else 'páginas'})"


# Artifact retrieval — search/read/list spilled tool outputs
def _format_context(number_width: int, line_no: int, text: str, marker: str = " ") -> str:
    return f"{marker} {line_no:>{number_width}}| {text}"


class SearchArtifactTool(Tool):
    """grep/ctrl-F over one or more spilled tool outputs.

    Args:
        store: The :class:`artifacts.ArtifactStore` that holds the files.
    """

    name = "search_artifact"
    description = (
        "Searches the text of an artifact — a tool output that was too large and was saved "
        "to a file (the truncation banner gives its path). Use it like grep/ctrl-F to locate "
        "a fact: pass a `pattern` (plain text by default, or a regular expression with "
        "regex=true) and it returns the matching lines with their line numbers and a little "
        "surrounding context. Omit `path` to search every artifact saved for the current task."
    )
    inputs = {
        "pattern": {
            "type": "string",
            "description": "Text to find (literal, or a regex when regex=true).",
        },
        "path": {
            "type": "string",
            "description": (
                "Artifact path from the truncation banner; omit to search all artifacts of "
                "the current task. Pass only that short path (e.g. "
                "'<trace>-a1/visit_webpage_ab12cd34ef.md'): never page text, a URL, a "
                "sentence or a file name you invented."
            ),
            "nullable": True,
        },
        "regex": {
            "type": "boolean",
            "description": "Treat `pattern` as a regular expression (default false).",
            "nullable": True,
        },
        "ignore_case": {
            "type": "boolean",
            "description": "Case-insensitive matching (default true).",
            "nullable": True,
        },
        "context_lines": {
            "type": "integer",
            "description": "Lines of context shown around each match (default 2).",
            "nullable": True,
        },
        "max_matches": {
            "type": "integer",
            "description": "Maximum number of matches to return (default 50).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, store):
        super().__init__()
        self.store = store

    def forward(
        self,
        pattern: str,
        path: str | None = None,
        regex: bool = False,
        ignore_case: bool = True,
        context_lines: int = DEFAULT_CONTEXT_LINES,
        max_matches: int = DEFAULT_MAX_MATCHES,
    ) -> str:
        if self.store is None:
            return "Nenhum artefato disponível."
        if not self.store.has_artifacts():
            return (
                "Nenhum artefato foi salvo para esta tarefa, então não há nada para "
                "procurar aqui. Se você ainda não tem o dado, obtenha-o com "
                "outras ferramentas."
            )
        try:
            result = self.store.search(
                pattern,
                path=path,
                regex=bool(regex),
                ignore_case=bool(ignore_case),
                context_lines=context_lines,
                max_matches=max_matches,
            )
        except Exception as exc:  # noqa: BLE001
            return f"A busca no artefato falhou ({type(exc).__name__}: {exc})."

        matches = result["matches"]
        if not matches:
            where = f" em {path}" if path else ""
            return (
                f"Nenhuma ocorrência de '{pattern}'{where}. Tente outro termo, ou use "
                "`read_artifact` para ler o arquivo por linhas."
            )

        # Only a search that hands back artifact text counts as a recall.
        self.store.record_recall()
        shown, total = result["shown"], result["total"]
        header = f"## {shown} de {total} ocorrência(s) de '{pattern}'"

        blocks = []
        for match in matches:
            block_lines = [f"**{match['path']}**"]
            before = match["before"]
            start_line = match["line"] - len(before)
            width = len(str(match["line"] + len(match["after"])))
            for offset, text in enumerate(before):
                block_lines.append(_format_context(width, start_line + offset, text))
            block_lines.append(_format_context(width, match["line"], match["text"], marker=">"))
            for offset, text in enumerate(match["after"], start=1):
                block_lines.append(_format_context(width, match["line"] + offset, text))
            blocks.append("\n".join(block_lines))
        return header + "\n\n" + "\n\n".join(blocks)


class ReadArtifactTool(Tool):
    """Read a 1-based, inclusive line range from a spilled tool output."""

    name = "read_artifact"
    description = (
        "Reads a range of lines from an artifact — a tool output that was too large and was "
        "saved to a file (the truncation banner gives its path). Use it to page through the "
        "content or to read a section you located with `search_artifact`. Lines are 1-based "
        "and the range is inclusive; the output is capped, so read in chunks for very long "
        "files. This is the way to read a saved output: the Python interpreter cannot "
        "`open()` artifact files."
    )
    inputs = {
        "path": {
            "type": "string",
            "description": (
                "Artifact path from the truncation banner (e.g. "
                "'<trace>-a1/visit_webpage_ab12cd34ef.md'), not page text, a URL, a "
                "sentence or an invented file name."
            ),
        },
        "start_line": {
            "type": "integer",
            "description": "First line to read (1-based, default 1).",
            "nullable": True,
        },
        "end_line": {
            "type": "integer",
            "description": "Last line to read, inclusive (default: end of file).",
            "nullable": True,
        },
        "max_chars": {
            "type": "integer",
            "description": "Maximum characters returned (default 20000).",
            "nullable": True,
        },
    }
    output_type = "string"

    def __init__(self, store):
        super().__init__()
        self.store = store

    def forward(
        self, path: str, start_line: int = 1, end_line=None, max_chars: int = DEFAULT_READ_MAX_CHARS
    ) -> str:
        if self.store is None:
            return "Nenhum artefato disponível."
        try:
            result = self.store.read(
                path, start_line=start_line, end_line=end_line, max_chars=max_chars
            )
        except Exception as exc:  # noqa: BLE001
            return f"Não foi possível ler o artefato ({type(exc).__name__}: {exc})."

        if result["text"].strip():
            # Only a read that hands back artifact text counts as a recall.
            self.store.record_recall()
        header = f"## {result['rel_path']} (linhas {result['start']}-{result['end']} de {result['total_lines']})"
        body = result["text"] or "(intervalo vazio)"
        footer = ""
        if result["truncated"]:
            footer = "\n\n⚠️ Trecho truncado; leia um intervalo menor (use `end_line`)."
        return f"{header}\n\n{body}{footer}"


class ListArtifactsTool(Tool):
    """List the spilled tool outputs available for the current task."""

    name = "list_artifacts"
    description = (
        "Lists the artifacts (saved tool outputs) available for the current task, with their "
        "size in characters and lines. Use it when you are not sure which files exist before "
        "calling `search_artifact` or `read_artifact`."
    )
    inputs = {}
    output_type = "string"

    def __init__(self, store):
        super().__init__()
        self.store = store

    def forward(self) -> str:
        if self.store is None:
            return "Nenhum artefato disponível."
        try:
            rows = self.store.list_artifacts()
        except Exception as exc:  # noqa: BLE001
            return f"Não foi possível listar os artefatos ({type(exc).__name__}: {exc})."
        if not rows:
            return "Nenhum artefato salvo para esta tarefa."
        lines = ["## Artefatos"]
        for row in rows:
            lines.append(f"- **{row['path']}** — {row['chars']} caracteres, {row['lines']} linhas")
        return "\n".join(lines)
