"""Deterministic local environment: a frozen snapshot served by a FastAPI server.

In local mode every network tool (`web_search`, `visit_webpage`, `wikipedia_search`,
`arxiv_search`, `ibge_municipios`, `ibge_dados`, `crossref_search`) talks to a FastAPI
server that answers from a versioned snapshot instead of the live services.  Tool names,
arguments, output formats and error messages are unchanged; only the transport differs.

Layout of a snapshot directory:

- `snapshot.parquet`   one row per servable item (read by the server);
- `provenance.parquet` which task/source an item came from and its role
                       (`gold`, `confounder`, `harvested`) — builder/audit only;
- `golden.parquet`     raw live responses captured for shape/derivation checks —
                       builder/verify only;
- `manifest.json`      schema version, snapshot date, per-file sha256, row counts,
                       library versions.
"""

from .schema import (
    DEFAULT_LOCAL_HOST,
    DEFAULT_LOCAL_PORT,
    DEFAULT_LOCAL_URL,
    SCHEMA_VERSION,
    LocalExtraMissingError,
    require_local_extra,
)

__all__ = [
    "DEFAULT_LOCAL_HOST",
    "DEFAULT_LOCAL_PORT",
    "DEFAULT_LOCAL_URL",
    "SCHEMA_VERSION",
    "LocalExtraMissingError",
    "require_local_extra",
]
