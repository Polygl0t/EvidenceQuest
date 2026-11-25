"""IBGE slicing: answer SIDRA / agregados / localidades requests from bulk tables.

The snapshot stores each IBGE table *whole*, one row per (table, level, variable,
period), exactly as the live API returned it for `all` localities.  A request is answered
by slicing those bulk responses — by localities, variables and periods — and serialising
the result the way SIDRA or the agregados API would.  Nothing here knows which locality a
task is about.

Bulk request keys (see `sidra_bulk_key` / `agregados_bulk_key`):

- SIDRA:     `t/{table}/n{level}/all/v/{variable}/p/{period}`
- agregados: `agregados/{table}/periodos/{period}/variaveis/{variable}?localidades=N{level}[all]`

Error shapes are replayed from probes captured at build time (rows with keys
`error:unknown_table`, `error:invalid_period`, `error:invalid_variable`, whose body may
contain the placeholder `{{VALUE}}`); without a probe a conservative default is used.
"""

from __future__ import annotations

import copy
import json
import re
from collections import OrderedDict
from typing import Any

from . import schema

VALUE_PLACEHOLDER = "{{VALUE}}"

Response = tuple[int, str, str]  # (status, content_type, body)

_JSON = "application/json; charset=utf-8"
_TEXT = "text/plain; charset=utf-8"

_DEFAULT_ERRORS = {
    schema.IBGE_SIDRA: {
        "unknown_table": (400, _TEXT, f"Tabela {VALUE_PLACEHOLDER} não existe."),
        "invalid_period": (
            400,
            _TEXT,
            f"Parâmetro p (período) contém valor inválido: {VALUE_PLACEHOLDER}",
        ),
        "invalid_variable": (
            400,
            _TEXT,
            f"Parâmetro v (variável) contém valor inválido: {VALUE_PLACEHOLDER}",
        ),
        "invalid_request": (400, _TEXT, f"Requisição inválida: {VALUE_PLACEHOLDER}"),
    },
    schema.IBGE_AGREGADOS: {
        "unknown_table": (500, _JSON, json.dumps({"message": "Agregado inválido"})),
        "invalid_period": (500, _JSON, json.dumps({"message": "Período inválido"})),
        "invalid_variable": (500, _JSON, json.dumps({"message": "Variável inválida"})),
        "invalid_request": (400, _JSON, json.dumps({"message": "Requisição inválida"})),
    },
}


def sidra_bulk_key(table: int | str, level: int | str, variable: int | str, period: str) -> str:
    return f"t/{table}/n{level}/all/v/{variable}/p/{period}"


def agregados_bulk_key(table: int | str, level: int | str, variable: int | str, period: str) -> str:
    return f"agregados/{table}/periodos/{period}/variaveis/{variable}?localidades=N{level}[all]"


def error_key(kind: str) -> str:
    return f"error:{kind}"


class _LRU(OrderedDict):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def fetch(self, key, loader):
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = loader()
        self[key] = value
        if len(self) > self.size:
            self.popitem(last=False)
        return value


class IbgeEngine:
    """Slice bulk IBGE tables held by a :class:`SnapshotStore`."""

    _SIDRA_BULK = re.compile(r"^t/(\d+)/n(\d)/all/v/(\d+)/p/(\d+)$")
    _AGREG_BULK = re.compile(
        r"^agregados/(\d+)/periodos/(\d+)/variaveis/(\d+)\?localidades=N(\d)\[all\]$"
    )

    def __init__(self, store, cache_size: int = 96):
        self.store = store
        self._cache = _LRU(cache_size)
        # (table, level, variable, period) -> request_key, per service
        self.sidra_index: dict[tuple[str, str, str, str], str] = {}
        self.agreg_index: dict[tuple[str, str, str, str], str] = {}
        for key in store.keys(schema.IBGE_SIDRA):
            if m := self._SIDRA_BULK.match(key):
                self.sidra_index[m.groups()] = key
        for key in store.keys(schema.IBGE_AGREGADOS):
            if m := self._AGREG_BULK.match(key):
                t, p, v, level = m.groups()
                self.agreg_index[(t, level, v, p)] = key
        self.tables: dict[str, dict[str, set[str]]] = {}
        for t, _level, v, p in list(self.sidra_index) + list(self.agreg_index):
            info = self.tables.setdefault(t, {"variables": set(), "periods": set()})
            info["variables"].add(v)
            info["periods"].add(p)

    def _json(self, service: str, key: str):
        def load():
            row = self.store.get(service, key)
            return None if row is None else json.loads(row["body"])

        return self._cache.fetch((service, key), load)

    def _error(self, service: str, kind: str, value: str) -> Response:
        row = self.store.get(service, error_key(kind))
        if row is not None:
            status, ctype, body = int(row["status"]), row["content_type"], row["body"]
        else:
            status, ctype, body = _DEFAULT_ERRORS[service][kind]
        return status, ctype, body.replace(VALUE_PLACEHOLDER, str(value))

    def _periods(self, table: str) -> list[str]:
        return sorted(self.tables.get(table, {}).get("periods", ()), key=int)

    def _variables(self, table: str) -> list[str]:
        return sorted(self.tables.get(table, {}).get("variables", ()), key=int)

    @staticmethod
    def _expand_periods(spec: str, available: list[str], sep: str) -> list[str] | None:
        """Resolve a period selector against the available periods (None = invalid)."""
        spec = spec.strip().lower()
        if spec in ("all", ""):
            return list(available)
        if spec == "last":
            return available[-1:]
        if m := re.fullmatch(r"last\s+(\d+)", spec):
            return available[-int(m.group(1)) :] if int(m.group(1)) else []
        if m := re.fullmatch(r"first\s+(\d+)", spec):
            return available[: int(m.group(1))]
        if m := re.fullmatch(r"-(\d+)", spec):  # agregados: last N periods
            return available[-int(m.group(1)) :] if int(m.group(1)) else []
        wanted: list[str] = []
        for part in re.split(sep, spec):
            part = part.strip()
            if not part:
                continue
            if m := re.fullmatch(r"(\d{4,6})-(\d{4,6})", part):
                low, high = int(m.group(1)), int(m.group(2))
                inside = [p for p in available if low <= int(p) <= high]
                if not inside:
                    return None
                wanted.extend(inside)
            elif part.isdigit():
                if part not in available:
                    return None
                wanted.append(part)
            else:
                return None
        return list(dict.fromkeys(wanted))

    def sidra(self, path: str) -> Response:
        """Answer `GET apisidra.ibge.gov.br/values/{path}`."""
        tokens = [t for t in path.strip("/").split("/") if t != ""]
        if len(tokens) % 2:
            return self._error(schema.IBGE_SIDRA, "invalid_request", path)
        params = {}
        territory: tuple[str, str] | None = None
        for key, value in zip(tokens[::2], tokens[1::2], strict=True):
            key = key.lower()
            if re.fullmatch(r"n\d", key):
                territory = (key[1], value)
            else:
                params[key] = value
        table = params.get("t")
        if table is None or not table.isdigit():
            return self._error(schema.IBGE_SIDRA, "invalid_request", path)
        if table not in self.tables:
            return self._error(schema.IBGE_SIDRA, "unknown_table", table)
        if territory is None:
            territory = ("1", "all")

        variables = self._variables(table)
        vspec = params.get("v", "all").lower()
        if vspec in ("all", "allxp"):
            wanted_vars = variables
        else:
            wanted_vars = [v.strip() for v in vspec.split(",") if v.strip()]
            bad = [v for v in wanted_vars if v not in variables]
            if bad:
                return self._error(schema.IBGE_SIDRA, "invalid_variable", ",".join(bad))
        periods = self._expand_periods(params.get("p", "last"), self._periods(table), r",")
        if periods is None:
            return self._error(schema.IBGE_SIDRA, "invalid_period", params.get("p", ""))

        level, selector = territory
        selector = selector.strip()
        codes: set[str] | None = None
        prefixes: tuple[str, ...] | None = None
        if selector.lower() == "all":
            pass
        elif m := re.fullmatch(r"in\s+n(\d)\s+([\d,]+|all)", selector, re.IGNORECASE):
            parent_level, parent_codes = m.groups()
            if parent_level not in ("1", "2", "3") or level != "6":
                return self._error(schema.IBGE_SIDRA, "invalid_request", selector)
            if parent_codes.lower() != "all" and parent_level == "3":
                prefixes = tuple(c.strip() for c in parent_codes.split(",") if c.strip())
        elif re.fullmatch(r"[\d,]+", selector):
            codes = {c for c in selector.split(",") if c}
        else:
            return self._error(schema.IBGE_SIDRA, "invalid_request", selector)

        header = None
        rows: list[dict] = []
        for variable in wanted_vars:
            for period in periods:
                key = self.sidra_index.get((table, level, variable, period))
                if key is None:
                    continue
                data = self._json(schema.IBGE_SIDRA, key) or []
                if not data:
                    continue
                header = header or data[0]
                for row in data[1:]:
                    code = str(row.get("D1C") or "")
                    if codes is not None and code not in codes:
                        continue
                    if prefixes is not None and not code.startswith(prefixes):
                        continue
                    rows.append(row)
        if header is None:
            return self._error(schema.IBGE_SIDRA, "invalid_period", params.get("p", ""))
        # SIDRA lists localities as "Name - UF" but labels a single one "Name (UF)".
        single = codes is not None and len(codes) == 1
        if single:
            rows = [
                {**row, "D1N": re.sub(r"\s+-\s+([A-Z]{2})$", r" (\1)", row.get("D1N") or "")}
                for row in rows
            ]
        rows.sort(key=lambda r: (_order(r.get("D1C")), _order(r.get("D2C")), _order(r.get("D3C"))))
        out = rows if params.get("h", "y").lower() == "n" else [header, *rows]
        return 200, _JSON, json.dumps(out, ensure_ascii=False)

    def agregados(self, path: str, query: dict[str, str]) -> Response:
        """Answer `GET servicodados.ibge.gov.br/api/v3/{path}`."""
        parts = [p for p in path.strip("/").split("/") if p]
        if len(parts) < 2 or parts[0] != "agregados" or not parts[1].isdigit():
            return self._error(schema.IBGE_AGREGADOS, "invalid_request", path)
        table = parts[1]
        rest = parts[2:]
        if rest in (["metadados"], ["periodos"], ["localidades"]) or (
            len(rest) == 2 and rest[0] == "localidades"
        ):
            row = self.store.get(schema.IBGE_AGREGADOS, "/".join(parts))
            if row is not None:
                return int(row["status"]), row["content_type"], row["body"]
            if table not in self.tables:
                return self._error(schema.IBGE_AGREGADOS, "unknown_table", table)
            if rest == ["periodos"]:
                body = [
                    {"id": p, "literals": [p], "modificacao": None} for p in self._periods(table)
                ]
                return 200, _JSON, json.dumps(body, ensure_ascii=False)
            return self._error(schema.IBGE_AGREGADOS, "invalid_request", path)
        if table not in self.tables:
            return self._error(schema.IBGE_AGREGADOS, "unknown_table", table)

        pspec = "-1"
        vspec = "allxp"
        if len(rest) >= 2 and rest[0] == "periodos":
            pspec = rest[1]
            rest = rest[2:]
        if len(rest) >= 1 and rest[0] == "variaveis":
            vspec = rest[1] if len(rest) >= 2 else "allxp"
        elif rest:
            return self._error(schema.IBGE_AGREGADOS, "invalid_request", path)

        variables = self._variables(table)
        if vspec.lower() in ("all", "allxp"):
            wanted_vars = variables
        else:
            wanted_vars = [v.strip() for v in vspec.split("|") if v.strip()]
            bad = [v for v in wanted_vars if v not in variables]
            if bad:
                return self._error(schema.IBGE_AGREGADOS, "invalid_variable", "|".join(bad))
        periods = self._expand_periods(pspec, self._periods(table), r"\|")
        if periods is None:
            return self._error(schema.IBGE_AGREGADOS, "invalid_period", pspec)

        selectors = _parse_localidades(query.get("localidades", "BR"))
        if selectors is None:
            return self._error(schema.IBGE_AGREGADOS, "invalid_request", query.get("localidades"))

        out = []
        for variable in wanted_vars:
            meta = None
            series: dict[str, dict] = {}
            order: list[str] = []
            for level, test in selectors:
                for period in periods:
                    key = self.agreg_index.get((table, level, variable, period))
                    if key is None:
                        continue
                    data = self._json(schema.IBGE_AGREGADOS, key) or []
                    if not data:
                        continue
                    block = data[0]
                    meta = meta or block
                    for resultado in block.get("resultados") or []:
                        for entry in resultado.get("series") or []:
                            loc = entry.get("localidade") or {}
                            code = str(loc.get("id") or "")
                            if not test(code):
                                continue
                            ident = f"{level}:{code}"
                            if ident not in series:
                                series[ident] = {
                                    "localidade": copy.deepcopy(loc),
                                    "serie": {},
                                }
                                order.append(ident)
                            series[ident]["serie"].update(entry.get("serie") or {})
            if meta is None:
                continue
            for item in series.values():
                item["serie"] = dict(sorted(item["serie"].items(), key=lambda kv: _order(kv[0])))
            classificacoes = []
            for resultado in meta.get("resultados") or []:
                classificacoes = resultado.get("classificacoes") or []
                break
            out.append(
                {
                    "id": meta.get("id", variable),
                    "variavel": meta.get("variavel"),
                    "unidade": meta.get("unidade"),
                    "resultados": [
                        {
                            "classificacoes": classificacoes,
                            "series": [series[i] for i in sorted(order, key=_ident_order)],
                        }
                    ],
                }
            )
        return 200, _JSON, json.dumps(out, ensure_ascii=False)

    def localidades(self, path: str, query: dict[str, str]) -> Response:
        """Answer `GET servicodados.ibge.gov.br/api/v1/{path}` for the common endpoints."""
        parts = [p for p in path.strip("/").split("/") if p]
        if not parts or parts[0] != "localidades":
            return 404, _JSON, "[]"
        rest = parts[1:]
        view = (query.get("view") or "").lower()

        def stored(key: str):
            row = self.store.get(schema.IBGE_LOCALIDADES, key)
            return None if row is None else json.loads(row["body"])

        if rest == ["estados"]:
            data = stored("localidades/estados")
            return _ok(data if data is not None else [])
        if len(rest) >= 2 and rest[0] == "estados":
            estados = stored("localidades/estados") or []
            uf = rest[1].upper()
            match = [e for e in estados if str(e.get("id")) == uf or e.get("sigla") == uf]
            if len(rest) == 2:
                return _ok(match[0] if match else [])
            if rest[2] == "municipios":
                rows = self._municipios(view)
                ids = {str(e.get("id")) for e in match}
                return _ok([m for m in rows if _municipio_uf(m) in ids])
        if rest == ["municipios"]:
            return _ok(self._municipios(view))
        if len(rest) == 2 and rest[0] == "municipios":
            wanted = set(rest[1].split("|"))
            rows = [m for m in self._municipios(view) if _municipio_id(m) in wanted]
            if len(wanted) == 1:
                return _ok(rows[0] if rows else [])
            return _ok(rows)
        return 404, _JSON, "[]"

    def _municipios(self, view: str) -> list[dict]:
        key = (
            "localidades/municipios?view=nivelado"
            if view == "nivelado"
            else "localidades/municipios"
        )
        return self._cache.fetch(
            (schema.IBGE_LOCALIDADES, key),
            lambda: (
                json.loads(row["body"])
                if (row := self.store.get(schema.IBGE_LOCALIDADES, key)) is not None
                else []
            ),
        )


def _ok(data: Any) -> Response:
    return 200, _JSON, json.dumps(data, ensure_ascii=False)


def _order(value) -> tuple[int, str]:
    text = str(value or "")
    return (int(text), "") if text.isdigit() else (1 << 62, text)


def _ident_order(ident: str):
    level, code = ident.split(":", 1)
    return (int(level), _order(code))


def _municipio_id(row: dict) -> str:
    return str(row.get("id") or row.get("municipio-id") or "")


def _municipio_uf(row: dict) -> str:
    if "UF-id" in row:
        return str(row["UF-id"])
    try:
        return str(row["microrregiao"]["mesorregiao"]["UF"]["id"])
    except (KeyError, TypeError):
        return _municipio_id(row)[:2]


def _parse_localidades(spec: str):
    """Parse an agregados `localidades` value into `[(level, code_test), ...]`.

    Supports `BR`, `N1[all]`, `N3[all]`, `N6[all]`, `N6[1100015,1100023]`,
    `N6[N3[35]]` / `N6[N3[35,41]]`, several selectors joined by `|`.
    """
    spec = (spec or "BR").strip()
    out = []
    for part in [p.strip() for p in spec.split("|") if p.strip()]:
        if part.upper() == "BR":
            out.append(("1", lambda code: True))
            continue
        m = re.fullmatch(r"N(\d)\[(.*)\]", part, re.IGNORECASE)
        if not m:
            return None
        level, inner = m.group(1), m.group(2).strip()
        if inner.lower() == "all":
            out.append((level, lambda code: True))
        elif mm := re.fullmatch(r"N(\d)\[([\d,]+|all)\]", inner, re.IGNORECASE):
            if mm.group(2).lower() == "all":
                out.append((level, lambda code: True))
            else:
                prefixes = tuple(c for c in mm.group(2).split(",") if c)
                out.append((level, lambda code, p=prefixes: code.startswith(p)))
        elif re.fullmatch(r"[\d,]+", inner):
            codes = frozenset(c for c in inner.split(",") if c)
            out.append((level, lambda code, c=codes: code in c))
        else:
            return None
    return out
