"""Inventory of the requests a snapshot must serve, derived from `data/eval.jsonl`."""

from __future__ import annotations

import json
import re
import urllib.parse
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import schema
from .canon import classify_url


@dataclass
class SourceRequest:
    service: str
    request_key: str
    url: str
    task_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "request_key": self.request_key,
            "url": self.url,
            "count": len(self.task_ids),
            "task_ids": sorted(set(self.task_ids)),
            "notes": self.notes,
        }


def load_tasks(path: str | Path) -> list[dict]:
    tasks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                tasks.append(json.loads(line))
    return tasks


def build_inventory(tasks: list[dict]) -> list[SourceRequest]:
    """One :class:`SourceRequest` per distinct `(service, request_key)`, sorted."""
    found: dict[tuple[str, str], SourceRequest] = {}
    for task in tasks:
        for source in task.get("sources") or []:
            url = (source.get("url") or "").strip()
            if not url:
                continue
            service, key = classify_url(url)
            item = found.setdefault((service, key), SourceRequest(service, key, url))
            item.task_ids.append(str(task.get("id")))
            note = (source.get("note") or "").strip()
            if note and note not in item.notes:
                item.notes.append(note)
    return [found[k] for k in sorted(found)]


_SIDRA_PAIR = re.compile(r"([a-z]+\d?)/([^/]+)")


def parse_sidra_key(key: str) -> dict[str, Any] | None:
    """`t/200/n6/4106001/v/93/p/2000` -> table, variables, periods, level."""
    parts = urllib.parse.unquote(key).strip("/").split("/")
    if len(parts) % 2:
        return None
    params = dict(zip(parts[::2], parts[1::2], strict=True))
    if not params.get("t", "").isdigit():
        return None
    level = next((k[1] for k in params if re.fullmatch(r"n\d", k)), "1")
    variables = [v for v in re.split(r"[,|]", params.get("v", "")) if v.isdigit()]
    periods = [p for p in re.split(r"[,|]", params.get("p", "")) if p]
    return {"table": params["t"], "variables": variables, "periods": periods, "level": level}


def parse_agregados_key(key: str) -> dict[str, Any] | None:
    """`agregados/200/periodos/2000/variaveis/93?localidades=N6[1200708]` -> parts."""
    path, _, query = urllib.parse.unquote(key).partition("?")
    m = re.match(r"^agregados/(\d+)(?:/periodos/([^/]+))?(?:/variaveis/([^/?]+))?", path)
    if not m:
        return None
    loc = urllib.parse.parse_qs(query).get("localidades", [""])[0]
    level = re.match(r"N(\d)", loc)
    return {
        "table": m.group(1),
        "variables": [v for v in (m.group(3) or "").split("|") if v.isdigit()],
        "periods": [p for p in (m.group(2) or "").split("|") if p],
        "level": level.group(1) if level else "1",
    }


def ibge_tables(inventory: list[SourceRequest]) -> dict[str, dict[str, list[str]]]:
    """Tables/variables/periods/levels cited by the IBGE sources."""
    tables: dict[str, dict[str, set]] = defaultdict(
        lambda: {"variables": set(), "periods": set(), "levels": set()}
    )
    for item in inventory:
        if item.service == schema.IBGE_SIDRA:
            parsed = parse_sidra_key(item.request_key)
        elif item.service == schema.IBGE_AGREGADOS:
            parsed = parse_agregados_key(item.request_key)
        else:
            continue
        if not parsed:
            continue
        entry = tables[parsed["table"]]
        entry["variables"].update(parsed["variables"])
        entry["periods"].update(p for p in parsed["periods"] if p.isdigit())
        entry["levels"].add(parsed["level"])
    return {
        t: {k: sorted(v, key=lambda x: (len(x), x)) for k, v in info.items()}
        for t, info in sorted(tables.items(), key=lambda kv: int(kv[0]))
    }


def inventory_report(tasks: list[dict]) -> dict[str, Any]:
    """The request manifest of plan step 1 (hosts, services, IBGE tables)."""
    inventory = build_inventory(tasks)
    hosts: dict[str, int] = defaultdict(int)
    services: dict[str, int] = defaultdict(int)
    for item in inventory:
        hosts[urllib.parse.urlsplit(item.url).netloc] += len(item.task_ids)
        services[item.service] += 1
    return {
        "tasks": len(tasks),
        "sources": sum(len(t.get("sources") or []) for t in tasks),
        "distinct_requests": len(inventory),
        "requests_per_service": dict(sorted(services.items())),
        "citations_per_host": dict(sorted(hosts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "ibge_tables": ibge_tables(inventory),
        "requests": [item.as_dict() for item in inventory],
    }
