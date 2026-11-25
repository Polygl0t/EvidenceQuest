"""Tests for tools/check_connectivity.py (no network)."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "check_connectivity", Path(__file__).resolve().parents[1] / "tools" / "check_connectivity.py"
)
cc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cc  # dataclasses resolves annotations through sys.modules
_SPEC.loader.exec_module(cc)


def test_run_case_matches_expected_pattern_case_insensitively():
    ok, _, error = cc.run_case(lambda **kw: "Capivari 3510401", cc.Case({"x": 1}, "capivari"), 5)
    assert ok and error == ""


def test_run_case_flags_tool_error_strings_as_failures():
    ok, _, error = cc.run_case(
        lambda **kw: "A consulta ao IBGE falhou (ConnectTimeout)", cc.Case({}, "50068"), 5
    )
    assert not ok and "unexpected output" in error


def test_run_case_reports_exceptions_and_short_outputs():
    def boom(**kw):
        raise RuntimeError("down")

    assert "RuntimeError: down" in cc.run_case(boom, cc.Case({}, "x"), 5)[2]
    assert not cc.run_case(lambda **kw: "ok", cc.Case({}, "ok", min_chars=10), 5)[0]


def test_call_with_timeout_gives_up_on_a_hung_call():
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        cc.call_with_timeout(lambda: time.sleep(5), 0.1)
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("workers", [1, 3])
def test_run_probe_counts_successes_and_cycles_cases(workers):
    seen = []

    def call(query):
        seen.append(query)
        return "hit" if query == "good" else "miss"

    cases = [cc.Case({"query": "good"}, "hit"), cc.Case({"query": "bad"}, "hit")]
    result = cc.run_probe("t", call, cases, repeats=4, workers=workers, timeout=5)
    assert result.successes == 2 and result.rate == 0.5
    assert sorted(seen) == ["bad", "bad", "good", "good"]
    assert "unexpected output" in result.first_error


def test_ibge_is_ready_when_at_least_one_source_answers():
    down = {"ok": False, "seconds": 5.0, "error": "ConnectTimeout"}
    up = {"ok": True, "seconds": 0.3, "error": ""}
    assert cc.ibge_sources_ready({"sidra": up, "servicodados": down})
    assert cc.ibge_sources_ready({"sidra": down, "servicodados": up})
    assert not cc.ibge_sources_ready({"sidra": down, "servicodados": down})
    assert set(cc.IBGE_SOURCES) == {"sidra", "servicodados"}


def test_every_tool_has_cases_and_hosts():
    assert set(cc.probe_cases()) == set(cc.HOSTS)
