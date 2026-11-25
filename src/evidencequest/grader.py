"""Typed answer grader for the EvidenceQuest evaluation harness.

Grading is driven by a per-item:class:`AnswerSpec` that
declares how the gold answer must be interpreted:

============  =============================================================
`integer`     exact integer match (Roman numerals, thousands separators and
              surrounding unit text are understood)
`float`       numeric match with an explicit per-item tolerance (exact when
              no tolerance is configured)
`quantity`    numeric match *plus* a unit comparison
`entity`      case/accent-insensitive string match with aliases
`date`        calendar-date match across common formats
`list`        ordered or unordered list match
`exact`       exact string match (default for textual answers)
============  =============================================================

Dataset rows may carry optional schema fields — `answer_type`,
`answer_aliases`, `answer_units`, `answer_precision` (absolute
tolerance), `answer_rtol` (relative tolerance) and `answer_ordered`.
When no `answer_type` is present it is inferred from the gold answer.
Unparseable schema fields raise `ValueError`.

Conventions that are deliberate (the benchmark is pt-BR only, so the parser is
NOT language-neutral):

* `5.000` means 5000 (dot = thousands) for integers and quantities, while for
  floats a dot is the decimal mark (`5.3` is never 53); a decimal comma is
  always understood.  Single-separator tokens with a three-digit tail
  (`84,795` / `84.795`) are ambiguous and match under either reading.  A comma
  is decimal-only when four or more digits follow it (`3,14159`) or when the
  integer part is a bare zero (`0,012`): no thousands group has four digits,
  and none starts with a zero.
* An answer carrying more than one independent number (`1292 (Censo 2022)`,
  ranges, equations) is rejected rather than guessed; numbers glued to letters
  (`cm2`, `m/s`) are unit text.  Prompts therefore ask for "apenas o número".
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

ANSWER_TYPES = frozenset({"integer", "float", "quantity", "entity", "date", "list", "exact"})


@dataclass(frozen=True)
class AnswerSpec:
    """The grading schema for a single dataset item.

    Args:
        ground_truth: Canonical gold answer (string).
        type:         One of :data:`ANSWER_TYPES` (or None to auto-infer).
        aliases:      Alternative accepted strings (`entity` type).
        units:        Alternative accepted unit spellings (`quantity` type).
        precision:    Absolute numeric tolerance (`float`/`quantity`).
        rtol:         Relative numeric tolerance (`float`/`quantity`).
        ordered:      Whether `list` answers must match in order.
    """

    ground_truth: str
    type: str | None = None
    aliases: tuple[str, ...] = ()
    units: tuple[str, ...] = ()
    precision: float | None = None
    rtol: float | None = None
    ordered: bool = True

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> AnswerSpec:
        """Build a spec from a dataset row.

        Reads the optional per-item schema fields while falling back to the
        canonical `ground_truth` string for everything else.
        """
        ground_truth = row.get("ground_truth")
        if ground_truth is None:
            raise ValueError("Dataset row is missing 'ground_truth'")
        answer_type = row.get("answer_type")
        if answer_type is not None and str(answer_type).lower() not in ANSWER_TYPES:
            raise ValueError(
                f"Unknown answer_type: {answer_type!r} (expected one of {sorted(ANSWER_TYPES)})"
            )
        return cls(
            ground_truth=str(ground_truth),
            type=answer_type,
            aliases=tuple(_as_strs(row.get("answer_aliases"))),
            units=tuple(_as_strs(row.get("answer_units"))),
            precision=_as_optional_float(row.get("answer_precision"), "answer_precision"),
            rtol=_as_optional_float(row.get("answer_rtol"), "answer_rtol"),
            ordered=_as_bool(row.get("answer_ordered"), "answer_ordered"),
        )


def _as_strs(value: Any) -> Iterable[str]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple, set)):
        return tuple(str(v) for v in value)
    return (str(value),)


def _as_optional_float(value: Any, field: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        # Dropping the value would silently turn a tolerant grade into an exact one.
        raise ValueError(f"{field} must be a number, got {value!r}") from None


def _as_bool(value: Any, field: str) -> bool:
    # None means "absent" (e.g. a missing column in a Hugging Face table).
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{field} must be a boolean, got {value!r}")


def normalize_text(text: Any) -> str:
    """Light normalization shared by every string comparison.

    Lowercases, strips diacritics, normalizes Unicode quotes, collapses
    whitespace and removes trailing sentence punctuation.  This is the only
    transformation applied to `exact` answers — never substring matching.
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"[.!?。！？]+$", "", text).strip()
    return text


def _fold_entity(text: Any) -> str:
    """Aggressive normalization for entity matching.

    After :func:`normalize_text`, apostrophes are dropped and the remaining
    punctuation is collapsed to spaces, so `King's College` matches
    `Kings College` and `BRA-Santos Dumont` matches `BRA Santos Dumont`.
    """
    text = normalize_text(text)
    text = text.replace("'", "")
    text = re.sub(r"[^0-9a-z ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_SUPERSCRIPT = str.maketrans({"²": "2", "³": "3", "¹": "1", "⁰": "0"})
_MICRO = str.maketrans({"µ": "u", "μ": "u"})


def normalize_unit(text: Any) -> str:
    """Normalize a unit string for comparison.

    Strips accents and expands Unicode superscripts (`cm²` -> `cm2`),
    maps the micro sign to `u` and removes whitespace and carets.  Case is
    preserved because units are case-sensitive (`Pa` vs `pA`).
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.translate(_SUPERSCRIPT).translate(_MICRO)
    text = text.replace("^", "")
    return re.sub(r"\s+", "", text)


# A numeric literal.  Digits may be grouped and/or decimal with either `.` or
# `,` ("1,234.56", "1.234,56", "84,79"), because both are live formats in the
# benchmark: pt-BR answers use the comma as the decimal mark.  Which separator
# is decimal and which is a thousands mark is decided by `_coerce_float`, which
# already implements that disambiguation.
_NUM_RE = re.compile(r"[-+]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][-+]?\d+)?")

# A pt-BR grouped integer: `50.068`, `1.234.567`.  Ambiguous with the English
# decimal reading, so only integer-style answers may prefer it.  A leading zero
# rules out the grouping reading, which keeps decimals like `0.012` intact.
_GROUPED_DOT_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:\.\d{3})+$")
_ROMAN_RE = re.compile(r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")
_ROMAN_VALUES = {
    "I": 1,
    "V": 5,
    "X": 10,
    "L": 50,
    "C": 100,
    "D": 500,
    "M": 1000,
}


def _is_roman(token: str) -> bool:
    return _ROMAN_RE.fullmatch(token.strip().upper()) is not None


def _roman_to_int(token: str) -> int:
    total = 0
    prev = 0
    for ch in reversed(token.strip().upper()):
        value = _ROMAN_VALUES[ch]
        total = total - value if value < prev else total + value
        prev = value
    return total


def _coerce_float(text: str) -> float | None:
    """Parse a string as a float, accepting decimal commas (pt-BR/EU style)."""
    t = text.strip()
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        pass
    if "," in t:
        if "." in t:
            # Both separators present: whichever comes last is the decimal mark.
            if t.rfind(",") > t.rfind("."):
                t = t.replace(".", "").replace(",", ".")
            else:
                t = t.replace(",", "")
        elif (
            re.search(r",\d{1,2}$", t)  # 1-2 decimals is the pt-BR convention
            or re.search(r",\d{4,}$", t)  # no thousands group has 4+ digits
            or re.fullmatch(r"[-+]?0,\d+", t)  # a leading zero rules out grouping
        ):
            t = t.replace(",", ".")
        else:
            t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def _grouped_dot_value(text: Any) -> float | None:
    """Return the value of a dot-grouped integer (`50.068`), or None.

    pt-BR writes thousands with a dot, a reading `float()` would otherwise take
    as a decimal mark; the caller decides when that reading is acceptable.
    """
    t = str(text).strip()
    return float(t.replace(".", "")) if _GROUPED_DOT_RE.fullmatch(t) else None


def _single_numeric_match(text: str) -> re.Match[str] | None:
    """Return the match of the single leading number of `text`, or None.

    Unit text may itself contain digits (`5.4 cm2`, `12.9 m/s`), so a second
    numeric token is tolerated only when it is glued to a letter.  Strings with
    several independent numbers (ranges, equations) return None.
    """
    matches = list(_NUM_RE.finditer(text))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    for match in matches[1:]:
        before = text[match.start() - 1] if match.start() > 0 else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if not (before.isalpha() or after.isalpha()):
            return None
    return matches[0]


def _single_numeric_token(text: str) -> float | None:
    """Return the value of a string carrying a single leading number.

    The number may use either separator style (`84,79 hab/km2`, `1.500,5 hab`);
    `_coerce_float` resolves which separator is decimal.
    """
    match = _single_numeric_match(text)
    return _coerce_float(match.group(0)) if match else None


_MAX_NUMERIC_ANSWER_CHARS = 1000


def parse_integer(text: Any, *, roman: bool = True) -> int | None:
    """Parse an answer as an exact integer, or return None.

    Accepts plain integers, integer-valued floats (`42.0`), thousand
    separators (`25,000` / `1.234.567`), Roman numerals and a single
    numeric token surrounded by unit text (`29 anos`).  Set `roman=False`
    to leave letter-only tokens (`D`, `MIX`) unparsed.
    """
    if text is None:
        return None
    if isinstance(text, bool):
        return None
    if isinstance(text, int):
        return text  # never funnel through float(): it rounds above 2**53
    if isinstance(text, float):
        return int(text) if math.isfinite(text) and text == int(text) else None
    t = str(text).strip()
    if not t:
        return None
    # Python refuses int() on >4300-digit strings; no gold answer is that long.
    if len(t) > _MAX_NUMERIC_ANSWER_CHARS:
        return None

    if re.fullmatch(r"[+-]?\d+", t):
        return int(t)

    if roman and _is_roman(t):
        return _roman_to_int(t)

    # Thousands-separated integer, e.g. "1,234" or "1.234.567" (pt-BR).  The
    # first group must not start with a zero, so "0.012" stays a decimal.
    if re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:[.,]\d{3})+", t):
        sign = -1 if t.startswith("-") else 1
        digits = re.sub(r"[.,]", "", t.lstrip("+-"))
        return sign * int(digits)

    value = _coerce_float(t)
    if value is not None and value == int(value):
        return int(value)

    # Single numeric token with surrounding unit text ("29 anos", "5.4 cm2",
    # "50.068 habitantes").  A dot-grouped token is read as pt-BR thousands
    # first, so "5.000" means 5000 and not 5.0.
    match = _single_numeric_match(t)
    if match is not None:
        grouped = _grouped_dot_value(match.group(0))
        if grouped is not None:
            return int(grouped)
        value = _coerce_float(match.group(0))
        if value is not None and value == int(value):
            return int(value)
    return None


def parse_float(text: Any) -> float | None:
    """Parse an answer as a float, or return None.

    Accepts plain decimals, scientific notation, decimal commas and a single
    numeric token surrounded by unit text.  Simple fractions (`1/2`) are
    also understood.
    """
    if text is None:
        return None
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text)
    t = str(text).strip()
    if not t:
        return None

    fraction = re.fullmatch(
        r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*/\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))",
        t,
    )
    if fraction:
        denominator = _coerce_float(fraction.group(2))
        if denominator == 0:
            return None
        return _coerce_float(fraction.group(1)) / denominator

    value = _coerce_float(t)
    if value is not None:
        return value

    return _single_numeric_token(t)


def _compare_numeric(gold: float, answer: float, *, rtol: float | None, atol: float | None) -> bool:
    """Compare two numbers with per-item tolerances (exact by default)."""
    if rtol is None and atol is None:
        return gold == answer
    return math.isclose(gold, answer, rel_tol=rtol or 0.0, abs_tol=atol or 0.0)


_DATE_DMY = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})$")
_DATE_YMD = re.compile(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$")
_PT_MONTHS = {
    "janeiro": 1,
    "fevereiro": 2,
    "marco": 3,
    "abril": 4,
    "maio": 5,
    "junho": 6,
    "julho": 7,
    "agosto": 8,
    "setembro": 9,
    "outubro": 10,
    "novembro": 11,
    "dezembro": 12,
}
# Matches the accent-folded forms `1.o de julho de 2019`, `1o de ...` and `1 de ...`.
_DATE_PT = re.compile(r"^(\d{1,2})\s*(?:\.?\s*[o°])?\s+de\s+([a-z]+)\s+de\s+(\d{4})$")


def parse_date(text: Any) -> tuple[int, int, int] | None:
    """Parse common date formats into `(year, month, day)`.

    Supports `DD/MM/YYYY` (and `-`/`.` separators), ISO `YYYY-MM-DD` and
    pt-BR long dates (`1.º de julho de 2019`).  Returns None for anything else.
    """
    if not isinstance(text, str):
        text = str(text)
    t = text.strip()
    match = _DATE_DMY.match(t)
    if match:
        day, month, year = (int(g) for g in match.groups())
    else:
        match = _DATE_YMD.match(t)
        if match:
            year, month, day = (int(g) for g in match.groups())
        else:
            match = _DATE_PT.match(normalize_text(t))
            if not match or match.group(2) not in _PT_MONTHS:
                return None
            day, year = int(match.group(1)), int(match.group(3))
            month = _PT_MONTHS[match.group(2)]
    try:
        date(year, month, day)
    except ValueError:
        return None
    return (year, month, day)


_LIST_HARD_DELIM_RE = re.compile(r"\s*[;|]\s*")
# Comma or the pt-BR conjunction `e` (with an optional serial comma).
_LIST_SOFT_DELIM_RE = re.compile(r"\s*,\s*e\s+|\s*,\s*|\s+e\s+")


def _split_list(text: Any) -> list[str]:
    # `;`/`|` are unambiguous, so commas then stay inside items ("Belo Horizonte, MG").
    delimiter = _LIST_HARD_DELIM_RE if re.search(r"[;|]", str(text)) else _LIST_SOFT_DELIM_RE
    return [normalize_text(p) for p in delimiter.split(str(text)) if p.strip()]


def _match_integer(final_answer: Any, ground_truth: str) -> bool:
    gold = parse_integer(ground_truth)
    answer = parse_integer(final_answer)
    return gold is not None and answer is not None and gold == answer


_AMBIGUOUS_FLOAT_RE = re.compile(r"[-+]?\d{1,3}[.,]\d{3}")


def _float_readings(text: Any) -> tuple[float | None, float | None]:
    """Return `(primary, alternate)` readings of a numeric answer.

    `84,795` is 84795 (thousands) or 84.795 (pt-BR decimal) and `84.795` the
    reverse, so a one-separator token with a three-digit tail has an alternate.
    """
    primary = parse_float(text)
    if primary is None or not isinstance(text, str):
        return primary, None
    match = _single_numeric_match(text.strip())
    token = match.group(0) if match else ""
    if not _AMBIGUOUS_FLOAT_RE.fullmatch(token):
        return primary, None
    if "," in token:
        return primary, float(token.replace(",", "."))
    return primary, _grouped_dot_value(token)


def _match_float(
    final_answer: Any,
    ground_truth: str,
    *,
    rtol: float | None,
    atol: float | None,
) -> bool:
    gold, gold_alt = _float_readings(ground_truth)
    answer, answer_alt = _float_readings(final_answer)
    if gold is None or answer is None:
        return False
    if _compare_numeric(gold, answer, rtol=rtol, atol=atol):
        return True
    # The other reading counts only when both sides are ambiguous, so a plain
    # `84795` can never match the gold `84.795`.
    if gold_alt is None or answer_alt is None:
        return False
    return any(
        _compare_numeric(g, a, rtol=rtol, atol=atol)
        for g in (gold, gold_alt)
        for a in (answer, answer_alt)
    )


def _split_quantity(text: Any) -> tuple[list[float], str]:
    """Split an answer into its candidate values and its raw unit text.

    The number is taken as the first numeric literal, so separators inside it
    are consumed together (`84,79 hab/km2` is `84.79` + `hab/km2`, not `84` +
    `79 hab/km2`).  A dot-grouped integer is ambiguous — `50.068` can be 50.068
    or 50068 — so both readings are returned and the caller accepts either.
    """
    t = str(text).strip()
    match = _NUM_RE.search(t)
    if not match:
        return [], t
    unit = (t[: match.start()] + " " + t[match.end() :]).strip()
    token = match.group(0)
    values: list[float] = []
    for candidate in (_coerce_float(token), _grouped_dot_value(token)):
        if candidate is not None and candidate not in values:
            values.append(candidate)
    return values, unit


# Words that open a trailing qualifier (`1.500 hab/km² em 2022`), not part of the unit.
_UNIT_QUALIFIERS = frozenset({"em", "no", "na", "segundo", "conforme"})


def _unit_matches(raw_unit: str, accepted: set[str]) -> bool:
    """Whether `raw_unit` is an accepted unit, optionally followed by a qualifier."""
    if normalize_unit(raw_unit) in accepted:
        return True
    words = raw_unit.split()
    for end in range(1, len(words)):
        qualifier = words[end].lower()
        if (qualifier in _UNIT_QUALIFIERS or qualifier.startswith("(")) and (
            normalize_unit(" ".join(words[:end])) in accepted
        ):
            return True
    return False


def _match_quantity(
    final_answer: Any,
    ground_truth: str,
    *,
    units: tuple[str, ...],
    rtol: float | None,
    atol: float | None,
) -> bool:
    gold_values, gold_raw = _split_quantity(ground_truth)
    answer_values, answer_raw = _split_quantity(final_answer)
    gold_unit, answer_unit = normalize_unit(gold_raw), normalize_unit(answer_raw)
    if not gold_values or not answer_values:
        return False
    if not any(
        _compare_numeric(gold, answer, rtol=rtol, atol=atol)
        for gold in gold_values
        for answer in answer_values
    ):
        return False

    accepted = {gold_unit}
    accepted.update(normalize_unit(u) for u in units)
    if gold_unit and not answer_unit:
        return False  # gold demands a unit, the answer omitted it
    return _unit_matches(answer_raw, accepted)


def _match_entity(final_answer: Any, ground_truth: str, *, aliases: tuple[str, ...]) -> bool:
    gold = _fold_entity(ground_truth)
    answer = _fold_entity(final_answer)
    if answer == gold:
        return True
    if any(answer == _fold_entity(alias) for alias in aliases):
        return True
    # `São Paulo (SP)` matches `São Paulo`, unless the gold carries its own qualifier.
    if "(" not in str(ground_truth):
        return _fold_entity(re.sub(r"\([^)]*\)", " ", str(final_answer))) == gold
    return False


def _match_date(final_answer: Any, ground_truth: str) -> bool:
    gold = parse_date(ground_truth)
    answer = parse_date(final_answer)
    if gold is not None and answer is not None:
        return gold == answer
    # Unparseable on either side: fall back to a normalized exact match.
    return normalize_text(ground_truth) == normalize_text(final_answer)


def _match_exact(final_answer: Any, ground_truth: str) -> bool:
    return normalize_text(final_answer) == normalize_text(ground_truth)


def _match_list(final_answer: Any, ground_truth: str, *, ordered: bool) -> bool:
    gold_items = _split_list(ground_truth)
    answer_items = _split_list(final_answer)
    if ordered:
        return gold_items == answer_items
    return Counter(gold_items) == Counter(answer_items)


def _infer_type(ground_truth: str) -> str:
    """Infer the answer type from the gold string (no false positives).

    A Roman numeral is only inferred from two or more letters; one letter
    (`D`, `I`, a state code or option letter) stays text unless the row declares
    `answer_type: integer`.
    """
    gold = ground_truth.strip()
    if len(gold) >= 2 and _is_roman(gold):
        return "integer"
    if parse_integer(gold, roman=False) is not None:
        return "integer"
    if parse_float(ground_truth) is not None:
        return "float"
    if parse_date(ground_truth) is not None:
        return "date"
    return "exact"


def grade_answer(final_answer: Any, spec: AnswerSpec) -> bool:
    """Grade `final_answer` against a per-item :class:`AnswerSpec`.

    Args:
        final_answer: The agent's final answer (string, number, ...).
        spec:         The answer schema for this dataset item.

    Returns:
        True when the answer matches the schema, False otherwise.

    Raises:
        ValueError: If `spec.type` is not one of :data:`ANSWER_TYPES`.
    """
    if final_answer is None:
        return False

    answer_type = (spec.type or _infer_type(spec.ground_truth)).lower()
    if answer_type == "integer":
        return _match_integer(final_answer, spec.ground_truth)
    if answer_type == "float":
        return _match_float(final_answer, spec.ground_truth, rtol=spec.rtol, atol=spec.precision)
    if answer_type == "quantity":
        return _match_quantity(
            final_answer,
            spec.ground_truth,
            units=spec.units,
            rtol=spec.rtol,
            atol=spec.precision,
        )
    if answer_type == "entity":
        return _match_entity(final_answer, spec.ground_truth, aliases=spec.aliases)
    if answer_type == "date":
        return _match_date(final_answer, spec.ground_truth)
    if answer_type == "list":
        return _match_list(final_answer, spec.ground_truth, ordered=spec.ordered)
    if answer_type == "exact":
        return _match_exact(final_answer, spec.ground_truth)
    raise ValueError(f"Unknown answer_type: {spec.type!r} (expected one of {sorted(ANSWER_TYPES)})")


def compare_answer(
    final_answer: Any,
    ground_truth: str,
    *,
    answer_type: str | None = None,
    aliases: Iterable[str] | None = None,
    units: Iterable[str] | None = None,
    precision: float | None = None,
    rtol: float | None = None,
    ordered: bool = True,
) -> bool:
    """Convenience wrapper around :func:`grade_answer` for direct use/tests."""
    spec = AnswerSpec(
        ground_truth=str(ground_truth),
        type=answer_type,
        aliases=tuple(aliases or ()),
        units=tuple(units or ()),
        precision=precision,
        rtol=rtol,
        ordered=ordered,
    )
    return grade_answer(final_answer, spec)
