"""Synthetic sensitivity/specificity stress test for the typed answer grader."""

import json
from pathlib import Path

import pytest

from evidencequest.grader import ANSWER_TYPES, AnswerSpec, grade_answer

CASES_PATH = Path(__file__).with_name("grader_stress_cases.jsonl")
CASES_PER_TYPE = 50
POSITIVES_PER_TYPE = 25


def load_cases() -> list[dict]:
    """Load the stress-test cases, newest file contents every call."""
    with CASES_PATH.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


CASES = load_cases()


def verdict(case: dict) -> bool:
    """Grade a case exactly as the harness grades a dataset row."""
    return grade_answer(case["answer"], AnswerSpec.from_row(case))


def summarize(cases: list[dict]) -> dict[str, dict[str, int]]:
    """Count verdicts per answer type: true/false positives and negatives."""
    stats: dict[str, dict[str, int]] = {}
    for case in cases:
        counts = stats.setdefault(case["answer_type"], {"tp": 0, "fn": 0, "tn": 0, "fp": 0})
        accepted, expected = verdict(case), case["expect"]
        counts[("tp" if accepted else "fn") if expected else ("fp" if accepted else "tn")] += 1
    return stats


def test_cases_cover_every_answer_type_equally():
    counts = dict.fromkeys(ANSWER_TYPES, 0)
    for case in CASES:
        counts[case["answer_type"]] += 1
    assert counts == dict.fromkeys(ANSWER_TYPES, CASES_PER_TYPE)


def test_cases_are_balanced_and_uniquely_identified():
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))
    for answer_type in ANSWER_TYPES:
        subset = [case for case in CASES if case["answer_type"] == answer_type]
        assert sum(case["expect"] for case in subset) == POSITIVES_PER_TYPE
        assert sum(not case["expect"] for case in subset) == POSITIVES_PER_TYPE


@pytest.mark.parametrize(
    "case", [c for c in CASES if not c.get("known_gap")], ids=lambda c: c["id"]
)
def test_grader_reproduces_the_human_verdict(case):
    assert verdict(case) is case["expect"], case["note"]


@pytest.mark.parametrize("case", [c for c in CASES if c.get("known_gap")], ids=lambda c: c["id"])
def test_known_gap_is_still_present(case):
    """A flagged gap must still disagree; drop the flag once the grader is fixed."""
    assert verdict(case) is not case["expect"], case["note"]


def test_report_per_answer_type(capsys):
    """Print the sensitivity/specificity table and check its bookkeeping."""
    stats = summarize(CASES)
    rows = ["| Answer type | Sensitivity | Specificity | Accuracy |", "|---|---|---|---|"]
    totals = {"tp": 0, "fn": 0, "tn": 0, "fp": 0}
    for answer_type in ("integer", "float", "quantity", "entity", "date", "list", "exact"):
        counts = stats[answer_type]
        for key in totals:
            totals[key] += counts[key]
        sensitivity = counts["tp"] / POSITIVES_PER_TYPE
        specificity = counts["tn"] / POSITIVES_PER_TYPE
        accuracy = (counts["tp"] + counts["tn"]) / CASES_PER_TYPE
        assert counts["tp"] + counts["fn"] == POSITIVES_PER_TYPE
        assert counts["tn"] + counts["fp"] == POSITIVES_PER_TYPE
        rows.append(
            f"| `{answer_type}` | {counts['tp']}/{POSITIVES_PER_TYPE} = {sensitivity:.2f} "
            f"| {counts['tn']}/{POSITIVES_PER_TYPE} = {specificity:.2f} | {accuracy:.2f} |"
        )
    n_pos, n_neg = totals["tp"] + totals["fn"], totals["tn"] + totals["fp"]
    rows.append(
        f"| **All types** | {totals['tp']}/{n_pos} = {totals['tp'] / n_pos:.3f} "
        f"| {totals['tn']}/{n_neg} = {totals['tn'] / n_neg:.3f} "
        f"| {(totals['tp'] + totals['tn']) / (n_pos + n_neg):.3f} |"
    )
    with capsys.disabled():
        print("\n" + "\n".join(rows))
        print(
            f"\nFalse accepts: {totals['fp']} · false rejects: {totals['fn']} · "
            f"cases: {n_pos + n_neg}"
        )
