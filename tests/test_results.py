"""Tests for the per-attempt answer/finish bookkeeping in `utils.compute_results`."""

import json

from evidencequest import utils


def _write_metadata(tmp_path, entries):
    (tmp_path / "metadata.jsonl").write_text(
        "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
    )


def test_answer_accuracy_counts_forced_answers(tmp_path):
    _write_metadata(
        tmp_path,
        [
            {"id": "a", "attempt": 1, "status": "success", "answer_match": True},
            # Forced answer after max steps: correct, yet not a clean finish.
            {"id": "a", "attempt": 2, "status": "fail", "answer_match": True},
            {"id": "b", "attempt": 1, "status": "fail", "answer_match": False},
            {"id": "b", "attempt": 2, "status": "fail", "answer_match": None},
        ],
    )
    results = utils.compute_results(tmp_path, num_tries=2)
    assert results["answer_accuracy"] == 0.5
    assert results["total_success"] == 1
    assert results["total_answer_correct"] == 2
    # The clean-finish rate and the `pass_at_1` alias were dropped from the
    # schema to keep a single primary metric.
    assert "overall_accuracy" not in results
    assert "pass_at_1" not in results


def test_answer_accuracy_falls_back_to_status_for_old_metadata(tmp_path):
    _write_metadata(
        tmp_path,
        [
            {"id": "a", "attempt": 1, "status": "success"},
            {"id": "b", "attempt": 1, "status": "fail"},
        ],
    )
    results = utils.compute_results(tmp_path, num_tries=1)
    assert results["answer_accuracy"] == 0.5


def test_pass_at_k_and_curve(tmp_path):
    _write_metadata(
        tmp_path,
        [
            # task a: solved on the first attempt
            {"id": "a", "attempt": 1, "status": "success", "answer_match": True},
            {"id": "a", "attempt": 2, "status": "fail", "answer_match": False},
            {"id": "a", "attempt": 3, "status": "fail", "answer_match": False},
            # task b: never solved
            {"id": "b", "attempt": 1, "status": "fail", "answer_match": False},
            {"id": "b", "attempt": 2, "status": "fail", "answer_match": False},
            {"id": "b", "attempt": 3, "status": "fail", "answer_match": False},
            # task c: solved only on the second attempt
            {"id": "c", "attempt": 1, "status": "fail", "answer_match": False},
            {"id": "c", "attempt": 2, "status": "success", "answer_match": True},
            {"id": "c", "attempt": 3, "status": "fail", "answer_match": False},
        ],
    )
    results = utils.compute_results(tmp_path, num_tries=3)

    # Primary metric: mean per-attempt answer-correct rate = (1/3 + 0 + 1/3) / 3.
    assert results["answer_accuracy"] == round(2 / 9, 4)
    # The pass@1 point of the curve is a true first-attempt pass rate (1/3),
    # which differs from the mean per-attempt rate whenever tasks have
    # different numbers of attempts.
    assert results["pass_at_k_curve"]["1"] == round(1 / 3, 4)
    # pass@3 counts a task solved if *any* attempt succeeded: a and c.
    assert results["pass_at_k"] == round(2 / 3, 4)
    assert results["pass_at_k_attempts"] == 3
    assert results["tasks_solved_at_least_once"] == 2
    # Curve: k=1 -> only task a; k=2 and k=3 -> tasks a and c.
    assert results["pass_at_k_curve"] == {
        "1": round(1 / 3, 4),
        "2": round(2 / 3, 4),
        "3": round(2 / 3, 4),
    }


def test_pass_at_k_falls_back_to_status_for_old_metadata(tmp_path):
    _write_metadata(
        tmp_path,
        [
            {"id": "a", "attempt": 1, "status": "success"},
            {"id": "a", "attempt": 2, "status": "fail"},
            {"id": "b", "attempt": 1, "status": "fail"},
            {"id": "b", "attempt": 2, "status": "fail"},
        ],
    )
    results = utils.compute_results(tmp_path, num_tries=2)
    assert results["pass_at_k"] == 0.5
    assert results["tasks_solved_at_least_once"] == 1


def test_max_steps_rate_counts_attempts_that_never_answered(tmp_path):
    _write_metadata(
        tmp_path,
        [
            {
                "id": "a",
                "attempt": 1,
                "status": "success",
                "answer_match": True,
                "finish_reason": "final_answer",
            },
            # Ran out of steps: no final answer at all, so a failure.
            {
                "id": "a",
                "attempt": 2,
                "status": "fail",
                "answer_match": False,
                "finish_reason": "max_steps",
            },
            {
                "id": "b",
                "attempt": 1,
                "status": "fail",
                "answer_match": False,
                "finish_reason": "max_steps",
            },
            # Crashed instead of running out of steps: not counted here.
            {
                "id": "b",
                "attempt": 2,
                "status": "fail",
                "answer_match": False,
                "finish_reason": "error",
            },
        ],
    )
    results = utils.compute_results(tmp_path, num_tries=2)
    assert results["max_steps_attempts"] == 2
    assert results["max_steps_rate"] == 0.5
    # Such attempts are still plain failures for the primary metric.
    assert results["answer_accuracy"] == 0.25


def test_max_steps_rate_ignores_metadata_without_finish_reason(tmp_path):
    _write_metadata(
        tmp_path,
        [
            {"id": "a", "attempt": 1, "status": "success", "answer_match": True},
            {"id": "b", "attempt": 1, "status": "fail", "answer_match": False},
        ],
    )
    results = utils.compute_results(tmp_path, num_tries=1)
    assert results["max_steps_attempts"] == 0
    assert results["max_steps_rate"] == 0.0
