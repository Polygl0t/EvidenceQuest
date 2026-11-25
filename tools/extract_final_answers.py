"""Flatten a run's raw traces into `final_answer.json` for grader audits.

Usage:
    python tools/extract_final_answers.py <traces.json> [--dataset data/eval.jsonl] [-o out.json]

Each row carries `sample_id`, `attempt`, `final_answer`, `ground_truth`, `status`,
`finish_reason`, `error`, `answer_match` and `prompt`.  Traces written before
`finish_reason`/`answer_match` existed are back-filled: the former from the
recorded error text, the latter by re-grading against `--dataset` (otherwise null).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evidencequest.grader import AnswerSpec, grade_answer  # noqa: E402


def _finish_reason(trace: dict) -> str:
    if trace.get("finish_reason"):
        return trace["finish_reason"]
    if trace.get("status") == "success":
        return "final_answer"
    # Pre-`finish_reason` traces only carry the error text.
    return "max_steps" if "max_steps" in (trace.get("error") or "") else "error"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", type=Path, help="raw_traces/traces.json of a run")
    parser.add_argument("--dataset", type=Path, help="JSONL used to re-grade older traces")
    parser.add_argument("-o", "--output", type=Path, default=Path("results/final_answer.json"))
    args = parser.parse_args()

    rows = {}
    if args.dataset:
        with open(args.dataset, encoding="utf-8") as f:
            rows = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}

    out = []
    for trace in json.loads(args.traces.read_text(encoding="utf-8")):
        answer_match = trace.get("answer_match")
        row = rows.get(trace["id"])
        if answer_match is None and row is not None and trace.get("final_answer") is not None:
            answer_match = grade_answer(trace["final_answer"], AnswerSpec.from_row(row))
        out.append(
            {
                "sample_id": trace["id"],
                "attempt": trace.get("attempt", 1),
                "final_answer": trace.get("final_answer"),
                "ground_truth": trace.get("ground_truth"),
                "status": trace.get("status"),
                "finish_reason": _finish_reason(trace),
                "error": trace.get("error"),
                "answer_match": answer_match,
                "prompt": trace.get("prompt"),
            }
        )

    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()
