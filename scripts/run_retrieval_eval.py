"""Evaluate all retrieval strategies on the labelled queries and write reports/retrieval_evaluation.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import settings  # noqa: E402
from app.retrieval.evaluator import build_evaluation_report  # noqa: E402


def main() -> None:
    report = build_evaluation_report()
    output = settings.REPORTS_DIR / "retrieval_evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(f"Wrote {output}")
    print(f"{'strategy':<26}{'P@3':>8}{'P@5':>8}")
    for name, scores in report["summary"].items():
        print(f"{name:<26}{str(scores.get('precision_at_3')):>8}{str(scores.get('precision_at_5')):>8}")
    print("best:", report["best_strategy"], "| leave-one-out hybrid:", report["hybrid_leave_one_out"])
    for name, scores in report["ablation_without_concept_expansion"].items():
        print(f"no-concepts {name:<14}{scores['precision_at_3']:>8}{scores['precision_at_5']:>8}")


if __name__ == "__main__":
    main()
