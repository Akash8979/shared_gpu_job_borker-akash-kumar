"""Replay the synthetic week under both policies and write reports/replay_results.json.

Also replays team_round_robin at three node-slot scarcity fractions, to show how sensitive cost and
waits are to that one setting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import settings  # noqa: E402
from app.broker.replay import compare_policies  # noqa: E402

_SCARCITY_FRACTIONS = (0.5, 0.7, 1.01)


def main() -> None:
    report = compare_policies()
    configured_fraction = settings.NODE_SLOT_SCARCITY_FRACTION
    sensitivity = {}
    for fraction in _SCARCITY_FRACTIONS:
        settings.NODE_SLOT_SCARCITY_FRACTION = fraction
        result = compare_policies(("team_round_robin",))["policies"]["team_round_robin"]
        sensitivity[str(fraction)] = {
            "total_cost": result["total_cost"], "idle_cost": result["idle_cost"],
            "gpu_utilization": result["gpu_utilization"], **result["waits"],
        }
    settings.NODE_SLOT_SCARCITY_FRACTION = configured_fraction
    report["node_slot_scarcity_sensitivity_team_round_robin"] = sensitivity

    output = settings.REPORTS_DIR / "replay_results.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str))
    print(f"Wrote {output}")
    print(f"{'metric':<34}{'team_round_robin':>18}{'global_fifo':>14}")
    for row in report["comparison_table"]:
        print(f"{row['metric']:<34}{str(row['team_round_robin']):>18}{str(row['global_fifo']):>14}")


if __name__ == "__main__":
    main()
