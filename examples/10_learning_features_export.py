"""
Example 10: learning-features export.

to_learning_features() exports a flat, normalized (roughly [0, 1]) feature
representation of a scenario -- coordinates, demands, and time windows --
intended as a starting point for learning-based (e.g., graph/attention-based
neural) VRP/DARP solvers, alongside the full to_dict()/JSON dump. This example
runs it for both a passenger (DARP) and a freight (VRPB) scenario, since the
per-request feature shape differs by request kind, and exports the result to
JSON file(s).

Run: python examples/10_learning_features_export.py
"""

import json
from pathlib import Path

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output"
OUTDIR.mkdir(exist_ok=True)


def main() -> None:
    maker = InstanceMaker(seed=17)
    for context, fname in (
        (ProblemContext.DARP, "10_features_darp.json"),
        (ProblemContext.VRPB, "10_features_vrpb.json"),
    ):
        instance = maker.generate_one(
            size=ScenarioSize.XS,
            type=ScenarioType.RANDOM,
            arrival=ScenarioArrival.INCREASING,
            timing=ScenarioTiming.LOOSE,
            stress=ScenarioStress.NORMAL,
            context=context,
        )
        features = instance.scenario.to_learning_features()
        print(
            f"{context.value}: {len(features['requests'])} request rows, "
            f"{len(features['stations'])} stations, "
            f"{len(features['depots'])} depots"
        )
        print(f"  sample request row: {features['requests'][0]}")
        with open(OUTDIR / fname, "w", encoding="utf-8") as fh:
            json.dump(features, fh, indent=2)
        print(f"  saved to {OUTDIR / fname}")


if __name__ == "__main__":
    main()
