"""
Example 10: features for learning-based solvers.

to_learning_features() returns the locations, loads, and time windows of a scenario,
normalized to [0, 1], and the distances and travel times between them. The example saves
them for a passenger and a freight scenario, whose requests have different features.

Run: python examples/10_learning_features_export.py
"""

import json
from pathlib import Path

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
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
