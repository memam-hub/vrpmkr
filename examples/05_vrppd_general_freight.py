"""
Example 05: general pickup and delivery (VRPPD).

Every stop delivers, picks up, or does both. The example counts how many stops do which.

Run: python examples/05_vrppd_general_freight.py
"""

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)


def main() -> None:
    maker = InstanceMaker(seed=11)
    instance = maker.generate_one(
        size=ScenarioSize.M,
        type=ScenarioType.MIXED,
        arrival=ScenarioArrival.OVERLAPPING,
        timing=ScenarioTiming.LOOSE,
        context=ProblemContext.VRPPD,
        nr_depots=2,
    )
    instance.solution.validate_solution_feasibility()

    counts = {"pickup_only": 0, "delivery_only": 0, "mixed": 0}
    for request in instance.scenario.requests.values():
        if request.is_pickup_only:
            counts["pickup_only"] += 1
        elif request.is_delivery_only:
            counts["delivery_only"] += 1
        else:
            counts["mixed"] += 1

    print(f"Generated scenario: {instance.scenario.spec.name}")
    print(f"  total requests: {len(instance.scenario.requests)}")
    for kind, count in counts.items():
        print(f"    {kind}: {count}")
    print(
        "  (VRPB/VRPL/VRPMDP are the constrained special cases of this same "
        "FreightRequest model: pickup_only-only, delivery_only-only, and "
        "mixed-only, respectively.)"
    )


if __name__ == "__main__":
    main()
