"""
Example 05: VRPPD (general freight pickup-and-delivery).

The unconstrained freight context: each stop independently may be pickup-only,
delivery-only, or mixed. This example generates one instance and reports how
many stops fall into each category, to make the "any" stop-policy concrete.

Run: python examples/05_vrppd_general_freight.py
"""

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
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
        stress=ScenarioStress.NORMAL,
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
