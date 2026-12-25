"""
Example 15: fastest routes on a street map.

By default, agents travel in straight lines. With a StreetMap, all locations are on its
streets, and every agent takes its own fastest route: the driving cycle, the kind of road,
the speed limit, and the top speed of the agent decide how fast it is. This example uses a
small town with a highway and a one-way street, and two kinds of vans: fast ones that use
the highway, and slow ones for which the direct street is faster.

Run: python examples/15_street_routes.py
"""

from pathlib import Path

from vrpmkr import (
    DrivingCycle,
    DrivingProfile,
    FreightAgent,
    InstanceMaker,
    ProblemContext,
    RoadClass,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    Street,
    StreetMap,
)

OUTDIR = Path(__file__).parent / "output"

# 3 <--- 2     The street at the top is one-way. The highway leads from 0 over 4 to 1.
# |  4   |
# 0 ---- 1
TOWN = StreetMap(
    crossings=[(0, 0), (6_000, 0), (6_000, 6_000), (0, 6_000), (3_000, 4_000)],
    streets=[
        Street(0, 1, speed_limit_km_h=50, road=RoadClass.ARTERIAL),
        Street(1, 2, speed_limit_km_h=30),
        Street(2, 3, speed_limit_km_h=50, one_way=True),
        Street(3, 0, speed_limit_km_h=30),
        Street(0, 4, speed_limit_km_h=120, road=RoadClass.HIGHWAY),
        Street(4, 1, speed_limit_km_h=120, road=RoadClass.HIGHWAY),
    ],
)


def main() -> None:
    OUTDIR.mkdir(exist_ok=True)
    start, end = TOWN.crossings[0], TOWN.crossings[1]
    for name, top_speed in (("fast van", None), ("slow van", 60)):
        profile = DrivingProfile(DrivingCycle.wltc(), max_speed_km_h=top_speed)
        route = TOWN.route(start, end, profile)
        print(f"{name}: {route.distance_m / 1000:.0f} km in {route.time_min:.1f} min")

    fast = FreightAgent(location=(0, 0), node_idx=0, max_speed_km_h=None)
    slow = FreightAgent(location=(0, 0), node_idx=0, max_speed_km_h=60)
    instance = InstanceMaker(seed=5).generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        context=ProblemContext.VRPL,
        agent_pool=[(fast, "depot_1"), (slow, "depot_1")],
        streets=TOWN,
    )
    instance.solution.validate_solution_feasibility()
    path = OUTDIR / "15_street_routes.png"
    instance.solution.plot_routes(legend=True, show=False, outfile=str(path))
    print(f"Saved the routes of {len(instance.scenario.agents)} agents to {path}")


if __name__ == "__main__":
    main()
