"""
Example 07: driving cycles, top speeds, and traffic.

A driving cycle says how fast a vehicle really drives, including the time it stands still.
There are two presets:
  - DrivingCycle.wltc(): the default for all agents. It has four phases, from slow side
    streets to highways. On a street map, the kind of road selects the phase, and the
    speed limit caps it. On straight-line trips, longer trips use more main roads.
  - DrivingCycle.constant(speed_m_s): one constant speed.

This example compares travel times, shows the effect of road, speed limit, top speed, and
traffic, and sets a cycle for a whole instance and for a single agent.

Run: python examples/07_driving_cycles.py
"""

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
    TrafficLevel,
)


def main() -> None:
    wltc = DrivingCycle.wltc()
    constant = DrivingCycle.constant(10.0)
    print("Travel time (min) of straight-line trips:")
    print(f"{'distance (m)':>14}{'WLTC':>10}{'10 m/s':>10}")
    for distance in (500.0, 2_000.0, 10_000.0):
        times = [cycle.time_from_dist(distance) for cycle in (wltc, constant)]
        print(f"{distance:>14.0f}{times[0]:>10.1f}{times[1]:>10.1f}")

    print("\nAverage speed (km/h) on a street map:")
    print(f"{'road':>14}{'limit':>8}{'dense':>8}{'light':>8}{'van, dense':>12}")
    roads = [
        (RoadClass.STREET, 50.0),
        (RoadClass.ARTERIAL, 50.0),
        (RoadClass.COUNTRY_ROAD, 100.0),
        (RoadClass.HIGHWAY, 130.0),
    ]
    profiles = [
        DrivingProfile(wltc),
        DrivingProfile(wltc, traffic=TrafficLevel.LIGHT),
        DrivingProfile(wltc, max_speed_km_h=80.0),
    ]
    for road, limit in roads:
        dense, light, van = (
            0.06 / sum(minutes for _, minutes in p.pace(road.cycle_phase, limit))
            for p in profiles
        )
        print(f"{road:>14}{limit:>8.0f}{dense:>8.0f}{light:>8.0f}{van:>12.0f}")

    # The cycle of the instance applies to all agents without their own one. Here, the
    # trike has its own cycle, and the van uses the one of the instance.
    trike = FreightAgent(
        location=(0.0, 0.0), node_idx=0, driving_cycle=DrivingCycle.constant(4.0)
    )
    van = FreightAgent(location=(0.0, 0.0), node_idx=0)
    instance = InstanceMaker(seed=1).generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        context=ProblemContext.VRPB,
        agent_pool=[(trike, "depot_1"), (van, "depot_1")],
        driving_cycle=DrivingCycle.constant(8.0),
        traffic=TrafficLevel.DENSE,
    )
    instance.solution.validate_solution_feasibility()
    print(f"\nGenerated {instance.scenario.spec.name} with a trike and vans.")


if __name__ == "__main__":
    main()
