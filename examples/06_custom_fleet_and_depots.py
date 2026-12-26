"""
Example 06: a fleet of different vehicles.

By default, every depot has the same kind of agent, all agents drive by the same cycle,
and they can use every station. This example passes its own agent_pool with:

  - A city van at depot_1 with the default settings.
  - A long-haul truck at depot_2 with its own, faster driving cycle, which can only use
    fast chargers.

As the fleet grows, copies of both are added in turn.

Run: python examples/06_custom_fleet_and_depots.py
"""

from vrpmkr import (
    ChargingStation,
    DrivingCycle,
    FreightAgent,
    InstanceMaker,
    LoadCapacityModel,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)


def main() -> None:
    # location and node_idx are placeholders: the maker replaces them by those of the depot
    van = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        cost_dispatch=50.0,
        cost_per_km_opr=1.1,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=400.0),
        # without its own driving_cycle, the van uses the one of the instance
    )

    truck = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        mass_no_load=7_000.0,
        battery_capacity_kWh=210.0,
        cost_dispatch=120.0,
        cost_per_km_opr=1.9,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=2_000.0),
        # the truck has its own, faster cycle
        driving_cycle=DrivingCycle.constant(22.0),
    )

    agent_pool = [(van, "depot_1"), (truck, "depot_2")]

    maker = InstanceMaker(seed=5, context=ProblemContext.VRPB)

    # "fast" and "slow" are our own kinds of the built-in ChargingStation, so they are set
    # directly. For the kinds of registered classes, link_agent_stations also checks the
    # names (see 11_pluggable_agents.py).
    truck.compatible_station_kinds = ["fast"]

    station_pool = [
        ChargingStation(location=(0.0, 0.0), node_idx=0, kind="fast"),
        ChargingStation(location=(0.0, 0.0), node_idx=0, kind="slow"),
    ]

    instance = maker.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        nr_depots=2,
        agent_pool=agent_pool,
        station_pool=station_pool,
    )
    instance.solution.validate_solution_feasibility()

    print(f"Generated scenario: {instance.scenario.spec.name}")
    for a_name, agent in instance.scenario.agents.items():
        cycle_note = "of the instance (WLTC)" if agent.driving_cycle is None else "own"
        print(
            f"  {a_name}: depot={agent.depot_name}, "
            f"capacity={agent.load_model.max_load:.0f} kg, "
            f"battery={agent.battery_capacity_kWh:.0f} kWh, "
            f"driving_cycle={cycle_note}, "
            f"compatible_stations={agent.compatible_station_kinds}"
        )
    for s_name, station in instance.scenario.stations.items():
        print(f"  {s_name}: kind={station.kind}")


if __name__ == "__main__":
    main()
