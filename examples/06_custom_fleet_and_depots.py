"""
Example 06: heterogeneous fleet -- custom depots, driving cycles, and
station-kind linking, together.

By default, InstanceMaker samples one default-preset agent per generated
depot, every agent tracks the same nominal driving cycle, and every agent
can use every station. This example builds a genuinely heterogeneous fleet
that overrides all three, independently, per agent:

  - A city van, dispatched from "depot_1", left at its defaults (the
    default FreightAgent.driving_cycle, cadc_freight(); no station-kind
    restriction -- can use any station in the pool).
  - A long-haul truck, dispatched from "depot_2", LINKED to its own custom
    driving cycle (a faster, more highway-like profile than the urban-ish
    default -- appropriate for the longer legs a bigger vehicle typically
    covers) AND linked to fast chargers only (a long-haul truck wouldn't
    stop for a slow overnight charger mid-route).

As the fleet grows during generation, agents are drawn round-robin from
this pool; each agent keeps its own overrides regardless of how many
copies get dispatched.

Run: python examples/06_custom_fleet_and_depots.py
"""

from evrpgen import (
    ChargingStation,
    DrivingCycle,
    FreightAgent,
    InstanceMaker,
    LoadCapacityModel,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)


def main() -> None:
    # location/node_idx are placeholders here: InstanceMaker overwrites them
    # with the assigned depot's actual location during generation.
    van = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        cost_dispatch=50.0,
        cost_per_km_opr=1.1,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=400.0),
        # driving_cycle left unset: FreightAgent fills it with its own
        # default, cadc_freight(), at construction (unlike PassengerAgent,
        # which stays None and tracks whichever cycle is nominal for the
        # instance -- see examples/07_driving_cycles.py).
    )

    truck = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        mass_no_load=7_000.0,
        battery_capacity_kWh=210.0,
        cost_dispatch=120.0,
        cost_per_km_opr=1.9,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=2_000.0),
        # a real per-agent override: this one truck drives faster/more
        # highway-like than the fleet's nominal cycle.
        driving_cycle=DrivingCycle.constant(22.0),
    )

    agent_pool = [(van, "depot_1"), (truck, "depot_2")]

    # A maker must be bound to a context to use link_agent_stations (a
    # link only makes sense once the expected agent/request shape is fixed).
    maker = InstanceMaker(seed=5, context=ProblemContext.VRPB)

    # link_agent_stations validates against each *registered class's*
    # default kind (e.g., ChargingStation's own "charging") -- it cannot know
    # about "fast"/"slow" here, since those are just custom kind= values on
    # otherwise-ordinary ChargingStation instances, not a distinct
    # registered class. For a kind you've customized per instance like
    # this, set compatible_station_kinds directly instead -- equally valid,
    # just without the registered-kind validation as a safety net.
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
        stress=ScenarioStress.NORMAL,
        nr_depots=2,
        agent_pool=agent_pool,
        station_pool=station_pool,
    )
    instance.solution.validate_solution_feasibility()

    print(f"Generated scenario: {instance.scenario.spec.name}")
    fleet_default_sig = DrivingCycle.cadc_freight().signature()
    for a_name, agent in instance.scenario.agents.items():
        cycle_note = (
            "fleet default (cadc_freight)"
            if agent.driving_cycle.signature() == fleet_default_sig
            else "own custom cycle"
        )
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
