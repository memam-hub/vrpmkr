"""
Example 17: basic problems, without energy, streets, or time windows.

Everything that makes an instance detailed can be left out, at any size and for every
problem context:

    1. No energy: agents with EnergyConsumptionModel.none(), and no stations
       (station_pool=[]).
    2. No streets: the default. Agents drive in straight lines (Euclidean distance).
    3. No changes of speed: DrivingCycle.constant().
    4. No time windows: InstanceMaker.freight_window_share = 0. To keep them as hard
       windows, use ScenarioLimits(max_delay_min=0.0).

The result is the capacitated vehicle routing problem. Loads, service times, and the
length of a shift still apply.

Run: python examples/17_basic_problems.py
"""

import math
from pathlib import Path

from vrpmkr import (
    DrivingCycle,
    EnergyConsumptionModel,
    FreightAgent,
    InstanceMaker,
    PassengerAgent,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output" / "17_basic"
SPEED_M_S = 10.0
START = {"location": (0.0, 0.0), "node_idx": 0}  # moved to the depot by the generator


def _report(instance: ProblemInstance) -> None:
    """Check that distances, times, and energy are as simple as they should be."""
    instance.solution.validate_solution_feasibility()
    scenario = instance.scenario
    for a_name, journey in instance.solution.agent_journeys.items():
        for before, after in zip(journey.nodes, journey.nodes[1:]):
            distance_m = math.dist(before.location, after.location)
            time_min = distance_m / SPEED_M_S / 60
            found = scenario.network.time(before.name, after.name, a_name)
            assert math.isclose(found, time_min, abs_tol=1e-9)
            assert after.soc_arr == before.soc_dep, "nothing uses energy"
    print(
        f"{scenario.spec.name}: {len(scenario.requests)} requests, "
        f"{len(scenario.agents)} agents, {len(scenario.stations)} stations"
    )


def main() -> None:
    maker = InstanceMaker(seed=17)
    maker.freight_window_share = 0.0

    van = FreightAgent(**START, discharge_model_in=EnergyConsumptionModel.none())
    for size in (ScenarioSize.S, ScenarioSize.M, ScenarioSize.L):
        instance = maker.generate_one(
            size=size,
            type=ScenarioType.RANDOM,
            arrival=ScenarioArrival.INCREASING,
            timing=ScenarioTiming.LOOSE,
            context=ProblemContext.VRPL,
            agent_pool=[(van, "depot_1")],
            station_pool=[],
            driving_cycle=DrivingCycle.constant(SPEED_M_S),
        )
        _report(instance)
    instance.solution.plot_routes(show=False, outfile=str(OUTDIR / "routes.png"))

    # rides always have time windows; here they are hard
    shuttle = PassengerAgent(**START, discharge_model_in=EnergyConsumptionModel.none())
    rides = maker.generate_one(
        size=ScenarioSize.M,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        context=ProblemContext.DARP,
        agent_pool=[(shuttle, "depot_1")],
        station_pool=[],
        driving_cycle=DrivingCycle.constant(SPEED_M_S),
        limits=ScenarioLimits(max_delay_min=0.0),
    )
    _report(rides)


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    main()
