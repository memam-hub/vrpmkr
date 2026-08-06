"""
Example 07: driving cycles.

evrpgen ships three driving-cycle presets:
  - DrivingCycle.cadc_urban(): CADC-based, passenger cars (the DARP-like
    default -- PassengerAgent has no cycle of its own, so it always tracks
    whichever cycle is nominal for the instance).
  - DrivingCycle.cadc_freight(): CADC-based, light-duty urban delivery
    vehicles (e.g., an e-Crafter-like van) -- shares cadc_urban()'s speed
    bands and anchor distances (same ~60 km/h ceiling), but weighted toward
    lower speeds at every anchor, reflecting more frequent stops and
    load-discouraged acceleration. FreightAgent's own default, set
    automatically unless overridden.
  - DrivingCycle.constant(speed_m_s): a single constant speed for all distances.

This example compares travel times for the same set of distances under all
three, shows how to override the nominal cycle for a whole instance
(generate_one's driving_cycle= parameter), and -- the newer capability --
how to link a *specific* agent to its own cycle, distinct from every other
agent's. Request time windows are always sized against the nominal cycle
regardless of any agent's own link, so a linked agent's SoC/scheduling
compatibility is checked at generation time like any other agent-specific
constraint, not baked into how requests were generated.

Run: python examples/07_driving_cycles.py
"""

from evrpgen import (
    DrivingCycle,
    FreightAgent,
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)


def main() -> None:
    profiles = {
        "cadc_urban (passenger)": DrivingCycle.cadc_urban(),
        "cadc_freight (freight)": DrivingCycle.cadc_freight(),
        "constant 10 m/s": DrivingCycle.constant(10.0),
    }
    distances_m = [500, 2_000, 10_000, 30_000]

    print("Travel time (minutes) by distance and cycle:")
    header = "distance (m)".rjust(14) + "".join(f"{name:>24}" for name in profiles)
    print(header)
    for d in distances_m:
        row = f"{d:>14}"
        for profile in profiles.values():
            row += f"{profile.time_from_dist(d):>24.1f}"
        print(row)

    # Override the context default (cadc_freight for VRPB) for the whole
    # instance -- every agent without its own link tracks this instead.
    maker = InstanceMaker(seed=1)
    instance = maker.generate_one(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        driving_cycle=DrivingCycle.constant(8.0),
    )
    instance.solution.validate_solution_feasibility()
    print(
        f"\nGenerated {instance.scenario.spec.name} with a constant 8 m/s nominal cycle."
    )

    # Link one specific agent to its own cycle, e.g., a slower urban delivery
    # trike among an otherwise-standard freight fleet. Every other agent in
    # the pool keeps the default cadc_freight() cycle; this one alone gets
    # its own -- BaseAgent.driving_cycle is None (= "track the nominal
    # cycle") unless explicitly given, so linking is just constructing the
    # agent with a value already set.
    trike = FreightAgent(
        location=(0.0, 0.0), node_idx=0, driving_cycle=DrivingCycle.constant(4.0)
    )
    standard_van = FreightAgent(
        location=(0.0, 0.0), node_idx=0
    )  # default cadc_freight()
    maker2 = InstanceMaker(seed=1)
    instance2 = maker2.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        agent_pool=[(trike, "depot_1"), (standard_van, "depot_1")],
    )
    instance2.solution.validate_solution_feasibility()
    print(
        f"\nGenerated {instance2.scenario.spec.name} with a mixed fleet: "
        "one agent linked to its own (slower) cycle, the rest on the default."
    )


if __name__ == "__main__":
    main()
