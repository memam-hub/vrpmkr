"""
Example 12: PyVRP round trip.

PyVRP (https://github.com/PyVRP/PyVRP) is a state-of-the-art VRP *solver*, as opposed
to this package, which generates instances (see GUIDE.md's "Related Work"). This
example plugs it in as a SolutionAlgorithm:

    1. Generate a medium VRPB (backhaul) scenario.
    2. Convert it to a PyVRP Model (scenario_to_pyvrp_model): one client per request,
       one vehicle type (homogeneous fleet -- a heterogeneous agent_pool would need one
       PyVRP vehicle type per distinct agent capacity), edges from our own network's
       distances and travel times.
    3. Solve with PyVRP and return its routes by node name (PyVRPAlgorithm.solve).
    4. ProblemInstance.solve_with validates the result and stores it, so that it can be
       compared and plotted like any other solution.

PyVRP solves a plain capacitated VRP with time windows: it does not know about energy or
charging stations. Its solution can therefore be infeasible here. solve_with then raises,
and the instance keeps its previous solution.

Requires the optional `pyvrp` package (not a dependency of this package):
    pip install pyvrp
    (or: pip install -e ".[examples]" from the repo root)

Run: python examples/12_pyvrp_roundtrip.py
"""

from pathlib import Path

try:
    from pyvrp import Model
    from pyvrp.stop import MaxRuntime
except ImportError as exc:
    raise ImportError(
        "This example requires the optional 'pyvrp' package, which is not "
        "installed and is not a dependency of this package. Install it "
        'with: pip install pyvrp (or: pip install -e ".[examples]" from '
        "the repo root)"
    ) from exc

from vrpmkr import (
    BaseJourney,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionAlgorithm,
    SolutionFeasibilityError,
    SolutionGenerationError,
)

OUTDIR = Path(__file__).parent / "output" / "12_pyvrp"


def scenario_to_pyvrp_model(scenario: ProblemScenario) -> tuple[Model, list[str]]:
    """
    Convert a (single-depot, homogeneous-fleet, VRP-like) ProblemScenario
    into a PyVRP Model. Returns the model and the request names in the
    order their PyVRP clients were added (the client with
    PyVRP index i is req_names_ordered[i]).
    """
    network = scenario.network
    m = Model()

    depot_name, depot = next(iter(scenario.depots.items()))
    depot_node_name = network.node_by_creator[depot_name].name
    depot_location = m.add_location(x=depot.location[0], y=depot.location[1])
    pb_depot = m.add_depot(
        location=depot_location,
        name=depot_node_name,
    )
    node_name_locations = {depot_node_name: depot_location}

    # Homogeneous fleet assumed: one PyVRP vehicle type for every agent.
    # A heterogeneous agent_pool would need one add_vehicle_type call per
    # distinct capacity instead.
    agent = next(iter(scenario.agents.values()))
    m.add_vehicle_type(
        num_available=len(scenario.agents),
        capacity=round(agent.max_load),
        start_depot=pb_depot,
        end_depot=pb_depot,
        # one minute per stop as a margin for the rounded durations below
        shift_duration=int(agent.max_drive_time_h * 60) - len(scenario.requests),
    )

    req_names_ordered = list(scenario.requests.keys())
    for req_name in req_names_ordered:
        request = scenario.requests[req_name]
        request_location = m.add_location(x=request.location[0], y=request.location[1])
        m.add_client(
            location=request_location,
            name=req_name,
            pickup=round(request.load_pickup),
            delivery=round(request.load_delivery),
            service_duration=round(request.service_time),
            tw_early=round(request.tw_early),
            tw_late=round(request.tw_late),
        )
        node_name_locations[network.node_by_creator[req_name].name] = request_location

    for n1, n1_loc in node_name_locations.items():
        for n2, n2_loc in node_name_locations.items():
            m.add_edge(
                frm=n1_loc,
                to=n2_loc,
                distance=round(network.dist(n1, n2)),
                duration=round(network.time(n1, n2)),
            )
    return m, req_names_ordered


class PyVRPAlgorithm(SolutionAlgorithm):
    """PyVRP as a solution algorithm for a single depot and pure pickup stops."""

    name = "PyVRP"

    def __init__(self, max_runtime_s: float, seed: int) -> None:
        self.max_runtime_s = max_runtime_s
        self.seed = seed

    def supports(self, scenario: ProblemScenario) -> bool:
        return (
            scenario.spec.context == ProblemContext.VRPB and len(scenario.depots) == 1
        )

    def solve(self, scenario: ProblemScenario) -> ProblemSolution:
        """
        Solve with PyVRP and return its routes by node name; times, loads, and SoC are
        computed by this package. PyVRP may use fewer vehicles than the scenario has
        agents: the remaining agents stay unused.
        """
        model, req_names_ordered = scenario_to_pyvrp_model(scenario)
        result = model.solve(
            stop=MaxRuntime(self.max_runtime_s), seed=self.seed, display=False
        )
        if not result.is_feasible():
            raise SolutionGenerationError("PyVRP found no feasible solution")
        journeys = {a: BaseJourney.from_route(scenario, a, []) for a in scenario.agents}
        for a_name, route in zip(scenario.agents, result.best.routes(), strict=False):
            visits = [
                scenario.network.single_node(req_names_ordered[activity.idx]).name
                for activity in route
                if not activity.is_depot()
            ]
            # PyVRP may leave later than just in time for the first request, to avoid
            # waiting on the way: keep its departure time
            journeys[a_name] = BaseJourney.from_route(
                scenario, a_name, visits, t_dep=float(route.start_time())
            )
        return ProblemSolution(scenario=scenario, agent_journeys=journeys)


def _report(label: str, instance: ProblemInstance) -> None:
    """Print the objective and the number of used agents."""
    journeys = instance.solution.agent_journeys.values()
    used = sum(not journey.is_unused for journey in journeys)
    objective = instance.solution.solution_info.objective
    print(f"{label}: objective {objective:.2f}, {used} of {len(journeys)} agents used")


def main() -> None:
    maker = InstanceMaker(seed=1)
    instance = maker.generate_one(
        size=ScenarioSize.M,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        seed=1,
    )
    print(f"Generated {instance.scenario.spec.name}.")
    _report("Built-in", instance)
    try:
        instance.solve_with(PyVRPAlgorithm(max_runtime_s=3, seed=1))
        _report("PyVRP", instance)
    except (SolutionGenerationError, SolutionFeasibilityError) as exc:
        print(
            f"No usable PyVRP solution, keeping the built-in one: {exc}\n(expected "
            f"sometimes -- see this file's module docstring.)"
        )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    instance.scenario.plot_network(
        show=False, outfile=str(OUTDIR / "12_pyvrp_network.png")
    )
    instance.solution.plot_routes(
        show=False, outfile=str(OUTDIR / "12_pyvrp_routes.png")
    )
    print(f"Saved plots to {OUTDIR}/")


if __name__ == "__main__":
    main()
