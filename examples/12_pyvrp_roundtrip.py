"""
Example 12: PyVRP round trip.

A short round trip demonstrating that instances generated here can be handed
to PyVRP (https://github.com/PyVRP/PyVRP), a state-of-the-art VRP *solver*
(as opposed to this package, which generates instances -- see README.md's
"Related work" section), and that PyVRP's resulting solution can be
converted back into this package's own ProblemSolution format so it can be
validated and plotted with our usual methods:

    1. Generate a medium VRPB (backhaul) scenario.
    2. Convert it to a PyVRP Model (scenario_to_pyvrp_model): one client per
       request, one vehicle type (homogeneous fleet -- a real integration
       with a heterogeneous agent_pool would need one PyVRP vehicle type
       per distinct agent capacity), edges from our own network's distances
       and travel times.
    3. Solve with PyVRP.
    4. Convert the PyVRP solution back (import_pyvrp_solution): each PyVRP
       route becomes a FreightJourney (via BaseJourney.new), attached to
       our ProblemInstance via update_solution.
    5. Validate and plot the imported solution with our own methods.

Important, and worth being upfront about: PyVRP solves a plain capacitated
VRP with time windows -- it has no notion of this package's energy/SoC/
charging-station constraints, since those aren't part of the problem PyVRP
is asked to solve. The imported solution is therefore not guaranteed to be
SoC-feasible under our model, even though it's a perfectly valid, feasible
VRPB solution under PyVRP's own (capacity + time window) constraints. This
example reports validate_solution_feasibility()'s result honestly either
way, rather than assuming success -- extending the conversion to make PyVRP
aware of charging stations is a natural next step, not implemented here.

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

from evrpgen import (
    BaseJourney,
    FinalSolutionNode,
    InitialSolutionNode,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    ProblemSolution,
    RequestSolutionNode,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionFeasibilityError,
    SolutionInfo,
    SolutionStatus,
)
from evrpgen.network import NodeType

OUTDIR = Path(__file__).parent / "output" / "12_pyvrp"


def scenario_to_pyvrp_model(scenario: ProblemScenario) -> tuple[Model, list[str]]:
    """
    Convert a (single-depot, homogeneous-fleet, VRP-like) ProblemScenario
    into a PyVRP Model. Returns the model and the request names in the
    order their PyVRP clients were added (client i's PyVRP index is
    req_names_ordered[i - 1] -- PyVRP numbers clients starting at 1).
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


def import_pyvrp_solution(
    scenario: ProblemScenario, result, req_names_ordered: list[str]
) -> ProblemInstance:
    """
    Convert a PyVRP Result's best solution into a ProblemInstance holding
    this package's own ProblemSolution (one FreightJourney per agent -- see
    BaseJourney.new). PyVRP may use a different number of vehicles than the
    scenario has agents (different algorithms -> different solutions); any
    unused agent gets an empty (initial -> final) journey, same as what
    this package's own constructive heuristic would have done.
    """
    network = scenario.network
    depot_name = next(iter(scenario.depots))
    depot_node = network.node_by_creator[depot_name]

    routes = result.best.routes()
    agent_journeys: dict[str, BaseJourney] = {}
    for route_idx, a_name in enumerate(scenario.agents):
        agent = scenario.agents[a_name]
        a_node = network.node_by_creator[a_name]
        start = InitialSolutionNode(
            name=a_node.name,
            type=NodeType.initial,
            location=a_node.location,
            t_dep=0.0,
            load_dep=0.0,
            soc_dep=agent.soc_beg,
        )
        journey = BaseJourney.new(scenario, a_name, [start])
        if route_idx < len(routes):
            for activity in routes[route_idx]:
                if activity.is_depot():
                    continue
                req_name = req_names_ordered[activity.idx - 1]  # PyVRP is 1-indexed
                r_node = network.node_by_creator[req_name]
                journey._insert_freight_stop(
                    RequestSolutionNode(
                        name=r_node.name,
                        type=NodeType.freight,
                        location=r_node.location,
                        request_name=req_name,
                    ),
                    len(journey._nodes),  # append
                )
        journey._append(
            FinalSolutionNode(
                name=depot_node.name,
                type=NodeType.final,
                location=depot_node.location,
            )
        )
        agent_journeys[a_name] = journey

    solution = ProblemSolution(scenario=scenario, agent_journeys=agent_journeys)
    objective, _, _ = scenario.evaluate_objective(agent_journeys)
    solution.solution_info = SolutionInfo(status=SolutionStatus.FEASIBLE)
    solution.solution_info.objective = objective
    return ProblemInstance(scenario=scenario, solution_in=solution)


def main() -> None:
    maker = InstanceMaker(seed=1)
    generated = maker.generate_one(
        size=ScenarioSize.M,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        seed=1,
    )
    scenario = generated.scenario
    print(f"Generated {scenario.spec.name}: {len(scenario.requests)} requests.")

    model, req_names_ordered = scenario_to_pyvrp_model(scenario)
    result = model.solve(stop=MaxRuntime(3), seed=1, display=False)
    print(
        f"PyVRP solved it with {len(result.best.routes())} routes "
        f"(pyvrp-feasible: {result.is_feasible()}, distance cost: {result.cost()})."
    )

    instance = import_pyvrp_solution(scenario, result, req_names_ordered)
    try:
        instance.solution.validate_solution_feasibility()
        print(
            f"Imported solution IS feasible under our own energy/SoC model "
            f"(objective: {instance.solution.solution_info.objective:.2f})."
        )
    except SolutionFeasibilityError as exc:
        print(
            f"Imported solution is NOT feasible under our own energy/SoC model: "
            f"{exc}\n(expected sometimes -- PyVRP doesn't know about charging "
            f"stations; see this file's module docstring.)"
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
