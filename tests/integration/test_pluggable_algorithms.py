"""Integration tests: custom solution algorithms through ProblemInstance.solve_with."""

import json

import pytest

from vrpmkr import (
    ConstructiveHeuristic,
    InstanceCompatibilityError,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    SolutionAlgorithm,
    SolutionFeasibilityError,
    SolutionInfo,
    SolutionStatus,
)

pytestmark = pytest.mark.integration


def _instance(
    context: ProblemContext, initial_charge: tuple[float, float] = (0.8, 1.0)
) -> ProblemInstance:
    maker = InstanceMaker(seed=2)
    maker.initial_charge = initial_charge
    return maker.generate_one(
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
        context=context,
    )


class Replay(SolutionAlgorithm):
    """Returns given routes, by node names only."""

    name = "Replay"

    def __init__(self, routes: dict[str, list[str]]) -> None:
        self.routes = routes

    def solve(self, scenario: ProblemScenario) -> ProblemSolution:
        return ProblemSolution.from_routes(scenario, self.routes)


def _routes(instance: ProblemInstance) -> dict[str, list[str]]:
    journeys = instance.solution.agent_journeys
    return {a_name: journey.route[1:-1] for a_name, journey in journeys.items()}


@pytest.mark.parametrize("initial_charge", [(0.8, 1.0), (0.3, 0.35)])
@pytest.mark.parametrize("context", list(ProblemContext))
def test_routes_alone_reproduce_the_built_in_solution(context, initial_charge) -> None:
    """from_routes picks the same departure times, loads, and charges as the built-in
    heuristic, so that algorithms are compared on equal terms."""
    instance = _instance(context, initial_charge)
    expected = instance.solution
    scenario_before = instance.scenario.to_dict()
    solution = instance.solve_with(Replay(_routes(instance)))

    assert instance.solution is solution
    assert instance.scenario.to_dict() == scenario_before
    info = solution.solution_info
    assert info.solver_name == "Replay"
    assert info.status == SolutionStatus.FEASIBLE
    assert info.solution_time > 0.0
    assert info.objective == pytest.approx(expected.solution_info.objective)
    for a_name, journey in solution.agent_journeys.items():
        for node, other in zip(
            journey.nodes, expected.agent_journeys[a_name].nodes, strict=True
        ):
            for key in ("t_arr", "t_dep", "load_arr", "load_dep", "soc_arr", "soc_dep"):
                assert getattr(node, key) == pytest.approx(getattr(other, key))


def test_solution_of_a_custom_algorithm_survives_json(tmp_path) -> None:
    instance = _instance(ProblemContext.VRPL)
    instance.solve_with(Replay(_routes(instance)))
    loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "instance.json"))
    assert json.dumps(loaded.to_dict()) == json.dumps(instance.to_dict())


def test_built_in_algorithm_runs_like_any_other() -> None:
    instance = _instance(ProblemContext.DARP)
    objective = instance.solution.solution_info.objective
    solution = instance.solve_with(ConstructiveHeuristic())
    assert solution.solution_info.solver_name == "Constructive"
    assert solution.solution_info.objective == pytest.approx(objective)


def test_infeasible_result_is_rejected_and_the_old_solution_kept() -> None:
    instance = _instance(ProblemContext.VRPB)
    before = instance.solution
    with pytest.raises(SolutionFeasibilityError):
        instance.solve_with(Replay({}))  # serves nothing
    assert instance.solution is before


def test_unsupported_scenario_is_rejected() -> None:
    class PassengersOnly(Replay):
        def supports(self, scenario: ProblemScenario) -> bool:
            return scenario.spec.context == ProblemContext.DARP

    with pytest.raises(InstanceCompatibilityError, match="does not support"):
        _instance(ProblemContext.VRPB).solve_with(PassengersOnly({}))


def test_solution_to_another_scenario_is_rejected() -> None:
    other = _instance(ProblemContext.VRPB)

    class WrongScenario(Replay):
        def solve(self, scenario: ProblemScenario) -> ProblemSolution:
            return other.solution

    with pytest.raises(InstanceCompatibilityError, match="another scenario"):
        _instance(ProblemContext.VRPB).solve_with(WrongScenario({}))


def test_objective_is_recomputed_but_solver_details_are_kept() -> None:
    instance = _instance(ProblemContext.VRPB)
    routes = _routes(instance)

    class Optimistic(Replay):
        def solve(self, scenario: ProblemScenario) -> ProblemSolution:
            solution = super().solve(scenario)
            solution.solution_info = SolutionInfo(
                status=SolutionStatus.OPTIMAL, objective=0.0, lower_bound=1.0
            )
            return solution

    info = instance.solve_with(Optimistic(routes)).solution_info
    assert info.objective > 1.0
    assert info.status == SolutionStatus.OPTIMAL
    assert info.lower_bound == 1.0
