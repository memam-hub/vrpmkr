"""
Unit tests for validate_basic_feasibility and validate_solution_feasibility.

Uses hand-built scenarios (via conftest fixtures and local variants) so specific
violations (SoC, load, time, max_drive_time_h) can be deterministically injected,
rather than relying on the generator to *"happen"* to produce them.
"""

import pytest

from evrpgen import (
    ChargingStation,
    DepotNode,
    FreightAgent,
    FreightRequest,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioFeasibilityError,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionFeasibilityError,
)
from evrpgen.network import DrivingCycle, Network

pytestmark = pytest.mark.unit


def _spec(context: ProblemContext) -> ScenarioSpec:
    return ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        index=1,
        seed=1,
        context=context,
    )


class TestValidateSolutionFeasibilityPositive:
    def test_feasible_passenger_solution_does_not_raise(
        self, passenger_scenario
    ) -> None:
        solution = ProblemSolution(scenario=passenger_scenario)
        solution.build_feasible_solution()
        solution.validate_solution_feasibility()  # should not raise

    def test_feasible_freight_solution_does_not_raise(self, freight_scenario) -> None:
        solution = ProblemSolution(scenario=freight_scenario)
        solution.build_feasible_solution()
        solution.validate_solution_feasibility()  # should not raise


class TestValidateSolutionFeasibilityNegative:
    def test_soc_below_minimum_raises(self, passenger_scenario) -> None:
        solution = ProblemSolution(scenario=passenger_scenario)
        solution.build_feasible_solution()
        journey = next(iter(solution.agent_journeys.values()))
        journey.node(0).soc_arr = -1.0
        journey.node(0).soc_dep = -1.0
        with pytest.raises(SolutionFeasibilityError):
            solution.validate_solution_feasibility()

    def test_load_exceeding_capacity_raises(self, freight_scenario) -> None:
        solution = ProblemSolution(scenario=freight_scenario)
        solution.build_feasible_solution()
        journey = next(j for j in solution.agent_journeys.values() if not j.is_unused)
        journey.node(-2).load_dep = 1.0e9  # far beyond any agent's capacity
        with pytest.raises(SolutionFeasibilityError):
            solution.validate_solution_feasibility()

    def test_exceeding_max_drive_time_raises(self, passenger_scenario) -> None:
        solution = ProblemSolution(scenario=passenger_scenario)
        solution.build_feasible_solution()
        journey = next(iter(solution.agent_journeys.values()))
        agent = passenger_scenario.agents[next(iter(solution.agent_journeys))]
        journey.node(-1).t_arr = (
            journey.node(0).t_dep + agent.max_drive_time_h * 60.0 + 1000.0
        )
        with pytest.raises(SolutionFeasibilityError):
            solution.validate_solution_feasibility()

    def test_unknown_agent_raises(self, passenger_scenario) -> None:
        solution = ProblemSolution(scenario=passenger_scenario)
        solution.build_feasible_solution()
        solution.agent_journeys["ghost_agent"] = next(
            iter(solution.agent_journeys.values())
        )
        with pytest.raises(SolutionFeasibilityError):
            solution.validate_solution_feasibility()


class TestValidateBasicFeasibility:
    def _passenger_scenario_with_incompatible_load(self) -> ProblemScenario:
        depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
        agents = {
            "agent_1": PassengerAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
        }
        requests = {
            "request_1": PassengerRequest(
                pickup_location=(100.0, 0.0),
                delivery_location=(200.0, 0.0),
                pickup_node_idx=0,
                delivery_node_idx=0,
                load_psg=99,  # exceeds every agent's capacity (default max 8)
            )
        }
        stations = {"station_1": ChargingStation(location=(50.0, 0.0), node_idx=0)}
        network = Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=DrivingCycle.cadc_urban(),
        )
        spec = _spec(ProblemContext.DARP)
        return ProblemScenario(
            spec=spec,
            agents=agents,
            requests=requests,
            stations=stations,
            depots=depots,
            nr_duplicates=0,
            network=network,
            generation_data=spec.to_dict(),
        )

    def test_incompatible_load_raises(self) -> None:
        with pytest.raises(ScenarioFeasibilityError):
            self._passenger_scenario_with_incompatible_load()

    def test_unreachable_agent_raises(self) -> None:
        depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
        agents = {
            "agent_1": FreightAgent(
                location=(0.0, 0.0),
                node_idx=0,
                depot_name="depot_1",
                soc_beg=0.0,
                soc_min=0.5,  # already below soc_min at the start: unreachable
            )
        }
        requests = {
            "request_1": FreightRequest(
                location=(1000.0, 0.0),
                node_idx=0,
                load_pickup=10.0,
            )
        }
        stations = {"station_1": ChargingStation(location=(500.0, 0.0), node_idx=0)}
        network = Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=DrivingCycle.cadc_freight(),
        )
        spec = _spec(ProblemContext.VRPB)
        with pytest.raises(ScenarioFeasibilityError):
            ProblemScenario(
                spec=spec,
                agents=agents,
                requests=requests,
                stations=stations,
                depots=depots,
                nr_duplicates=0,
                network=network,
                generation_data=spec.to_dict(),
            )

    def test_feasible_scenarios_do_not_raise(
        self, passenger_scenario, freight_scenario
    ) -> None:
        for scenario in (passenger_scenario, freight_scenario):
            ProblemScenario.validate_basic_feasibility(
                scenario.agents, scenario.requests, scenario.stations, scenario.network
            )

    def test_callable_standalone_without_constructing_a_scenario(self) -> None:
        """
        validate_basic_feasibility is a static method precisely so a
        candidate agents/requests/stations/network combination can be
        checked before committing to building a full ProblemScenario --
        e.g., a pre-flight check for an external solver-integration layer.
        """
        depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
        agents = {
            "agent_1": FreightAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
        }
        feasible_requests = {
            "request_1": FreightRequest(
                location=(1_000.0, 0.0),
                node_idx=0,
                load_pickup=50.0,
                service_time_pickup=1.0,
            )
        }
        infeasible_requests = {
            "request_1": FreightRequest(
                location=(1_000.0, 0.0),
                node_idx=0,
                load_pickup=5_000.0,
                service_time_pickup=1.0,
            )
        }
        stations = {"station_1": ChargingStation(location=(500.0, 0.0), node_idx=0)}
        network = Network.from_data(
            agents,
            feasible_requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=DrivingCycle.cadc_freight(),
        )
        # no ProblemScenario ever gets built in this test
        ProblemScenario.validate_basic_feasibility(
            agents, feasible_requests, stations, network
        )
        with pytest.raises(ScenarioFeasibilityError):
            ProblemScenario.validate_basic_feasibility(
                agents, infeasible_requests, stations, network
            )
