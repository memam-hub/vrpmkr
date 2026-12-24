"""
Unit tests for the hard limits: maximum delay and ride time (ScenarioLimits), and the
maximum shift and cost of an agent, in the journeys and in the solution validator.
"""

import pytest

from vrpmkr import (
    BaseJourney,
    ProblemContext,
    ProblemScenario,
    ProblemSolution,
    ScenarioLimits,
    SolutionFeasibilityError,
)

pytestmark = pytest.mark.unit


def _check(scenario: ProblemScenario, routes: dict[str, list[str]]) -> bool:
    """Whether the journeys are feasible; the validator must agree."""
    solution = ProblemSolution.from_routes(scenario, routes)
    feasible = all(j.is_feasible for j in solution.agent_journeys.values())
    if feasible:
        solution.validate_solution_feasibility()
    else:
        with pytest.raises(SolutionFeasibilityError):
            solution.validate_solution_feasibility()
    return feasible


ALL_FREIGHT = {"agent_1": ["s_1", "s_2", "s_3"]}
ALL_PASSENGERS = {"agent_1": ["p_1", "d_1", "p_2", "d_2"]}


class TestScenarioLimits:
    def test_defaults_per_context(self) -> None:
        for context in ProblemContext:
            limits = ScenarioLimits.default(context)
            expected = 15.0 if context == ProblemContext.DARP else None
            assert limits.max_delay_min == expected
            assert limits.max_ride_factor == 2.5
            assert not limits.has_hard_time_windows

    def test_zero_delay_means_hard_time_windows(self) -> None:
        assert ScenarioLimits(max_delay_min=0.0).has_hard_time_windows

    def test_invalid_values_raise(self) -> None:
        with pytest.raises(ValueError):
            ScenarioLimits(max_delay_min=-1.0)
        with pytest.raises(ValueError):
            ScenarioLimits(max_ride_factor=0.9)

    def test_round_trip(self) -> None:
        limits = ScenarioLimits(max_delay_min=5.0, max_ride_factor=None)
        assert ScenarioLimits.from_dict(limits.to_dict()) == limits


@pytest.mark.parametrize(
    ("max_delay", "feasible"), [(None, True), (11.0, True), (9.0, False), (0.0, False)]
)
def test_maximum_delay(freight_scenario, max_delay, feasible) -> None:
    arrival = freight_scenario.network.time("a_1", "s_1", "agent_1")
    request = freight_scenario.freight_request("request_1")
    request.tw_late = arrival - 10.0 if arrival > 10.0 else 0.0
    late_by = arrival - request.tw_late
    freight_scenario.limits = ScenarioLimits(
        max_delay_min=None if max_delay is None else max_delay * late_by / 10.0
    )
    assert _check(freight_scenario, ALL_FREIGHT) is feasible


class TestRideTime:
    def test_passenger_boards_later_instead_of_waiting_on_board(
        self, passenger_scenario
    ) -> None:
        """The delivery window opens long after the pickup window: with a limit, service
        at the pickup starts later, and the delivery still starts on time."""
        request = passenger_scenario.passenger_request("request_1")
        direct = passenger_scenario.network.time("p_1", "d_1", "agent_1")
        passenger_scenario.limits = ScenarioLimits(max_ride_factor=None)
        free = BaseJourney.from_route(passenger_scenario, "agent_1", ["p_1", "d_1"])
        passenger_scenario.limits = ScenarioLimits(max_ride_factor=2.0)
        limited = BaseJourney.from_route(passenger_scenario, "agent_1", ["p_1", "d_1"])

        def ride_time(journey: BaseJourney) -> float:
            delivery = journey.node(2)
            return delivery.t_arr + delivery.t_wtg - journey.node(1).t_dep

        assert ride_time(free) > 2.0 * direct
        assert limited.is_feasible
        assert ride_time(limited) == pytest.approx(2.0 * direct)
        assert limited.node(2).t_dep == pytest.approx(free.node(2).t_dep)
        assert limited.node(1).t_dly == 0.0
        # the agent leaves the depot later instead of waiting at the pickup
        assert limited.node(0).t_dep > free.node(0).t_dep
        assert limited.node(1).t_wtg == pytest.approx(0.0, abs=1.0e-6)
        start = limited.node(1).t_dep - request.service_time
        assert start <= request.tw_pickup_late

    def test_pickup_is_not_postponed_beyond_its_window(
        self, passenger_scenario
    ) -> None:
        passenger_scenario.passenger_request("request_1").tw_pickup_late = 10.0
        assert not _check(passenger_scenario, ALL_PASSENGERS)
        passenger_scenario.limits = ScenarioLimits(max_ride_factor=None)
        assert _check(passenger_scenario, ALL_PASSENGERS)

    def test_long_detour_is_infeasible(self, passenger_scenario) -> None:
        """Passenger 1 stays on board while passenger 2 is served completely."""
        for r_name in passenger_scenario.requests:
            request = passenger_scenario.passenger_request(r_name)
            request.tw_pickup_early = request.tw_delivery_early = 0.0
        detour = {"agent_1": ["p_1", "p_2", "d_2", "d_1"]}
        assert not _check(passenger_scenario, detour)
        assert _check(passenger_scenario, ALL_PASSENGERS)
        passenger_scenario.limits = ScenarioLimits(max_ride_factor=None)
        assert _check(passenger_scenario, detour)

    def test_an_earlier_infeasibility_is_not_forgotten(
        self, passenger_scenario
    ) -> None:
        """Postponing the pickup of request 2 restarts the propagation behind the late
        visit to request 1, which must still count."""
        passenger_scenario.limits = ScenarioLimits(max_delay_min=0.0)
        assert _check(passenger_scenario, ALL_PASSENGERS)
        passenger_scenario.passenger_request("request_1").tw_pickup_late = 0.0
        assert not _check(passenger_scenario, ALL_PASSENGERS)


class TestAgentLimits:
    def test_maximum_cost_covers_dispatch_operation_and_charging(
        self, freight_scenario
    ) -> None:
        journey = BaseJourney.from_route(
            freight_scenario, "agent_1", ["s_1", "s_2", "s_3"]
        )
        costs = freight_scenario.agent_costs("agent_1", journey.nodes)
        assert costs["dispatch"] == freight_scenario.agents["agent_1"].cost_dispatch
        total = sum(costs.values())
        freight_scenario.agents["agent_1"].max_cost = total + 0.01
        assert _check(freight_scenario, ALL_FREIGHT)
        freight_scenario.agents["agent_1"].max_cost = total - 0.01
        assert not _check(freight_scenario, ALL_FREIGHT)

    def test_delay_penalty_does_not_count_as_cost(self, freight_scenario) -> None:
        journey = BaseJourney.from_route(
            freight_scenario, "agent_1", ["s_1", "s_2", "s_3"]
        )
        total = sum(freight_scenario.agent_costs("agent_1", journey.nodes).values())
        freight_scenario.agents["agent_1"].max_cost = total + 0.01
        for r_name in freight_scenario.requests:
            freight_scenario.freight_request(r_name).tw_late = 0.0
        assert _check(freight_scenario, ALL_FREIGHT)

    def test_maximum_shift(self, freight_scenario) -> None:
        freight_scenario.agents["agent_1"].max_shift_h = 0.1
        assert not _check(freight_scenario, ALL_FREIGHT)

    def test_unused_agent_has_no_dispatch_cost(self, freight_scenario) -> None:
        journey = BaseJourney.from_route(freight_scenario, "agent_1", [])
        assert sum(freight_scenario.agent_costs("agent_1", journey.nodes).values()) == 0

    def test_invalid_maximum_cost_raises(self, freight_scenario) -> None:
        agent = freight_scenario.agents["agent_1"]
        with pytest.raises(ValueError):
            type(agent).from_dict(agent.to_dict() | {"max_cost": 0.0})
