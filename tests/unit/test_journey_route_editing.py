"""Unit tests for building and changing journeys by name (BaseJourney.from_route,
insert_*, remove_*, copy) and for ProblemSolution.from_routes."""

import pytest

from vrpmkr import (
    BaseJourney,
    JourneyFeasibilityError,
    ProblemSolution,
    ScenarioLimits,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def freight_journey(freight_scenario) -> BaseJourney:
    return BaseJourney.from_route(freight_scenario, "agent_1", ["s_1", "s_2"])


@pytest.fixture
def passenger_journey(passenger_scenario) -> BaseJourney:
    # these tests are about positions, also of long shared rides
    passenger_scenario.limits = ScenarioLimits(max_ride_factor=None)
    return BaseJourney.from_route(passenger_scenario, "agent_1", ["p_1", "d_1"])


class TestFromRoute:
    def test_adds_start_and_depot_and_computes_values(self, freight_journey) -> None:
        assert freight_journey.route == ["a_1", "s_1", "s_2", "h_1"]
        assert freight_journey.is_feasible
        assert freight_journey.node(-1).load_arr == 350.0
        assert 0.0 < freight_journey.node(-1).soc_arr < 1.0

    def test_departs_just_in_time_by_default(self, freight_scenario) -> None:
        freight_scenario.freight_request("request_1").tw_early = 100.0
        journey = BaseJourney.from_route(freight_scenario, "agent_1", ["s_1"])
        assert journey.node(0).t_dep > 0.0
        assert journey.node(1).t_arr == pytest.approx(100.0)
        early = BaseJourney.from_route(freight_scenario, "agent_1", ["s_1"], t_dep=0.0)
        assert early.node(1).t_wtg > 0.0

    def test_soc_target_limits_the_charge(self, freight_scenario) -> None:
        journey = BaseJourney.from_route(
            freight_scenario, "agent_1", ["s_1", "f_1_1"], soc_targets={"f_1_1": 0.5}
        )
        # already above the target on arrival: nothing to charge
        assert journey.node(2).soc_dep == journey.node(2).soc_arr

    def test_infeasible_route_is_returned_and_flagged(self, freight_scenario) -> None:
        freight_scenario.freight_request("request_1").load_pickup = 1.0e6
        journey = BaseJourney.from_route(freight_scenario, "agent_1", ["s_1"])
        assert not journey.is_feasible

    @pytest.mark.parametrize(
        "visits",
        [["p_1"], ["d_1"], ["d_1", "p_1"], ["p_1", "d_1", "p_1"], ["h_1"], ["a_2"]],
    )
    def test_malformed_visits_raise(self, passenger_scenario, visits) -> None:
        with pytest.raises(JourneyFeasibilityError):
            BaseJourney.from_route(passenger_scenario, "agent_1", visits)


class TestEditing:
    def test_insert_and_remove_a_freight_request(self, freight_journey) -> None:
        assert freight_journey.insert_request("request_3", 2)
        assert freight_journey.route == ["a_1", "s_1", "s_3", "s_2", "h_1"]
        assert freight_journey.remove_request("request_1")
        assert freight_journey.route == ["a_1", "s_3", "s_2", "h_1"]
        assert freight_journey.assigned_requests == ["request_3", "request_2"]

    @pytest.mark.parametrize(
        ("idx", "delivery_idx", "expected"),
        [
            (-1, None, ["p_1", "d_1", "p_2", "d_2"]),
            (1, None, ["p_2", "d_2", "p_1", "d_1"]),
            (2, 3, ["p_1", "p_2", "d_1", "d_2"]),
            (1, -1, ["p_2", "p_1", "d_1", "d_2"]),
        ],
    )
    def test_insert_a_passenger_request(
        self, passenger_journey, idx, delivery_idx, expected
    ) -> None:
        assert passenger_journey.insert_request("request_2", idx, delivery_idx)
        assert passenger_journey.route[1:-1] == expected

    def test_removing_the_only_ride_empties_the_route(self, passenger_journey) -> None:
        assert not passenger_journey.is_unused
        assert passenger_journey.remove_request("request_1")
        assert passenger_journey.is_unused
        assert passenger_journey.assigned_requests == []

    def test_insert_and_remove_a_station(
        self, freight_scenario, freight_journey
    ) -> None:
        copies = freight_scenario.network.station_copies("station_1")
        assert [n.name for n in copies] == ["f_1_1", "f_2_1"]
        assert freight_journey.insert_station("f_1_1", 2)
        assert freight_journey.visited_stations == ["f_1_1"]
        assert freight_journey.remove_station("f_1_1")
        assert freight_journey.visited_stations == []

    def test_infeasible_edit_leaves_the_journey_unchanged(
        self, freight_scenario, freight_journey
    ) -> None:
        freight_scenario.freight_request("request_3").load_pickup = 1.0e6
        before = freight_journey.to_dict()
        assert not freight_journey.insert_request("request_3", 1)
        assert freight_journey.to_dict() == before

    def test_copy_is_independent(self, freight_journey) -> None:
        other = freight_journey.copy()
        assert other.remove_request("request_1")
        assert "request_1" in freight_journey.assigned_requests

    def test_misuse_raises(self, freight_journey) -> None:
        with pytest.raises(JourneyFeasibilityError):
            freight_journey.insert_request("request_1", 1)  # already served
        with pytest.raises(JourneyFeasibilityError):
            freight_journey.remove_request("request_3")  # not served
        with pytest.raises(JourneyFeasibilityError):
            freight_journey.remove_station("f_1_1")  # not visited
        with pytest.raises(JourneyFeasibilityError):
            freight_journey.insert_station("s_3", 1)  # not a station
        for idx in (0, 4, -4):
            with pytest.raises(IndexError):
                freight_journey.insert_request("request_3", idx)


class TestFromRoutes:
    def test_agents_left_out_stay_unused(self, freight_scenario) -> None:
        solution = ProblemSolution.from_routes(
            freight_scenario, {"agent_1": ["s_1", "s_2", "s_3"]}
        )
        solution.validate_solution_feasibility()
        assert solution.agent_journeys["agent_2"].is_unused
        expected, _, _ = freight_scenario.evaluate_objective(solution.agent_journeys)
        assert solution.solution_info.objective == expected

    def test_unknown_agent_raises(self, freight_scenario) -> None:
        with pytest.raises(ValueError, match="unknown agents"):
            ProblemSolution.from_routes(freight_scenario, {"agent_9": []})


def test_negative_load_is_infeasible_instead_of_an_error(freight_scenario) -> None:
    """Delivering more than is on board must not crash the energy model on the next leg."""
    request = freight_scenario.freight_request("request_1")
    request.load_pickup, request.load_delivery = 0.0, 50.0
    journey = BaseJourney.from_route(
        freight_scenario, "agent_1", ["s_1", "s_2"], load=0.0
    )
    assert not journey.is_feasible


def test_empty_battery_at_a_station_is_infeasible_instead_of_an_error(
    freight_scenario,
) -> None:
    """Reaching a station with less than no charge must not crash the charging model."""
    agent = freight_scenario.agents["agent_1"]
    agent.soc_beg, agent.soc_min = 1.0e-4, 0.0
    journey = BaseJourney.from_route(freight_scenario, "agent_1", ["f_1_1", "s_1"])
    assert not journey.is_feasible
