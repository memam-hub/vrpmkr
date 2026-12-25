"""
Unit tests for InstanceMaker.sample_requests/sample_agents/sample_depots, called
directly (not through generate_one), and custom_counts validation.
"""

import pytest

from vrpmkr import (
    FreightAgent,
    FreightRequest,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
)
from vrpmkr.network import DrivingCycle

pytestmark = pytest.mark.unit


class TestSampleRequests:
    @pytest.mark.parametrize(
        "context,expected_check",
        [
            (ProblemContext.VRPB, lambda r: r.is_pickup_only),
            (ProblemContext.VRPL, lambda r: r.is_delivery_only),
            (ProblemContext.VRPMDP, lambda r: r.is_mixed),
        ],
    )
    def test_stop_policy_is_respected(self, maker, context, expected_check) -> None:
        requests = maker.sample_requests(
            20,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            DrivingCycle.cadc_freight(),
            context,
        )
        assert len(requests) == 20
        assert all(expected_check(r) for r in requests.values())

    def test_any_policy_never_makes_earliest_stop_delivery_only(self, maker) -> None:
        for seed in range(20):
            maker._rng.seed(seed)
            requests = maker.sample_requests(
                10,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                DrivingCycle.cadc_freight(),
                ProblemContext.VRPPD,
            )
            earliest = min(requests.values(), key=lambda r: r.tw_early)
            assert not earliest.is_delivery_only

    def test_passenger_requests_have_consistent_time_windows(self, maker) -> None:
        requests = maker.sample_requests(
            10,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            DrivingCycle.cadc_urban(),
            ProblemContext.DARP,
        )
        assert len(requests) == 10
        assert all(isinstance(r, PassengerRequest) for r in requests.values())
        for r in requests.values():
            assert r.tw_pickup_early <= r.tw_pickup_late <= r.tw_delivery_early
            assert r.tw_delivery_early <= r.tw_delivery_late

    def test_freight_requests_are_freight_request_instances(self, maker) -> None:
        requests = maker.sample_requests(
            5,
            ScenarioArrival.OVERLAPPING,
            ScenarioTiming.TIGHT,
            DrivingCycle.cadc_freight(),
            ProblemContext.VRPB,
        )
        assert all(isinstance(r, FreightRequest) for r in requests.values())


class TestSampleAgents:
    def test_default_pool_uses_one_agent_per_depot_round_robin(self, maker) -> None:
        depots = maker.sample_depots(2)
        agents = maker.sample_agents(4, depots, ProblemContext.VRPB)
        assert len(agents) == 4
        depot_names_used = {a.depot_name for a in agents.values()}
        assert depot_names_used == set(depots)
        assert all(isinstance(a, FreightAgent) for a in agents.values())

    def test_custom_agent_pool_is_cycled(self, maker) -> None:
        depots = maker.sample_depots(2)
        van = FreightAgent(location=(0.0, 0.0), node_idx=0, cost_dispatch=1.0)
        truck = FreightAgent(location=(0.0, 0.0), node_idx=0, cost_dispatch=2.0)
        depot_names = list(depots)
        pool = [(van, depot_names[0]), (truck, depot_names[1])]
        agents = maker.sample_agents(4, depots, ProblemContext.VRPB, agent_pool=pool)
        costs = [a.cost_dispatch for a in agents.values()]
        assert costs == [1.0, 2.0, 1.0, 2.0]

    def test_initial_charge_sets_the_starting_soc(self, maker) -> None:
        depots = maker.sample_depots(1)
        agents = maker.sample_agents(20, depots, ProblemContext.DARP)
        assert all(0.8 <= a.soc_beg <= 1.0 for a in agents.values())
        maker.initial_charge = (0.3, 0.35)
        agents = maker.sample_agents(20, depots, ProblemContext.DARP)
        assert all(0.3 <= a.soc_beg <= 0.35 for a in agents.values())
        assert len({a.soc_beg for a in agents.values()}) == 20

    @pytest.mark.parametrize("value", [(0.5, 0.4), (-0.1, 0.5), (0.5, 1.1)])
    def test_invalid_initial_charge_is_rejected(self, maker, value) -> None:
        with pytest.raises(ValueError, match="initial_charge"):
            maker.initial_charge = value

    def test_passenger_context_uses_passenger_agent(self, maker) -> None:
        depots = maker.sample_depots(1)
        agents = maker.sample_agents(2, depots, ProblemContext.DARP)
        assert all(isinstance(a, PassengerAgent) for a in agents.values())


class TestSampleStations:
    def test_zero_is_valid_and_returns_empty_dict(self, maker) -> None:
        assert maker.sample_stations(0) == {}

    def test_negative_raises(self, maker) -> None:
        with pytest.raises(ValueError):
            maker.sample_stations(-1)


class TestSampleDepots:
    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_produces_exactly_n_depots(self, maker, n) -> None:
        depots = maker.sample_depots(n)
        assert len(depots) == n


class TestCustomCounts:
    def test_custom_counts_required_for_custom_size(self, maker) -> None:
        with pytest.raises(ValueError):
            maker.generate_one(
                ScenarioSize.CUSTOM,
                "R",
                "I",
                "L",
                "N",
                seed=1,
            )

    def test_custom_counts_rejects_extra_size(self, maker) -> None:
        with pytest.raises(ValueError):
            maker._validate_custom_counts(
                ScenarioSize.S,
                {"max_agents": 1, "requests": 1, "stations": 1, "duplicates": 0},
            )

    def test_custom_counts_rejects_missing_keys(self, maker) -> None:
        with pytest.raises(ValueError):
            maker._validate_custom_counts(
                ScenarioSize.CUSTOM,
                {"max_agents": 1, "requests": 1},
            )

    def test_custom_counts_rejects_insufficient_cs_copies(self, maker) -> None:
        with pytest.raises(ValueError):
            maker._validate_custom_counts(
                ScenarioSize.CUSTOM,
                {"max_agents": 10, "requests": 5, "stations": 1, "duplicates": 0},
            )
