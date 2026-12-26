"""
Unit tests for InstanceMaker.sample_requests/sample_agents/sample_depots, called
directly (not through generate_one), and custom_counts validation.
"""

import itertools
import math

import pytest

from vrpmkr import (
    FreightAgent,
    FreightRequest,
    InstanceGenerationError,
    PassengerRequest,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
)
from vrpmkr.driving_cycles import DrivingCycle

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
            DrivingCycle.wltc(),
            context,
        )
        assert len(requests) == 20
        assert all(isinstance(r, FreightRequest) for r in requests.values())
        assert all(expected_check(r) for r in requests.values())

    def test_any_policy_never_makes_earliest_stop_delivery_only(self, maker) -> None:
        for seed in range(20):
            maker._rng.seed(seed)
            requests = maker.sample_requests(
                10,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                DrivingCycle.wltc(),
                ProblemContext.VRPPD,
            )
            earliest = min(requests.values(), key=lambda r: r.tw_early)
            assert not earliest.is_delivery_only

    def test_passenger_requests_have_consistent_time_windows(self, maker) -> None:
        requests = maker.sample_requests(
            10,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            DrivingCycle.wltc(),
            ProblemContext.DARP,
        )
        assert len(requests) == 10
        assert all(isinstance(r, PassengerRequest) for r in requests.values())
        for r in requests.values():
            assert r.tw_pickup_early <= r.tw_pickup_late <= r.tw_delivery_early
            assert r.tw_delivery_early <= r.tw_delivery_late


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


class TestSampleStations:
    def test_zero_is_valid_and_returns_empty_dict(self, maker) -> None:
        assert maker.sample_stations(0) == {}

    def test_negative_raises(self, maker) -> None:
        with pytest.raises(ValueError):
            maker.sample_stations(-1)

    @pytest.mark.parametrize(
        ("nr", "blocks_apart"), [(9, 4), (10, 3), (21, 2), (100, 1)]
    )
    def test_many_stations_move_closer_together(self, maker, nr, blocks_apart) -> None:
        stations = maker.sample_stations(nr).values()
        blocks = [[int(value // 1_000) for value in s.location] for s in stations]
        assert len(blocks) == nr
        gaps = [math.dist(a, b) for a, b in itertools.combinations(blocks, 2)]
        assert min(gaps) >= blocks_apart

    def test_more_stations_than_blocks_raise(self, maker) -> None:
        with pytest.raises(InstanceGenerationError, match="do not fit"):
            maker.sample_stations(101)


class TestSampleDepots:
    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_produces_exactly_n_depots(self, maker, n) -> None:
        depots = maker.sample_depots(n)
        assert len(depots) == n


class TestCustomCounts:
    def test_custom_size_needs_counts(self, maker) -> None:
        with pytest.raises(ValueError):
            maker.generate_one(
                ScenarioSize.CUSTOM,
                "R",
                "I",
                "L",
                "N",
                seed=1,
            )

    @pytest.mark.parametrize(
        ("size", "changes"),
        [
            (ScenarioSize.S, {}),  # only for custom sizes
            (ScenarioSize.CUSTOM, {"stations": None}),  # missing
            (ScenarioSize.CUSTOM, {"max_agents": 10}),  # too few copies of the station
        ],
    )
    def test_invalid_counts_are_rejected(self, maker, size, changes) -> None:
        counts = {"max_agents": 1, "requests": 5, "stations": 1, "duplicates": 0}
        counts = {k: v for k, v in (counts | changes).items() if v is not None}
        with pytest.raises(ValueError):
            maker._validate_custom_counts(size, counts)
