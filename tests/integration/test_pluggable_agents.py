"""Integration tests: own classes of agents and stations, and the loads that they get."""

from __future__ import annotations

import pytest
from conftest import ORIGIN, generate

from vrpmkr import (
    AgentKind,
    BaseAgent,
    BaseStation,
    ChargingStation,
    FreightAgent,
    InstanceMaker,
    LoadCapacityModel,
    PassengerAgent,
    ProblemContext,
    ProblemInstance,
    ScenarioSize,
    registry,
)

pytestmark = pytest.mark.integration


class MinimalFreightAgent(BaseAgent):
    """An agent that is not based on the built-in ones."""

    KIND = AgentKind.FREIGHT
    AGENT_TYPE = "test_minimal_freight"
    LOAD_UNIT_LABEL = "kg"

    def __init__(self, *, max_load: float = 500.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self._max_load = max_load

    def can_carry(self, load: float) -> bool:
        return 0.0 <= load <= self._max_load

    @property
    def max_load(self) -> float:
        return self._max_load

    def energy_per_trip(self, segments, load: float) -> float:
        # trivial constant-per-km model, independent of the built-in physics
        total_dist_m = sum(speed * time_min * 60.0 for speed, time_min in segments)
        return total_dist_m / 500_000.0  # ~500 km full range

    def to_dict(self) -> dict:
        return {**self._base_to_dict(), "max_load": self._max_load}

    @classmethod
    def from_dict(cls, data: dict) -> MinimalFreightAgent:
        data_copy = {k: v for k, v in data.items() if k not in ("agent_type", "kind")}
        return cls(**data_copy)


class MinimalStation(BaseStation):
    """A station that is not based on the built-in ones."""

    STATION_TYPE = "test_minimal_station"
    DEFAULT_KIND = "test_minimal_station"

    def replenish_time(self, resource_start: float, resource_end: float) -> float:
        return max(0.0, (resource_end - resource_start)) * 10.0

    def replenish_value(self, resource_start: float, dwell_time: float) -> float:
        return min(1.0, resource_start + dwell_time / 10.0)

    def to_dict(self) -> dict:
        return self._base_to_dict()

    @classmethod
    def from_dict(cls, data: dict) -> MinimalStation:
        data_copy = {k: v for k, v in data.items() if k not in ("station_type",)}
        return cls(**data_copy)


def _maker() -> InstanceMaker:
    return InstanceMaker(seed=1, context=ProblemContext.VRPB)


class TestContextBinding:
    def test_bound_maker_uses_its_context(self) -> None:
        maker = _maker()
        assert generate(maker).scenario.spec.context == ProblemContext.VRPB
        with pytest.raises(ValueError):
            generate(maker, context=ProblemContext.DARP)

    def test_classes_can_only_be_registered_for_a_context(self, maker) -> None:
        with pytest.raises(ValueError):
            maker.register_agent_class("x", FreightAgent)
        with pytest.raises(ValueError):
            maker.register_station_class("x", ChargingStation)
        with pytest.raises(ValueError):
            _maker().register_agent_class("x", PassengerAgent)  # carries no freight


class TestCustomClasses:
    def test_custom_agent_json_round_trip_via_maker_registry(self, tmp_path) -> None:
        maker = _maker()
        agent = MinimalFreightAgent(**ORIGIN, max_load=600.0)
        instance = generate(maker, agent_pool=[(agent, "depot_1")])
        instance.solution.validate_solution_feasibility()
        path = instance.to_json(tmp_path / "instance.json")
        with pytest.raises(registry.UnknownAgentTypeError):
            ProblemInstance.from_json(path)

        maker.register_agent_class(MinimalFreightAgent.AGENT_TYPE, MinimalFreightAgent)
        loaded = maker.load_from_json(path)
        loaded.solution.validate_solution_feasibility()
        assert {type(a) for a in loaded.scenario.agents.values()} == {
            MinimalFreightAgent
        }

    def test_custom_station_pool(self) -> None:
        pool = [ChargingStation(**ORIGIN), MinimalStation(**ORIGIN)]
        instance = generate(_maker(), ScenarioSize.M, station_pool=pool)
        instance.solution.validate_solution_feasibility()
        found = {type(s) for s in instance.scenario.stations.values()}
        assert found == {ChargingStation, MinimalStation}

    def test_agents_can_be_linked_to_kinds_of_stations(self) -> None:
        agent = FreightAgent(**ORIGIN)
        assert agent.compatible_station_kinds is None  # all
        for kinds in (["charging"], []):
            _maker().link_agent_stations(agent, kinds)
            assert agent.compatible_station_kinds == kinds
        with pytest.raises(ValueError):
            _maker().link_agent_stations(agent, ["nonexistent"])


@pytest.mark.parametrize(
    ("max_loads", "low", "high"),
    [
        ([], 0.02 * 1_200.0, 0.2 * 1_200.0),
        ([100.0], 0.0, 90.0),
        ([100.0, 1_000.0], 0.0, 900.0),
    ],
    ids=["default", "small", "mixed"],
)
def test_loads_scale_with_the_largest_agent(maker, max_loads, low, high) -> None:
    pool = [
        (FreightAgent(**ORIGIN, load_model_in=LoadCapacityModel(0.0, x)), "depot_1")
        for x in max_loads
    ]
    scenario = generate(
        maker, ScenarioSize.M, ProblemContext.VRPB, agent_pool=pool or None
    ).scenario
    loads = [request.peak_load for request in scenario.requests.values()]
    assert low <= min(loads)
    assert max(max_loads[:-1], default=0.0) < max(loads) <= high + 1.0  # rounding
