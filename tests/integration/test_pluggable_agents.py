"""
Integration tests for pluggable agents/stations: context binding, registries,
fully-custom (non-subclassing) agent/station classes, station_pool, and the
percentage-based load ranges.
"""

from __future__ import annotations

import pytest

from evrpgen import (
    AgentKind,
    BaseAgent,
    BaseStation,
    ChargingStation,
    FreightAgent,
    InstanceMaker,
    LoadCapacityModel,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    registry,
)

pytestmark = pytest.mark.integration


class MinimalFreightAgent(BaseAgent):
    """
    A fully independent BaseAgent implementation (does NOT subclass
    FreightAgent/PassengerAgent), to prove custom agents do *not* need
     to subclass the built-ins -- only KIND needs to match.
    """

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
    """A fully independent BaseStation implementation."""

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


class TestContextBinding:
    def test_bound_maker_generate_one_without_context_arg(self) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        instance = maker.generate_one(
            ScenarioSize.XS,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=1,
        )
        instance.solution.validate_solution_feasibility()
        assert instance.scenario.spec.context == ProblemContext.VRPB

    def test_bound_maker_rejects_mismatched_context(self) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        with pytest.raises(ValueError):
            maker.generate_one(
                ScenarioSize.XS,
                ScenarioType.RANDOM,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                ScenarioStress.NORMAL,
                context=ProblemContext.DARP,
                seed=1,
            )

    def test_unbound_maker_still_requires_no_context_binding_features(
        self, maker
    ) -> None:
        with pytest.raises(ValueError):
            maker.register_agent_class("x", FreightAgent)
        with pytest.raises(ValueError):
            maker.register_station_class("x", ChargingStation)


class TestCustomAgentClass:
    def test_generation_with_fully_custom_agent_class(self) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        custom_agent = MinimalFreightAgent(
            location=(0.0, 0.0), node_idx=0, max_load=600.0
        )
        instance = maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=1,
            agent_pool=[(custom_agent, "depot_1")],
        )
        instance.solution.validate_solution_feasibility()
        assert all(
            isinstance(a, MinimalFreightAgent)
            for a in instance.scenario.agents.values()
        )

    def test_custom_agent_json_round_trip_via_maker_registry(self, tmp_path) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        maker.register_agent_class("test_minimal_freight", MinimalFreightAgent)
        custom_agent = MinimalFreightAgent(
            location=(0.0, 0.0), node_idx=0, max_load=600.0
        )
        instance = maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=1,
            agent_pool=[(custom_agent, "depot_1")],
        )
        path = tmp_path / "custom_agent_instance.json"
        instance.to_json(str(path))

        reloaded = maker.load_from_json(str(path))
        reloaded.solution.validate_solution_feasibility()
        assert all(
            isinstance(a, MinimalFreightAgent)
            for a in reloaded.scenario.agents.values()
        )

    def test_unregistered_custom_agent_fails_standalone_reload_with_clear_error(
        self, tmp_path
    ) -> None:
        from evrpgen import ProblemInstance

        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        # deliberately NOT registered on this maker
        custom_agent = MinimalFreightAgent(
            location=(0.0, 0.0), node_idx=0, max_load=600.0
        )
        instance = maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=1,
            agent_pool=[(custom_agent, "depot_1")],
        )
        path = tmp_path / "unregistered.json"
        instance.to_json(str(path))
        with pytest.raises(registry.UnknownAgentTypeError):
            ProblemInstance.from_json(str(path))

    def test_register_agent_class_rejects_wrong_kind(self) -> None:
        from evrpgen import PassengerAgent

        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        with pytest.raises(ValueError):
            maker.register_agent_class("bad", PassengerAgent)


class TestCustomStationAndCompatibility:
    def test_generation_with_custom_station_pool(self) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        station_pool = [
            ChargingStation(location=(0.0, 0.0), node_idx=0),
            MinimalStation(location=(0.0, 0.0), node_idx=0),
        ]
        instance = maker.generate_one(
            ScenarioSize.M,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=1,
            station_pool=station_pool,
        )
        instance.solution.validate_solution_feasibility()
        kinds = {s.STATION_TYPE for s in instance.scenario.stations.values()}
        assert kinds <= {"charging", "test_minimal_station"}

    def test_link_agent_stations_restricts_compatibility(self) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        maker.register_station_class("test_minimal_station", MinimalStation)
        agent = FreightAgent(location=(0.0, 0.0), node_idx=0)
        maker.link_agent_stations(agent, ["charging"])
        assert agent.compatible_station_kinds == ["charging"]

    def test_link_agent_stations_empty_list_means_none_compatible(self) -> None:
        maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
        agent = FreightAgent(location=(0.0, 0.0), node_idx=0)
        maker.link_agent_stations(agent, [])
        assert agent.compatible_station_kinds == []

    def test_compatible_station_kinds_none_means_all(self) -> None:
        agent = FreightAgent(location=(0.0, 0.0), node_idx=0)
        assert agent.compatible_station_kinds is None


class TestPercentageLoadRanges:
    def test_default_pool_loads_scale_with_default_capacity(self, maker) -> None:
        instance = maker.generate_one(
            ScenarioSize.M,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPB,
            seed=1,
        )
        default_max_load = FreightAgent(location=(0.0, 0.0), node_idx=0).max_load
        for request in instance.scenario.requests.values():
            load = max(request.load_pickup, request.load_delivery)
            assert 0.02 * default_max_load <= load <= 0.20 * default_max_load + 1

    def test_small_pool_loads_scale_down(self, maker) -> None:
        small = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=100.0),
        )
        instance = maker.generate_one(
            ScenarioSize.M,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPB,
            seed=1,
            agent_pool=[(small, "depot_1")],
        )
        for request in instance.scenario.requests.values():
            load = max(request.load_pickup, request.load_delivery)
            assert load <= 90.0 + 1  # 90% of 100kg, +1 for rounding

    def test_reference_capacity_is_largest_pool_agent(self, maker) -> None:
        small = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=100.0),
        )
        large = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=1_000.0),
        )
        reference_max_load = max(small.max_load, large.max_load)
        from evrpgen.network import DrivingCycle

        requests = maker.sample_requests(
            20,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            DrivingCycle.cadc_freight(),
            ProblemContext.VRPB,
            reference_max_load,
        )
        loads = [max(r.load_pickup, r.load_delivery) for r in requests.values()]
        # at least one request should exceed the small agent's own capacity,
        # confirming the reference capacity is the *largest* pool agent
        assert max(loads) > 100.0
        assert max(loads) <= 0.90 * reference_max_load + 1
