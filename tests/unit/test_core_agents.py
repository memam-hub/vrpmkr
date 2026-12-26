"""Unit tests for the agents and their load model."""

import pytest
from conftest import ORIGIN

from vrpmkr import (
    AgentKind,
    EnergyConsumptionModel,
    FreightAgent,
    LoadCapacityModel,
    PassengerAgent,
    registry,
)

pytestmark = pytest.mark.unit


class TestAgents:
    def test_passenger_defaults(self) -> None:
        agent = PassengerAgent(**ORIGIN)
        assert (agent.load_model.min_load, agent.load_model.max_load) == (0.0, 6.0)
        assert agent.battery_capacity_kWh == 77.0
        assert agent.mass_no_load == 2500.0
        assert agent.max_shift_h == 8.0
        assert agent.KIND == AgentKind.PASSENGER
        assert agent.LOAD_UNIT_LABEL == "passengers"

    def test_freight_defaults(self) -> None:
        agent = FreightAgent(**ORIGIN)
        assert agent.load_model.max_load == 1_200.0
        assert agent.battery_capacity_kWh == 120.0
        assert agent.mass_no_load == 3000.0
        assert agent.KIND == AgentKind.FREIGHT
        assert agent.LOAD_UNIT_LABEL == "kg"

    def test_given_models_replace_the_defaults(self) -> None:
        agent = FreightAgent(
            **ORIGIN,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=500.0),
            discharge_model_in=EnergyConsumptionModel(
                mass_no_load=9000.0, battery_capacity_kWh=300.0
            ),
        )
        assert agent.load_model.max_load == 500.0
        assert agent.discharge_model.mass_no_load == agent.mass_no_load == 9000.0
        assert agent.battery_capacity_kWh == 300.0

    @pytest.mark.parametrize("agent_class", [PassengerAgent, FreightAgent])
    def test_dict_round_trip(self, agent_class) -> None:
        agent = agent_class(
            location=(1.0, 2.0), node_idx=3, depot_name="depot_2", max_shift_h=6.0
        )
        data = agent.to_dict()
        assert data["kind"] == agent_class.KIND
        assert data["agent_type"] == agent_class.AGENT_TYPE
        loaded = registry.agent_from_dict(data)
        assert type(loaded) is agent_class
        assert loaded.to_dict() == data

    @pytest.mark.parametrize(
        "values", [{"max_shift_h": -1.0}, {"soc_min": 1.5}], ids=str
    )
    def test_invalid_values_raise(self, values) -> None:
        with pytest.raises(ValueError):
            PassengerAgent(**ORIGIN, **values)

    def test_make_name(self) -> None:
        assert PassengerAgent.make_name(2) == "agent_2"


class TestLoadCapacityModel:
    @pytest.mark.parametrize(
        ("load", "expected"),
        [(0.0, True), (4.0, True), (8.0, True), (8.0001, False), (-0.0001, False)],
    )
    def test_can_carry(self, load, expected) -> None:
        assert LoadCapacityModel().can_carry(load) is expected

    @pytest.mark.parametrize("limits", [(10.0, 5.0), (-1.0, 5.0)])
    def test_invalid_limits_raise(self, limits) -> None:
        with pytest.raises(ValueError):
            LoadCapacityModel(*limits)

    def test_dict_round_trip(self) -> None:
        model = LoadCapacityModel(min_load=1.0, max_load=500.0)
        assert LoadCapacityModel.from_dict(model.to_dict()) == model
