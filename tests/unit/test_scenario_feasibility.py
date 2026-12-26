"""Unit tests for ProblemScenario.validate_basic_feasibility."""

import pytest
from conftest import ORIGIN, make_scenario

from vrpmkr import (
    ChargingStation,
    FreightAgent,
    FreightRequest,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
    ScenarioFeasibilityError,
)

pytestmark = pytest.mark.unit

STATION = ChargingStation(location=(500.0, 0.0), node_idx=0)


def test_load_that_fits_into_no_agent_raises() -> None:
    ride = PassengerRequest(
        pickup_location=(100.0, 0.0),
        delivery_location=(200.0, 0.0),
        pickup_node_idx=0,
        delivery_node_idx=0,
        load_psg=99,
    )
    with pytest.raises(ScenarioFeasibilityError):
        make_scenario(ProblemContext.DARP, [PassengerAgent(**ORIGIN)], [ride])


def test_agents_without_energy_raise() -> None:
    agent = FreightAgent(**ORIGIN, soc_beg=0.0, soc_min=0.5)
    stop = FreightRequest(location=(1000.0, 0.0), node_idx=0, load_pickup=10.0)
    with pytest.raises(ScenarioFeasibilityError):
        make_scenario(ProblemContext.VRPB, [agent], [stop], [STATION])


def test_parts_can_be_checked_before_building_a_scenario(freight_scenario) -> None:
    """For example, before other software builds a scenario from its own data."""
    parts = (
        freight_scenario.agents,
        freight_scenario.requests,
        freight_scenario.stations,
        freight_scenario.network,
    )
    ProblemScenario.validate_basic_feasibility(*parts)
    freight_scenario.freight_request("request_1").load_pickup = 5_000.0
    with pytest.raises(ScenarioFeasibilityError):
        ProblemScenario.validate_basic_feasibility(*parts)
