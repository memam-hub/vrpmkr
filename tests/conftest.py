"""conftest.py: Shared fixtures for the evrpgen test suite.

Hand-built scenario fixtures (`passenger_scenario`, `freight_scenario`) are built
directly from `evrpgen.core`/`network`/`instance` constructors -- not via
`InstanceMaker` -- so unit tests have full control over exact field values,
including deliberately-infeasible ones.
"""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")  # headless plotting for the whole test session

from evrpgen import (
    ChargingStation,
    DepotNode,
    FreightAgent,
    FreightRequest,
    InstanceMaker,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)
from evrpgen.network import DrivingCycle, Network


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


def make_passenger_scenario() -> ProblemScenario:
    """A small, deterministic, hand-built 2-request DARP scenario."""
    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    agents = {
        "agent_1": PassengerAgent(
            location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
        ),
        "agent_2": PassengerAgent(
            location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
        ),
    }
    requests = {
        "request_1": PassengerRequest(
            pickup_location=(1000.0, 500.0),
            delivery_location=(2000.0, 1000.0),
            pickup_node_idx=0,
            delivery_node_idx=0,
            load_psg=2,
            tw_pickup_early=0.0,
            tw_pickup_late=60.0,
            tw_delivery_early=60.0,
            tw_delivery_late=180.0,
        ),
        "request_2": PassengerRequest(
            pickup_location=(1500.0, -500.0),
            delivery_location=(500.0, -1200.0),
            pickup_node_idx=0,
            delivery_node_idx=0,
            load_psg=1,
            tw_pickup_early=5.0,
            tw_pickup_late=90.0,
            tw_delivery_early=90.0,
            tw_delivery_late=220.0,
        ),
    }
    stations = {"station_1": ChargingStation(location=(1000.0, 0.0), node_idx=0)}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=1,
        driving_cycle=DrivingCycle.cadc_urban(),
    )
    spec = _spec(ProblemContext.DARP)
    return ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=1,
        network=network,
        generation_data=spec.to_dict(),
    )


def make_freight_scenario(
    context: ProblemContext = ProblemContext.VRPB,
) -> ProblemScenario:
    """A small, deterministic, hand-built 2-depot freight scenario (default VRPB:
    pickup-only stops, agents start empty)."""
    depots = {
        "depot_1": DepotNode(location=(0.0, 0.0), node_idx=0),
        "depot_2": DepotNode(location=(5000.0, 5000.0), node_idx=0),
    }
    agents = {
        "agent_1": FreightAgent(location=(0.0, 0.0), node_idx=0, depot_name="depot_1"),
        "agent_2": FreightAgent(
            location=(5000.0, 5000.0), node_idx=0, depot_name="depot_2"
        ),
    }
    requests = {
        "request_1": FreightRequest(
            location=(1000.0, 500.0),
            node_idx=0,
            load_pickup=200.0,
            service_time_pickup=5.0,
            tw_early=0.0,
            tw_late=200.0,
        ),
        "request_2": FreightRequest(
            location=(1500.0, -500.0),
            node_idx=0,
            load_pickup=150.0,
            service_time_pickup=5.0,
            tw_early=0.0,
            tw_late=200.0,
        ),
        "request_3": FreightRequest(
            location=(4500.0, 4500.0),
            node_idx=0,
            load_pickup=180.0,
            service_time_pickup=5.0,
            tw_early=0.0,
            tw_late=200.0,
        ),
    }
    stations = {"station_1": ChargingStation(location=(2000.0, 2000.0), node_idx=0)}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=1,
        driving_cycle=DrivingCycle.cadc_freight(),
    )
    spec = _spec(context)
    return ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=1,
        network=network,
        generation_data=spec.to_dict(),
    )


@pytest.fixture
def passenger_scenario() -> ProblemScenario:
    return make_passenger_scenario()


@pytest.fixture
def freight_scenario() -> ProblemScenario:
    return make_freight_scenario()


@pytest.fixture
def maker() -> InstanceMaker:
    """A default InstanceMaker with a fixed seed."""
    return InstanceMaker(seed=42)


def _make_dummy_journey(scenario: ProblemScenario, agent_name: str):
    """
    Build a minimal [initial -> hub] BaseJourney (PassengerJourney or
    FreightJourney, dispatched via BaseJourney.new) for a given agent,
    mirroring ProblemSolution._build_dummy_routes, for white-box journey
    unit tests that Do not need the full constructive heuristic.
    """
    from evrpgen import BaseJourney, FinalSolutionNode, InitialSolutionNode
    from evrpgen.network import NodeType

    agent = scenario.agents[agent_name]
    a_node = scenario.network.node_by_creator[agent_name]
    start = InitialSolutionNode(
        name=a_node.name,
        type=NodeType.initial,
        location=a_node.location,
        t_arr=0.0,
        t_dep=0.0,
        load_arr=0.0,
        load_dep=0.0,
        soc_arr=agent.soc_beg,
        soc_dep=agent.soc_beg,
    )
    journey = BaseJourney.new(scenario, agent_name, [start])
    hub = scenario.network.node_by_creator[agent.depot_name]
    journey._append(
        FinalSolutionNode(name=hub.name, type=NodeType.final, location=hub.location)
    )
    return journey


@pytest.fixture
def dummy_journey_factory():
    """Fixture form of _make_dummy_journey, so it's usable across test files."""
    return _make_dummy_journey


ALL_CONTEXTS = list(ProblemContext)
