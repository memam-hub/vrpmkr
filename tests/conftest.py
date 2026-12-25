"""conftest.py: Shared fixtures for the vrpmkr test suite.

Hand-built scenario fixtures (`passenger_scenario`, `freight_scenario`) are built
directly from `vrpmkr.core`/`network`/`instance` constructors -- not via
`InstanceMaker` -- so unit tests have full control over exact field values,
including deliberately-infeasible ones.
"""

from __future__ import annotations

import matplotlib
import pytest

matplotlib.use("Agg")  # headless plotting for the whole test session

from vrpmkr import (
    ChargingStation,
    DepotNode,
    FreightAgent,
    FreightRequest,
    InstanceMaker,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
    RoadClass,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioTiming,
    ScenarioType,
    Street,
    StreetMap,
)
from vrpmkr.driving_cycles import DrivingCycle
from vrpmkr.network import Network


def _spec(context: ProblemContext) -> ScenarioSpec:
    return ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        index=1,
        seed=1,
        context=context,
    )


@pytest.fixture
def town() -> StreetMap:
    r"""
    A small street map. The street at the top is one-way, from 2 to 3.

        3 <--50--- 2      0 to 1: 6 km at 50 km/h (7.2 min), or
        |          |              10 km at 120 km/h on the highway (5 min)
        30  4      30     0 to 3: 6 km at 30 km/h (12 min)
        | /   \    |     1 to 2: 6 km at 30 km/h (12 min)
        0 ---50--- 1      2 to 3: 6 km at 50 km/h (7.2 min)
    """
    highway = RoadClass.HIGHWAY
    return StreetMap(
        crossings=[
            (0.0, 0.0),
            (6000.0, 0.0),
            (6000.0, 6000.0),
            (0.0, 6000.0),
            (3000.0, 4000.0),
        ],
        streets=[
            Street(0, 1, 50.0),
            Street(1, 2, 30.0),
            Street(2, 3, 50.0, one_way=True),
            Street(3, 0, 30.0),
            Street(0, 4, 120.0, highway),
            Street(4, 1, 120.0, highway),
        ],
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
        driving_cycle=DrivingCycle.wltc(),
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
        driving_cycle=DrivingCycle.wltc(),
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
    mirroring the dummy routes of ConstructiveHeuristic, for white-box journey
    unit tests that Do not need the full constructive heuristic.
    """
    from vrpmkr import BaseJourney, FinalSolutionNode, InitialSolutionNode
    from vrpmkr.network import NodeType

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
