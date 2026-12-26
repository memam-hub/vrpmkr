"""Shared fixtures and helpers. Test files import the helpers from here."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import matplotlib
import pytest

matplotlib.use("Agg")  # headless plotting for the whole test session

from vrpmkr import (
    BaseAgent,
    BaseJourney,
    BaseRequest,
    BaseStation,
    ChargingStation,
    DepotNode,
    DrivingCycle,
    FinalSolutionNode,
    FreightAgent,
    FreightRequest,
    InitialSolutionNode,
    InstanceMaker,
    Network,
    NodeType,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    RequestSolutionNode,
    RoadClass,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioTiming,
    ScenarioType,
    Street,
    StreetMap,
    TownStyle,
)

ORIGIN: dict[str, Any] = {"location": (0.0, 0.0), "node_idx": 0}


STYLES = {
    "grid_city": TownStyle.grid_city(),
    "old_town": TownStyle.old_town(),
    "small_town": TownStyle.small_town(),
}


@functools.cache
def _make_map(style: TownStyle, seed: int) -> StreetMap:
    return style.make_map(seed)


def town_map(name: str, seed: int = 11, **changes: Any) -> StreetMap:
    """
    Return the map of a town style, with changes to the style. Maps are slow to make, so
    all tests share them and must not change them.
    """
    return _make_map(replace(STYLES[name], **changes), seed)


def make_scenario(
    context: ProblemContext,
    agents: Sequence[BaseAgent],
    requests: Sequence[BaseRequest],
    stations: Sequence[BaseStation] = (),
    depots: Sequence[DepotNode] = (),
    *,
    nr_duplicates: int = 0,
    driving_cycle: DrivingCycle | None = None,
    streets: StreetMap | None = None,
) -> ProblemScenario:
    """
    Build a scenario by hand. Names are agent_1, request_1, and so on. By default, the
    only depot is at the origin, and agents without a depot start there.
    """
    all_agents = {f"agent_{i}": a for i, a in enumerate(agents, start=1)}
    for agent in agents:
        agent.depot_name = agent.depot_name or "depot_1"
    all_requests = {f"request_{i}": r for i, r in enumerate(requests, start=1)}
    all_stations = {f"station_{i}": s for i, s in enumerate(stations, start=1)}
    all_depots = {
        f"depot_{i}": d for i, d in enumerate(depots or [DepotNode(**ORIGIN)], start=1)
    }
    network = Network.from_data(
        all_agents,
        all_requests,
        all_stations,
        all_depots,
        nr_duplicates=nr_duplicates,
        driving_cycle=driving_cycle or DrivingCycle.wltc(),
        streets=streets,
    )
    spec = ScenarioSpec(ScenarioSize.CUSTOM, context=context, label="by_hand")
    return ProblemScenario(
        spec=spec,
        agents=all_agents,
        requests=all_requests,
        stations=all_stations,
        depots=all_depots,
        nr_duplicates=nr_duplicates,
        network=network,
        generation_data=spec.to_dict(),
    )


def generate(
    maker: InstanceMaker,
    size: ScenarioSize = ScenarioSize.S,
    context: ProblemContext | None = None,
    *,
    spatial_type: ScenarioType = ScenarioType.RANDOM,
    **kwargs: Any,
) -> ProblemInstance:
    """Generate an instance with increasing arrivals and loose time windows."""
    return maker.generate_one(
        size,
        spatial_type,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=context,
        **kwargs,
    )


def solution_nodes(
    scenario: ProblemScenario, request: str
) -> list[RequestSolutionNode]:
    """Return new route nodes for a request: one stop, or pickup and delivery."""
    nodes = scenario.network.node_by_creator[request]
    return [
        RequestSolutionNode(
            name=node.name, type=node.type, location=node.location, request_name=request
        )
        for node in (nodes if isinstance(nodes, list) else [nodes])
    ]


def make_empty_journey(scenario: ProblemScenario, agent_name: str) -> BaseJourney:
    """Return a route from the start of an agent straight to its depot."""
    agent = scenario.agents[agent_name]
    begin = scenario.network.single_node(agent_name)
    hub = scenario.network.single_node(agent.depot_name)
    start = InitialSolutionNode(
        name=begin.name,
        type=NodeType.initial,
        location=begin.location,
        soc_arr=agent.soc_beg,
        soc_dep=agent.soc_beg,
    )
    journey = BaseJourney.new(scenario, agent_name, [start])
    journey._append(
        FinalSolutionNode(name=hub.name, type=NodeType.final, location=hub.location)
    )
    return journey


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


@pytest.fixture
def passenger_scenario() -> ProblemScenario:
    """Two rides, two agents, one depot, and one station."""
    return make_scenario(
        ProblemContext.DARP,
        [PassengerAgent(**ORIGIN), PassengerAgent(**ORIGIN)],
        [
            PassengerRequest(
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
            PassengerRequest(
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
        ],
        [ChargingStation(location=(1000.0, 0.0), node_idx=0)],
        nr_duplicates=1,
    )


@pytest.fixture
def freight_scenario() -> ProblemScenario:
    """Three pickups (VRPB), two agents at two depots, and one station."""
    corner = (5000.0, 5000.0)
    stops = [((1000.0, 500.0), 200.0), ((1500.0, -500.0), 150.0)]
    stops.append(((4500.0, 4500.0), 180.0))
    return make_scenario(
        ProblemContext.VRPB,
        [
            FreightAgent(**ORIGIN),
            FreightAgent(location=corner, node_idx=0, depot_name="depot_2"),
        ],
        [
            FreightRequest(
                location=location,
                node_idx=0,
                load_pickup=load,
                service_time_pickup=5.0,
                tw_early=0.0,
                tw_late=200.0,
            )
            for location, load in stops
        ],
        [ChargingStation(location=(2000.0, 2000.0), node_idx=0)],
        [DepotNode(**ORIGIN), DepotNode(location=corner, node_idx=0)],
        nr_duplicates=1,
    )


@pytest.fixture
def maker() -> InstanceMaker:
    """An InstanceMaker with a fixed seed."""
    return InstanceMaker(seed=42)
