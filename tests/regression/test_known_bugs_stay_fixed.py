"""
Regression tests: one for each bug that was fixed. Each test recreates the condition in
which the bug occurred. Limits on the time and memory for large sizes are in
test_generation_performance_budget.py.
"""

import json

import pytest
from conftest import ORIGIN, generate, make_empty_journey, make_scenario, solution_nodes

from vrpmkr import (
    BaseStation,
    ChargingStation,
    ConstructiveHeuristic,
    DrivingCycle,
    FreightAgent,
    FreightRequest,
    InstanceMaker,
    LoadCapacityModel,
    ObjectiveCostParameters,
    PassengerAgent,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.solvers.constructive import _RouteBuilder

pytestmark = pytest.mark.regression


def test_agent_delays_departure_instead_of_clocking_in_at_zero() -> None:
    """
    The shift starts with the departure. If it started at t = 0, no fleet could serve a
    request late in the day.
    """
    stop = FreightRequest(
        location=(1000.0, 0.0),
        node_idx=0,
        load_pickup=10.0,
        tw_early=480.0,
        tw_late=530.0,
    )
    scenario = make_scenario(
        ProblemContext.VRPB, [FreightAgent(**ORIGIN, max_shift_h=8.0)], [stop]
    )
    solution = ConstructiveHeuristic().solve(scenario)
    solution.validate_solution_feasibility()
    assert solution.agent_journeys["agent_1"].node(0).t_dep > 0.0


def test_largest_fleet_is_tried_even_if_doubling_skips_it() -> None:
    """Doubling tries 1, 2, and 4 agents, but the limit of 3 has to be tried too."""
    result = InstanceMaker._grow_fleet(
        3, lambda n: ("instance", "") if n == 3 else (None, "infeasible")
    )
    assert result == "instance"


def test_fleet_is_not_so_small_that_delays_cost_more_than_an_agent() -> None:
    """
    The smallest feasible fleet here has 2 agents and costs 1,323 euros, of which 995 are
    penalties for delays. With 4 agents, it costs 420 euros.
    """
    settings = (ScenarioType.RANDOM, ScenarioArrival.INCREASING, ScenarioTiming.TIGHT)

    def _fleet_and_cost(cost_dly: float) -> tuple[int, float]:
        instance = InstanceMaker(seed=500).generate_one(
            ScenarioSize.M,
            *settings,
            context=ProblemContext.VRPMDP,
            objective_costs=ObjectiveCostParameters(cost_dly=cost_dly),
        )
        again = InstanceMaker.from_recipe(instance.recipe())
        assert again.scenario.objective_costs.cost_dly == cost_dly
        info = instance.solution.solution_info
        return len(instance.scenario.agents), info.objective

    fleet, cost = _fleet_and_cost(0.625)
    assert fleet == 4
    assert cost < 500.0
    assert _fleet_and_cost(0.0)[0] == 2


@pytest.mark.parametrize("context", [ProblemContext.VRPMDP, ProblemContext.VRPPD])
@pytest.mark.parametrize("size", [ScenarioSize.XS, ScenarioSize.S, ScenarioSize.M])
def test_freight_agent_starts_as_needed_not_empty(context, size) -> None:
    """An agent that starts empty cannot deliver at its first stop."""
    instance = generate(InstanceMaker(seed=1), size, context)
    instance.solution.validate_solution_feasibility()


@pytest.mark.parametrize("max_load", [100.0, 90.0])
def test_agent_takes_the_goods_for_later_stops_along(max_load) -> None:
    """
    With only the goods for its first stop, an agent cannot serve a second stop that
    needs more, and almost every stop needs its own agent.
    """
    stops = [
        FreightRequest(
            location=(1000.0 * i, 0.0),
            node_idx=0,
            load_pickup=10.0,
            load_delivery=load,
            tw_early=60.0 * i,
        )
        for i, load in enumerate((20.0, 50.0, 30.0), start=1)
    ]
    agent = FreightAgent(**ORIGIN, load_model_in=LoadCapacityModel(0.0, max_load))
    scenario = make_scenario(ProblemContext.VRPMDP, [agent], stops)
    solution = ConstructiveHeuristic().solve(scenario)
    solution.validate_solution_feasibility()
    assert (
        solution.agent_journeys["agent_1"].node(0).load_dep == 80.0
    )  # 20 + 50 + 30, minus the two pickups


def test_freight_stop_cannot_deliver_more_than_currently_carried() -> None:
    """
    Delivering 50 kg and picking up 50 kg does not change the load, but an empty agent
    cannot do it, since it delivers first.
    """
    stop = FreightRequest(
        location=(1000.0, 0.0), node_idx=0, load_pickup=50.0, load_delivery=50.0
    )
    scenario = make_scenario(ProblemContext.VRPMDP, [FreightAgent(**ORIGIN)], [stop])
    journey = make_empty_journey(scenario, "agent_1")
    assert not journey._insert_freight_stop(*solution_nodes(scenario, "request_1"), -1)


def test_fleet_too_small_for_a_request_does_not_end_the_attempt() -> None:
    """
    In a mixed fleet, the first agent alone may be too small for a request. A larger
    fleet has to be tried then, instead of a new scenario.
    """
    small, large = (
        FreightAgent(**ORIGIN, load_model_in=LoadCapacityModel(0.0, max_load))
        for max_load in (100.0, 2_000.0)
    )
    instance = generate(
        InstanceMaker(seed=5),
        context=ProblemContext.VRPB,
        nr_depots=2,
        agent_pool=[(small, "depot_1"), (large, "depot_2")],
        max_attempts=1,
    )
    assert max(r.peak_load for r in instance.scenario.requests.values()) > 100.0
    assert len(instance.scenario.agents) > 1


def test_agents_can_be_linked_to_the_default_kind_of_a_station_class() -> None:
    """The kind of a station can differ from the name of its registered class."""

    class FuelStation(BaseStation):
        STATION_TYPE = "fuel_station_v1"
        DEFAULT_KIND = "diesel"

        def replenish_time(self, resource_start, resource_end) -> float:
            return (resource_end - resource_start) * 5.0

        def replenish_value(self, resource_start, dwell_time) -> float:
            return min(1.0, resource_start + dwell_time / 5.0)

        def to_dict(self):
            return self._base_to_dict()

        @classmethod
        def from_dict(cls, data):
            return cls(**{k: v for k, v in data.items() if k != "station_type"})

    maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
    maker.register_station_class(FuelStation.STATION_TYPE, FuelStation)
    agent = FreightAgent(**ORIGIN)
    maker.link_agent_stations(agent, ["diesel"])
    assert agent.compatible_station_kinds == ["diesel"]


def test_failed_recharge_attempt_leaves_no_station_in_route() -> None:
    """
    The depot is at 0 km, the only request at 20 km, and the only station at -5 km. The
    battery covers depot, request, depot (40 km), but neither depot, request, station nor
    station, request, depot (45 km). So a station visit that is tried and left in the
    route makes the request impossible to serve.
    """
    agent = FreightAgent(**ORIGIN)
    stop = FreightRequest(
        location=(20_000.0, 0.0),
        node_idx=0,
        load_pickup=10.0,
        tw_early=0.0,
        tw_late=300.0,
    )
    station = ChargingStation(location=(-5_000.0, 0.0), node_idx=0)
    scenario = make_scenario(ProblemContext.VRPB, [agent], [stop], [station])
    soc_20_km = agent.energy_per_trip(scenario.network.segments("h_1", "s_1"), 10.0)
    agent.soc_min = 1.0 - soc_20_km * (42.5 / 20.0)

    builder = _RouteBuilder(scenario)
    solution = builder.build()
    solution.validate_solution_feasibility()
    assert solution.agent_journeys["agent_1"].route == ["a_1", "s_1", "h_1"]
    assert builder._station_usage == {"station_1": [1, 1]}


@pytest.mark.parametrize(
    ("late_by", "expected_delay"), [(-5.0, 0.0), (0.0, 0.0), (7.0, 7.0)]
)
def test_delay_counts_from_service_start_not_service_end(
    freight_scenario, late_by, expected_delay
) -> None:
    """A stop with a service longer than its time window is not always late."""
    journey = make_empty_journey(freight_scenario, "agent_1")
    request = freight_scenario.freight_request("request_1")
    request.service_time_pickup = 60.0  # longer than any of the windows below
    arrival = freight_scenario.network.time("a_1", "s_1", "agent_1")
    request.tw_early, request.tw_late = 0.0, arrival - late_by
    assert journey._insert_freight_stop(
        *solution_nodes(freight_scenario, "request_1"), 1
    )
    assert journey.node(1).t_dly == pytest.approx(expected_delay)


@pytest.mark.parametrize("kinds", [["fast"], []])
def test_agents_only_charge_at_compatible_stations(kinds) -> None:
    """
    Stations of another kind are neither visited nor accepted by the validator. A low
    initial charge makes the agents charge here.
    """

    def _generate(station_kinds: list[str] | None):
        agent = PassengerAgent(
            **ORIGIN,
            compatible_station_kinds=station_kinds,
            soc_beg=0.3,
        )
        pool = [ChargingStation(**ORIGIN, kind=kind) for kind in ("slow", "fast")]
        instance = InstanceMaker(seed=3).generate_one(
            ScenarioSize.M,
            ScenarioType.CLUSTERED,
            ScenarioArrival.INCREASING,
            ScenarioTiming.TIGHT,
            context=ProblemContext.DARP,
            agent_pool=[(agent, "depot_1")],
            station_pool=pool,
            limits=ScenarioLimits(max_ride_factor=None),
        )
        instance.solution.validate_solution_feasibility()
        return {
            instance.scenario.stations[node.cs_name].kind
            for journey in instance.solution.agent_journeys.values()
            for node in journey.nodes
            if hasattr(node, "cs_name")
        }

    assert "slow" in _generate(None)  # unrestricted agents do use "slow" stations
    assert _generate(kinds) <= set(kinds)


@pytest.mark.parametrize("context", [ProblemContext.VRPB, ProblemContext.VRPL])
def test_fleet_grows_with_demand_not_with_the_planning_span(context) -> None:
    """
    More requests make the working day denser, not longer. So the fleet depends on the
    load, with at most twice the number of agents that could carry it.
    """
    instance = InstanceMaker(seed=0).generate_one(
        ScenarioSize.XL,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
        context=context,
    )
    agents = instance.scenario.agents
    load = sum(r.peak_load for r in instance.scenario.requests.values())
    needed_for_load = load / next(iter(agents.values())).max_load
    assert len(agents) <= 2 * needed_for_load + 1


def test_own_driving_cycle_of_an_agent_survives_loading() -> None:
    """Otherwise, the travel times differ from those of the saved solution."""
    slow = FreightAgent(**ORIGIN, driving_cycle=DrivingCycle.constant(5.0))
    instance = generate(
        InstanceMaker(seed=1),
        ScenarioSize.XS,
        context=ProblemContext.VRPL,
        agent_pool=[(slow, "depot_1")],
    )
    data = json.loads(json.dumps(instance.to_dict()))
    loaded = ProblemInstance.from_dict(data)
    assert loaded.scenario.network.time("a_1", "s_1", "agent_1") == pytest.approx(
        instance.scenario.network.time("a_1", "s_1", "agent_1")
    )


def test_agents_from_a_pool_keep_their_initial_charge() -> None:
    """It is only drawn at random for the default agents."""
    agent = FreightAgent(**ORIGIN, soc_beg=0.42)
    instance = generate(
        InstanceMaker(seed=1),
        ScenarioSize.XS,
        context=ProblemContext.VRPL,
        agent_pool=[(agent, "depot_1")],
    )
    assert {a.soc_beg for a in instance.scenario.agents.values()} == {0.42}


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPB])
def test_given_driving_cycle_applies_to_the_default_agents(context) -> None:
    """The default agents of freight contexts have no cycle of their own."""
    network = (
        InstanceMaker(seed=1)
        .generate_one(
            ScenarioSize.XS,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            context=context,
            driving_cycle=DrivingCycle.constant(8.0),
        )
        .scenario.network
    )
    first, last = network.nodes[0].name, network.nodes[-2].name
    distance = network.dist(first, last)
    assert distance > 0.0
    assert network.time(first, last, "agent_1") == pytest.approx(distance / 8.0 / 60.0)
