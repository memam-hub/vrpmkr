"""
Regression tests: known bugs found (and fixed) during development.

Each test here reconstructs the exact failure condition for one bug. These are
deliberately centralized and named for discoverability (per TESTING_PLAN.md
Sec.4.3.2), even where the same condition is also covered incidentally by a
unit/integration test elsewhere.
"""

import json

import pytest

from vrpmkr import (
    DrivingCycle,
    FreightAgent,
    InstanceMaker,
    LoadCapacityModel,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.solvers.constructive import _RouteBuilder

pytestmark = pytest.mark.regression


def test_agent_delays_departure_instead_of_clocking_in_at_zero() -> None:
    """
    Bug 1: every agent's max_shift_h clock used to start at t=0, even
    while idle waiting for its first assigned stop. For a request whose
    earliest time window is well past t=0, this made generation fail no matter
    how large the fleet was (every agent's clock had already been "ticking"
    since t=0). ConstructiveHeuristic fixes this by letting an
    unused agent depart just in time for its first stop instead.
    """
    from vrpmkr import (
        ChargingStation,
        DepotNode,
        FreightRequest,
        ProblemScenario,
        ScenarioSpec,
    )
    from vrpmkr.driving_cycles import DrivingCycle
    from vrpmkr.network import Network

    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    agents = {
        "agent_1": FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            depot_name="depot_1",
            max_shift_h=8.0,
        )
    }
    requests = {
        "request_1": FreightRequest(
            location=(1000.0, 0.0),
            node_idx=0,
            load_pickup=10.0,
            tw_early=400.0,
            tw_late=450.0,
        )
    }
    stations = {"station_1": ChargingStation(location=(500.0, 0.0), node_idx=0)}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=0,
        driving_cycle=DrivingCycle.constant(10.0),
    )
    spec = ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        index=1,
        seed=1,
        context=ProblemContext.VRPB,
    )
    scenario = ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=0,
        network=network,
        generation_data=spec.to_dict(),
    )
    from vrpmkr import ConstructiveHeuristic

    solution = ConstructiveHeuristic().solve(
        scenario
    )  # must not raise SolutionGenerationError
    solution.validate_solution_feasibility()

    journey = solution.agent_journeys["agent_1"]
    assert journey.node(0).t_dep > 0.0  # departure was actually delayed


@pytest.mark.slow
def test_large_darp_generation_succeeds_within_max_drive_time(maker) -> None:
    """
    Bug 2 (integration-level): DARP at ScenarioSize.L (whose requests can
    span several hours under INCREASING arrival) used to fail generation
    entirely once max_shift_h was enforced, because size_ranges'
    max_agents ceiling was tuned assuming agents could work endlessly
    (i.e., the electric autonomous DARP -- not desired here).
    """
    instance = maker.generate_one(
        ScenarioSize.L,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=ProblemContext.DARP,
        seed=7,
    )
    instance.solution.validate_solution_feasibility()


@pytest.mark.slow
def test_fleet_growth_does_not_scan_linearly(maker) -> None:
    """
    Bug 3: dynamic fleet growth used to try nr_agents = 1, 2, 3, ... one at a
    time, each a full network + heuristic rebuild. For a DARP instance needing
    a large fleet (common at ScenarioSize.XL, whose requests can need ~20+
    agents), this made generation take minutes instead of seconds.
    InstanceMaker._grow_fleet now finds a small feasible fleet size via
    exponential probing + binary search, in O(log(needed)) builds instead of
    O(needed). A generous wall-clock budget (well above what the fixed
    algorithm needs, but far below what the O(needed) scan would take) pins
    this down without being a precise benchmark.
    """
    import time

    t0 = time.perf_counter()
    instance = maker.generate_one(
        ScenarioSize.XL,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=ProblemContext.DARP,
        seed=7,
    )
    elapsed = time.perf_counter() - t0
    instance.solution.validate_solution_feasibility()
    assert elapsed <= 60.0, f"XL DARP generation took {elapsed:.1f}s, expected <60s"


def test_grow_fleet_tries_max_agents_even_if_doubling_overshoots() -> None:
    """
    Bug 4: the exponential-doubling probe in _grow_fleet could overshoot
    max_agents (e.g., lo_fail=2, next probe would be 4, but max_agents=3) and
    exit the loop without ever trying max_agents itself -- silently giving up
    even though that exact fleet size would have worked. _grow_fleet must fall
    back to explicitly trying max_agents in that case.
    """
    from vrpmkr.generator import InstanceMaker as _IM

    calls = []

    def try_build(n):
        calls.append(n)
        # only n == 3 "succeeds"; 1 and 2 fail; doubling from 1 would go
        # straight to 4, skipping 3 entirely without the fix.
        if n == 3:
            return ("fake_instance", "")
        return (None, "infeasible")

    result = _IM._grow_fleet(3, try_build)
    assert result == "fake_instance"
    assert 3 in calls


@pytest.mark.parametrize("context", [ProblemContext.VRPMDP, ProblemContext.VRPPD])
def test_freight_agent_starts_as_needed_not_empty(maker, context) -> None:
    """
    Bug 5: VRPMDP (every stop delivers AND picks up) and VRPPD (stops can be
    "mixed") used to have agents start empty ("empty" start_load). But every
    VRPMDP stop -- and some VRPPD stops -- requires a nonzero delivery, which
    is physically impossible to satisfy from an empty start on whichever stop
    ends up being assigned first to any given agent (fresh or newly grown).
    This made generation fail deterministically, not just occasionally.
    Fixed via a new "as_needed" start_load policy: an otherwise-idle agent is
    dispatched pre-loaded with exactly its first assigned stop's delivery
    amount. Generation must now succeed even at sizes/seeds that demand this.
    """
    for size in (ScenarioSize.XS, ScenarioSize.S, ScenarioSize.M):
        instance = maker.generate_one(
            size,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            context=context,
            seed=1,
        )
        instance.solution.validate_solution_feasibility()


def test_freight_stop_cannot_deliver_more_than_currently_carried() -> None:
    """
    Bug 6: a freight stop's load feasibility used to be checked only via the
    *net* change (can_carry(load_arr + load_pickup - load_delivery)), which
    silently allows e.g., delivering 50kg while carrying 0kg as long as a
    simultaneous 50kg pickup nets back to a non-negative, in-capacity value.
    Delivery happens *before* pickup at a stop, so the intermediate state
    (load_arr - load_delivery) must independently be >= 0. This must be
    rejected even though the net change seems valid *on its own*.
    """
    from vrpmkr import (
        ChargingStation,
        DepotNode,
        FreightRequest,
        ProblemScenario,
        ScenarioSpec,
    )
    from vrpmkr.driving_cycles import DrivingCycle
    from vrpmkr.network import Network

    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    agents = {
        "agent_1": FreightAgent(location=(0.0, 0.0), node_idx=0, depot_name="depot_1")
    }
    # pickup == delivery: nets to 0 (looks capacity-valid), but the agent
    # starts empty and cannot deliver 50kg it was never carrying.
    requests = {
        "request_1": FreightRequest(
            location=(1000.0, 0.0),
            node_idx=0,
            load_pickup=50.0,
            load_delivery=50.0,
            service_time_pickup=1.0,
            service_time_delivery=1.0,
        )
    }
    stations = {"station_1": ChargingStation(location=(500.0, 0.0), node_idx=0)}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=0,
        driving_cycle=DrivingCycle.constant(10.0),
    )
    spec = ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        index=1,
        seed=1,
        context=ProblemContext.VRPMDP,
    )
    scenario = ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=0,
        network=network,
        generation_data=spec.to_dict(),
    )
    builder = _RouteBuilder(scenario)
    # With start_load="as_needed" (VRPMDP's actual policy) this stop *is*
    # feasible (the agent is dispatched pre-loaded with 50kg); the point of
    # this test is the underlying node-level check, exercised directly here by
    # simulating an agent that is (incorrectly, for this test) still empty
    builder._build_dummy_routes()
    journey = builder.agent_journeys["agent_1"]
    from vrpmkr import NodeType, RequestSolutionNode

    s_node = network.node_by_creator["request_1"]
    ok = journey._insert_freight_stop(
        RequestSolutionNode(
            name=s_node.name,
            type=NodeType.freight,
            location=s_node.location,
            request_name="request_1",
        ),
        -1,
    )
    # as_needed dispatch loading applies at ConstructiveHeuristic's
    # insertion-helper level (_insert_before_hub), not to a bare
    # insert_freight_stop call on a manually-built dummy route (which starts
    # at load 0 by construction) -- so this must be rejected here
    assert ok is False


def test_scenario_feasibility_error_during_small_probe_does_not_abort_the_whole_attempt() -> (
    None
):
    """
    Bug 7: InstanceMaker._build_candidate's fleet-growth probe
    (_try_build) constructed ProblemScenario(...) *outside* its try/except
    block, only wrapping the later ProblemInstance(...) construction. Since
    ProblemScenario's __post_init__ runs validate_basic_feasibility()
    immediately, a small fleet-size probe (e.g., nr_agents=1, drawing only a
    small-capacity agent from a mixed-capacity agent_pool) whose sole agent
    cannot carry some request raised ScenarioFeasibilityError *outside* the
    catch, escaping _try_build/_grow_fleet entirely and aborting the whole
    generate_one attempt (triggering a full reseed) instead of just that one
    fleet-size probe (which should simply try a larger fleet next). With a
    mixed-capacity agent_pool, this could burn through every retry attempt.
    A mixed van (400kg) + truck (2000kg) pool, where request loads are
    percentage-of-largest-capacity (so some exceed the van alone), must
    generate successfully within a *modest* attempt budget.
    """
    van = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=400.0),
    )
    truck = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        mass_no_load=7000.0,
        battery_capacity_kWh=210.0,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=2_000.0),
    )
    pool = [(van, "depot_1"), (truck, "depot_2")]
    maker = InstanceMaker(seed=5)
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=ProblemContext.VRPB,
        nr_depots=2,
        agent_pool=pool,
        seed=5,
        max_attempts=50,
    )
    instance.solution.validate_solution_feasibility()


def test_link_agent_stations_accepts_default_kind_not_just_registry_key() -> None:
    """
    Bug 8: link_agent_stations validated station_kinds against registered
    classes' STATION_TYPE (registry lookup key), but agent<->station
    compatibility is actually matched against a station *instance's* kind
    field, which defaults to DEFAULT_KIND -- a different string for the
    built-in stations (e.g., ChargingStation.STATION_TYPE == "charging" ==
    DEFAULT_KIND happens to match by coincidence, but a custom station class
    with DEFAULT_KIND != STATION_TYPE, like a "diesel" kind on a
    "fuel_station_v1"-registered class, was rejected as "unknown" even though
    it's precisely what real station instances would have.
    """
    from vrpmkr import BaseStation

    class FuelStation(BaseStation):
        STATION_TYPE = "fuel_station_v1"
        DEFAULT_KIND = "diesel"  # deliberately different from STATION_TYPE

        def replenish_time(self, resource_start, resource_end) -> float:
            return (resource_end - resource_start) * 5.0

        def replenish_value(self, resource_start, dwell_time) -> float:
            return min(1.0, resource_start + dwell_time / 5.0)

        def to_dict(self):
            return self._base_to_dict()

        @classmethod
        def from_dict(cls, data):
            data_copy = {k: v for k, v in data.items() if k != "station_type"}
            return cls(**data_copy)

    maker = InstanceMaker(seed=1, context=ProblemContext.VRPB)
    maker.register_station_class(FuelStation.STATION_TYPE, FuelStation)
    agent = FreightAgent(location=(0.0, 0.0), node_idx=0)
    maker.link_agent_stations(agent, ["diesel"])  # must not raise
    assert agent.compatible_station_kinds == ["diesel"]


def test_failed_recharge_attempt_leaves_no_station_in_route() -> None:
    """
    Bug 9: when tier 2 of ConstructiveHeuristic inserted a station visit but
    the agent still could not serve the request, the visit stayed in the route
    and kept its station copy occupied. The next tiers then started from that
    detour instead of the original route.

    Setup: the depot is at 0 km, the only request at 20 km, and the only station
    at -5 km. The battery covers depot -> request -> depot (40 km), but neither
    depot -> request -> station (45 km) nor station -> request -> depot (45 km).
    Only the direct hub round trip works, so a leftover station visit makes the
    request unservable.
    """
    from vrpmkr import (
        ChargingStation,
        DepotNode,
        FreightRequest,
        ProblemScenario,
        ScenarioSpec,
    )
    from vrpmkr.driving_cycles import DrivingCycle
    from vrpmkr.network import Network

    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    agent = FreightAgent(location=(0.0, 0.0), node_idx=0, depot_name="depot_1")
    agents = {"agent_1": agent}
    requests = {
        "request_1": FreightRequest(
            location=(20_000.0, 0.0),
            node_idx=0,
            load_pickup=10.0,
            tw_early=0.0,
            tw_late=300.0,
        )
    }
    stations = {"station_1": ChargingStation(location=(-5_000.0, 0.0), node_idx=0)}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=0,
        driving_cycle=DrivingCycle.wltc(),
    )
    # set the battery range halfway between the 40 km and 45 km trips
    request_node = network.node_by_creator["request_1"].name
    depot_node = network.node_by_creator["depot_1"].name
    soc_20_km = agent.energy_per_trip(network.segments(depot_node, request_node), 10.0)
    agent.soc_min = 1.0 - soc_20_km * (42.5 / 20.0)

    spec = ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        index=1,
        seed=1,
        context=ProblemContext.VRPB,
    )
    scenario = ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=0,
        network=network,
        generation_data=spec.to_dict(),
    )
    builder = _RouteBuilder(scenario)
    solution = builder.build()  # must not raise SolutionGenerationError
    solution.validate_solution_feasibility()

    journey = solution.agent_journeys["agent_1"]
    assert journey.assigned_requests == ["request_1"]
    assert journey.visited_stations == []
    assert builder._station_usage == {"station_1": [1, 1]}


@pytest.mark.parametrize(
    ("late_by", "expected_delay"), [(-5.0, 0.0), (0.0, 0.0), (7.0, 7.0)]
)
def test_delay_counts_from_service_start_not_service_end(
    freight_scenario, dummy_journey_factory, late_by, expected_delay
) -> None:
    """
    Bug 10: a visit counted as late when its service *ended* after the time window
    closed. A stop whose service takes longer than its window was then always late,
    even if the agent arrived as the window opened. Service only has to *start* before
    the window closes.
    """
    from vrpmkr import NodeType, RequestSolutionNode

    journey = dummy_journey_factory(freight_scenario, "agent_1")
    node = freight_scenario.network.single_node("request_1")
    arrival = freight_scenario.network.time(journey.node(0).name, node.name, "agent_1")
    request = freight_scenario.freight_request("request_1")
    request.load_delivery = 0.0
    request.load_pickup = 10.0
    request.service_time_pickup = 60.0  # longer than any of the windows below
    request.tw_early = 0.0
    request.tw_late = arrival - late_by

    assert journey._insert_freight_stop(
        RequestSolutionNode(
            name=node.name,
            type=NodeType.freight,
            location=node.location,
            request_name="request_1",
        ),
        1,
    )
    assert journey.node(1).t_dly == pytest.approx(expected_delay)


@pytest.mark.parametrize("kinds", [["fast"], []])
def test_agents_only_charge_at_compatible_stations(kinds) -> None:
    """
    Bug 11: compatible_station_kinds was stored but never checked, so the heuristic
    sent agents to stations that they cannot use, and the validator accepted it.
    A low initial charge makes agents charge here.
    """
    from vrpmkr import ChargingStation, PassengerAgent, ScenarioLimits

    def _generate(station_kinds: list[str] | None):
        agent = PassengerAgent(
            location=(0.0, 0.0),
            node_idx=0,
            compatible_station_kinds=station_kinds,
            soc_beg=0.3,
        )
        pool = [
            ChargingStation(location=(0.0, 0.0), node_idx=0, kind=kind)
            for kind in ("slow", "fast")
        ]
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
    Bug 12: each request started 10-40 minutes after the previous one, so 86 requests
    spanned about 32 hours. No agent could serve more than one or two of them within
    its shift, and fleets grew to more than 60 agents, although the load fits into 7.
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
    """
    Bug 13: loading a scenario ignored the driving cycles of its agents, so travel times
    differed from the saved ones and the saved solution was rejected.
    """
    slow = FreightAgent(
        location=(0.0, 0.0), node_idx=0, driving_cycle=DrivingCycle.constant(5.0)
    )
    instance = InstanceMaker(seed=1).generate_one(
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=ProblemContext.VRPL,
        agent_pool=[(slow, "depot_1")],
    )
    data = json.loads(json.dumps(instance.to_dict()))
    loaded = ProblemInstance.from_dict(data)
    assert loaded.scenario.network.time("a_1", "s_1", "agent_1") == pytest.approx(
        instance.scenario.network.time("a_1", "s_1", "agent_1")
    )


def test_agents_from_a_pool_keep_their_initial_charge() -> None:
    """
    Bug 14: the initial charge of every agent was drawn at random, which overwrote the
    soc_beg of the agents given in agent_pool.
    """
    agent = FreightAgent(location=(0.0, 0.0), node_idx=0, soc_beg=0.42)
    instance = InstanceMaker(seed=1).generate_one(
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=ProblemContext.VRPL,
        agent_pool=[(agent, "depot_1")],
    )
    assert {a.soc_beg for a in instance.scenario.agents.values()} == {0.42}


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPB])
def test_given_driving_cycle_applies_to_the_default_agents(context) -> None:
    """
    Bug 15: FreightAgent always set its own driving cycle, so the driving_cycle passed to
    generate_one had no effect on the default agents of freight contexts.
    """
    from vrpmkr.driving_cycles import DrivingCycle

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
