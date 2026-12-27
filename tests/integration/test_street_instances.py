"""Integration tests: scenarios and generated instances on a street map."""

import json
import math

import matplotlib.pyplot as plt
import pytest

from vrpmkr import (
    ChargingStation,
    DepotNode,
    DrivingCycle,
    DrivingProfile,
    FreightAgent,
    FreightRequest,
    InstanceMaker,
    LinearFreightAgent,
    Network,
    PassengerAgent,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioSpec,
    ScenarioTiming,
    ScenarioType,
    save_evrptw,
)

pytestmark = pytest.mark.integration

HERE = {"location": (0.0, 0.0), "node_idx": 0}
AT_LIMIT = DrivingCycle.constant(100.0)  # always as fast as allowed


def _scenario(town, *top_speeds: float | None) -> ProblemScenario:
    """
    One delivery in the middle of the one-way street at the top, from a depot at the
    bottom left. The agents use 1% of their battery per km.

    There: the bottom (10 km in 5 min, or 6 km in 7.2 min), the right side (6 km in 12
    min), and half of the top (3 km in 3.6 min). Back: the other half of the top, and the
    left side (6 km in 12 min).
    """
    depots = {"depot_1": DepotNode(**HERE)}
    agents = {
        f"agent_{i}": LinearFreightAgent(
            **HERE, depot_name="depot_1", cost_dispatch=50.0, cost_per_km_opr=2.0
        )
        for i, _ in enumerate(top_speeds, start=1)
    }
    for agent, top_speed in zip(agents.values(), top_speeds, strict=True):
        agent.max_speed_km_h = top_speed
    requests = {
        "request_1": FreightRequest(
            location=(3000.0, 6000.0),
            node_idx=0,
            load_delivery=10.0,
            service_time_delivery=5.0,
            tw_early=0.0,
            tw_late=120.0,
        )
    }
    stations = {"station_1": ChargingStation(location=(0.0, 3000.0), node_idx=0)}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=1,
        driving_cycle=AT_LIMIT,
        streets=town,
    )
    spec = ScenarioSpec(ScenarioSize.CUSTOM, context=ProblemContext.VRPL, label="town")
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


@pytest.mark.parametrize(
    ("top_speed", "km_there", "min_there"), [(None, 19.0, 20.6), (60.0, 15.0, 22.8)]
)
def test_solution_matches_a_calculation_by_hand(
    town, top_speed, km_there, min_there
) -> None:
    instance = ProblemInstance(_scenario(town, top_speed))
    solution = instance.solution
    solution.validate_solution_feasibility()
    start, stop, end = solution.agent_journeys["agent_1"].nodes
    assert stop.t_arr - start.t_dep == pytest.approx(min_there)
    assert end.t_arr - stop.t_dep == pytest.approx(3.6 + 12.0)
    assert stop.soc_arr == pytest.approx(1.0 - 0.01 * km_there)
    assert end.soc_arr == pytest.approx(1.0 - 0.01 * (km_there + 9.0))
    assert solution.solution_info.objective == pytest.approx(
        50.0 + 2.0 * (km_there + 9.0)
    )


class TestNetwork:
    def test_agents_take_their_own_fastest_route(self, town) -> None:
        network = _scenario(town, None, 60.0, 130.0, 60.0).network
        assert network.agents_by_trips([f"agent_{i}" for i in (1, 2, 3, 4)]) == [
            ["agent_1", "agent_3"],
            ["agent_2", "agent_4"],
        ]
        a = "a_1"
        stop = network.single_node("request_1").name
        assert network.dist(a, stop) == network.dist(a, stop, "agent_1")
        assert network.dist(a, stop, "agent_1") == pytest.approx(19_000.0)
        assert network.dist(a, stop, "agent_2") == pytest.approx(15_000.0)
        assert network.time(a, stop, "agent_2") == pytest.approx(22.8)
        assert (3000.0, 4000.0) in network.path(a, stop, "agent_1")
        assert (3000.0, 4000.0) not in network.path(a, stop, "agent_2")

    def test_segments_agree_with_distances_and_times(self, town) -> None:
        network = _scenario(town, None, 60.0).network
        for agent in ("agent_1", "agent_2"):
            for i in network.node_by_name:
                for j in network.node_by_name:
                    segments = network.segments(i, j, agent)
                    assert sum(t for _, t in segments) == pytest.approx(
                        network.time(i, j, agent)
                    )
                    assert sum(60 * v * t for v, t in segments) == pytest.approx(
                        network.dist(i, j, agent)
                    )

    def test_node_away_from_the_streets_is_rejected(self, town) -> None:
        depot = DepotNode(location=(0.0, -40.0), node_idx=0)
        request = FreightRequest(location=(0.0, 0.0), node_idx=0, load_pickup=1.0)
        with pytest.raises(ValueError, match="40 m away from the nearest street"):
            Network.from_data(
                {"agent_1": FreightAgent(**HERE)},
                {"request_1": request},
                {},
                {"depot_1": depot},
                streets=town,
            )

    def test_streets_cannot_be_combined_with_given_times(self, town) -> None:
        network = _scenario(town, None).network
        with pytest.raises(ValueError, match="cannot be combined"):
            Network(network.nodes, times_min=network.times_min, streets=town)

    def test_plot_follows_the_streets(self, town, monkeypatch) -> None:
        instance = ProblemInstance(_scenario(town, None))
        monkeypatch.setattr(plt, "close", lambda *_: None)
        instance.solution.plot_routes(show=False)
        lines = [
            list(zip(*line.get_data(), strict=True))
            for line in plt.gca().get_lines()
            if line.get_linestyle() == "-"
        ]
        monkeypatch.undo()
        plt.close("all")
        assert lines == [
            [(0, 0), (3000, 4000), (6000, 0), (6000, 6000), (3000, 6000)],
            [(3000, 6000), (0, 6000), (0, 0)],
        ]


def _generate(town, context: ProblemContext, **kwargs) -> ProblemInstance:
    return InstanceMaker(seed=kwargs.pop("seed", 1)).generate_one(
        kwargs.pop("size", ScenarioSize.M),
        kwargs.pop("type", ScenarioType.RANDOM),
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        context=context,
        streets=town,
        **kwargs,
    )


VANS = [
    (FreightAgent(**HERE), "depot_1"),
    (FreightAgent(**HERE, max_speed_km_h=60.0), "depot_1"),
]
SHUTTLES = [
    (PassengerAgent(**HERE), "depot_1"),
    (PassengerAgent(**HERE, max_speed_km_h=45.0), "depot_1"),
]


class TestGeneratedInstances:
    @pytest.mark.parametrize(
        ("context", "kwargs"),
        [
            (ProblemContext.DARP, {"limits": ScenarioLimits(max_delay_min=0.0)}),
            (ProblemContext.DARP, {"agent_pool": SHUTTLES}),
            (ProblemContext.VRPL, {}),
            (ProblemContext.VRPPD, {"agent_pool": VANS, "size": ScenarioSize.L}),
        ],
        ids=["hard_time_windows", "shuttles", "freight", "vans"],
    )
    def test_generate_save_and_recreate(self, town, context, kwargs, tmp_path) -> None:
        instance = _generate(town, context, **kwargs)
        instance.solution.validate_solution_feasibility()
        for node in instance.scenario.network.nodes:
            assert math.dist(town.snap(node.location), node.location) < 0.01
        loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "a.json"))
        assert json.dumps(loaded.to_dict()) == json.dumps(instance.to_dict())
        again = InstanceMaker.from_recipe(instance.recipe().save(tmp_path / "b.json"))
        assert json.dumps(again.to_dict()) == json.dumps(instance.to_dict())

    def test_time_windows_suit_the_slowest_agent(self, town) -> None:
        instance = _generate(town, ProblemContext.DARP, agent_pool=SHUTTLES)
        for request in instance.scenario.requests.values():
            route = town.route(
                request.pickup_location,
                request.delivery_location,
                DrivingProfile(DrivingCycle.wltc(), 45.0),
            )
            # leaves at the end of the pickup window, and arrives in time
            assert request.tw_pickup_late + route.time_min <= request.tw_delivery_late

    def test_stations_and_depots_keep_a_distance(self, town) -> None:
        instance = _generate(town, ProblemContext.VRPL, nr_depots=3)
        depots = [d.location for d in instance.scenario.depots.values()]
        assert min(math.dist(a, b) for a in depots for b in depots if a != b) > 1_000.0

    @pytest.mark.parametrize("spatial_type", list(ScenarioType))
    def test_all_types_work_on_a_given_map(self, town, spatial_type) -> None:
        instance = _generate(town, ProblemContext.VRPL, type=spatial_type)
        instance.solution.validate_solution_feasibility()

    def test_too_large_map_is_rejected(self, town) -> None:
        data = town.to_dict()
        data["crossings"] = [[30 * x, 30 * y] for x, y in data["crossings"]]
        with pytest.raises(ValueError, match="too large"):
            _generate(type(town).from_dict(data), ProblemContext.DARP)

    def test_exact_evrptw_export_is_rejected(self, town, tmp_path) -> None:
        instance = _generate(
            town,
            ProblemContext.VRPL,
            agent_pool=[
                (LinearFreightAgent(**HERE, soc_min=0.0, service_time=0.0), "depot_1")
            ],
        )
        with pytest.raises(ValueError, match="street map"):
            save_evrptw(instance.scenario, tmp_path / "a.txt")
        save_evrptw(instance.scenario, tmp_path / "a.txt", approximate=True)


def test_slow_cycle_of_a_pool_agent_widens_the_time_windows() -> None:
    """Without streets as well, the time windows suit the slowest agent of the pool."""
    slow = DrivingCycle.constant(4.0)
    instance = InstanceMaker(seed=1).generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
        context=ProblemContext.DARP,
        agent_pool=[
            (PassengerAgent(**HERE), "depot_1"),
            (PassengerAgent(**HERE, driving_cycle=slow), "depot_1"),
        ],
    )
    for request in instance.scenario.requests.values():
        distance = math.dist(request.pickup_location, request.delivery_location)
        assert (
            request.tw_pickup_late + slow.time_from_dist(distance)
            <= request.tw_delivery_late
        )


def test_learning_features_contain_the_trips_of_each_kind_of_agent(town) -> None:
    scenario = _scenario(town, None, 60.0, 60.0)
    features = scenario.to_learning_features()
    assert features["trip_nodes"] == [
        {"name": "request_1", "type": "freight"},
        {"name": "station_1", "type": "station"},
        {"name": "depot_1", "type": "final"},
    ]
    fast, slow = features["trips"]
    assert (fast["agents"], slow["agents"]) == (["agent_1"], ["agent_2", "agent_3"])
    assert fast["distances_m"][2][0] == pytest.approx(19_000.0)
    assert slow["distances_m"][2][0] == pytest.approx(15_000.0)
    assert fast["distances_m"][0][2] == pytest.approx(9_000.0)
    upper = features["meta"]["normalization"]["time_upper_bound"]
    assert slow["times"][2][0] * upper == pytest.approx(22.8)
