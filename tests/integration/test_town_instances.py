"""Integration tests: instances on generated towns."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from vrpmkr import (
    DrivingCycle,
    InstanceMaker,
    LandUse,
    ProblemContext,
    ProblemInstance,
    RoadClass,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    Street,
    StreetMap,
    TownStyle,
)
from vrpmkr.driving_cycles import DrivingProfile

pytestmark = pytest.mark.integration

SMALL = TownStyle.small_town()
WITH_HIGHWAY = replace(SMALL, has_highway=True)
FREIGHT, RIDES = ProblemContext.VRPL, ProblemContext.DARP


def _generate(context, streets, seed: int = 1, **kwargs) -> ProblemInstance:
    return InstanceMaker(seed=seed).generate_one(
        kwargs.pop("size", ScenarioSize.L),
        kwargs.pop("type", ScenarioType.RANDOM),
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        context=context,
        streets=streets,
        **kwargs,
    )


def _roads(instance, places) -> list[RoadClass]:
    town = instance.scenario.network.streets
    return [town.streets[town.locate(p.location).street].road for p in places]


@pytest.mark.parametrize("context", [FREIGHT, RIDES])
@pytest.mark.parametrize("spatial_type", list(ScenarioType))
def test_every_type_works_and_can_be_recreated(context, spatial_type, tmp_path) -> None:
    instance = _generate(context, SMALL, type=spatial_type)
    instance.solution.validate_solution_feasibility()
    loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "a.json"))
    assert json.dumps(loaded.to_dict()) == json.dumps(instance.to_dict())
    path = tmp_path / "a.recipe.json"
    again = InstanceMaker.from_recipe(instance.recipe().save(path))
    assert json.dumps(again.to_dict()) == json.dumps(instance.to_dict())
    assert path.stat().st_size < 5_000  # the style and seed instead of the whole map


@pytest.mark.parametrize("style", [TownStyle.grid_city(), TownStyle.old_town()])
def test_large_towns_work(style) -> None:
    instance = _generate(FREIGHT, style, size=ScenarioSize.M)
    instance.solution.validate_solution_feasibility()


def test_every_seed_gets_its_own_map() -> None:
    first, second = (_generate(FREIGHT, SMALL, seed) for seed in (1, 2))
    assert first.scenario.network.streets != second.scenario.network.streets


def test_given_map_can_be_shared_by_instances() -> None:
    town = SMALL.make_map(seed=7)
    for seed in (1, 2):
        instance = _generate(FREIGHT, town, seed)
        assert instance.scenario.network.streets is town
        assert instance.recipe().inputs["streets"]["seed"] == 7


def test_most_requests_are_in_built_up_areas() -> None:
    requests = [
        road
        for seed in range(5)
        for instance in [_generate(FREIGHT, SMALL, seed)]
        for road in _roads(instance, instance.scenario.requests.values())
    ]
    assert requests.count(RoadClass.COUNTRY_ROAD) < 0.05 * len(requests)


@pytest.mark.parametrize("context", [FREIGHT, RIDES])
def test_instances_work_on_a_map_with_a_highway(context, tmp_path) -> None:
    instance = _generate(context, WITH_HIGHWAY)
    instance.solution.validate_solution_feasibility()
    places = [*instance.scenario.stations.values(), *instance.scenario.depots.values()]
    assert all(road.allows_stops for road in _roads(instance, places))
    path = instance.recipe().save(tmp_path / "a.recipe.json")
    again = InstanceMaker.from_recipe(path)
    assert json.dumps(again.to_dict()) == json.dumps(instance.to_dict())


def test_trips_between_two_junctions_use_the_highway() -> None:
    town = WITH_HIGHWAY.make_map(seed=11)
    first, *_, last = sorted(town.highway_accesses(100.0))
    road = RoadClass.HIGHWAY.cycle_phase, WITH_HIGHWAY.highway_limit_km_h
    for origin, destination in ((first, last), (last, first)):
        route = town.route(origin, destination, DrivingProfile(DrivingCycle.wltc()))
        assert route.length_by_road[road] > 500.0


@pytest.mark.parametrize("context", [FREIGHT, RIDES])
def test_every_stop_can_be_reached_and_left_on_one_way_streets(context) -> None:
    """For every kind of vehicle, in both directions between all pairs of stops."""
    instance = _generate(context, TownStyle.old_town())
    scenario = instance.scenario
    town = scenario.network.streets
    points = {
        p.location for p in [*scenario.depots.values(), *scenario.stations.values()]
    }
    for request in scenario.requests.values():
        if context == RIDES:
            points |= {request.pickup_location, request.delivery_location}
        else:
            points.add(request.location)
    assert any(town.streets[town.locate(p).street].one_way for p in points)
    for top_speed in (None, 80.0, 45.0):  # shuttle, freight van, slow vehicle
        profile = DrivingProfile(DrivingCycle.wltc(), max_speed_km_h=top_speed)
        for a in points:
            for b in points:
                if a != b:
                    distance = town.route(a, b, profile).distance_m
                    assert math.dist(a, b) - 1.0 <= distance < math.inf


def _land_uses(instance, location) -> set[LandUse | None]:
    town = instance.scenario.network.streets
    street = town.streets[town.locate(location).street]
    return {street.left, street.right}


@pytest.mark.parametrize("size", [ScenarioSize.L, ScenarioSize.XXL])
@pytest.mark.parametrize("context", [FREIGHT, RIDES])
def test_depots_are_on_main_roads_in_suitable_zones(context, size) -> None:
    instance = _generate(context, SMALL, size=size, nr_depots=2)
    depots = instance.scenario.depots.values()
    assert set(_roads(instance, depots)) == {RoadClass.ARTERIAL}
    suitable = {LandUse.INDUSTRIAL}
    if context == RIDES:
        suitable.add(LandUse.COMMERCIAL)
    assert all(_land_uses(instance, d.location) & suitable for d in depots)


@pytest.mark.parametrize("size", [ScenarioSize.L, ScenarioSize.XXL])
def test_stations_are_near_shops_or_a_highway(size) -> None:
    instance = _generate(FREIGHT, WITH_HIGHWAY, size=size)
    accesses = instance.scenario.network.streets.highway_accesses(100.0)
    stations = [s.location for s in instance.scenario.stations.values()]
    suitable = {LandUse.COMMERCIAL, LandUse.MIXED, LandUse.PUBLIC}
    for location in stations:
        assert _land_uses(instance, location) & suitable or any(
            math.dist(location, access) < 1.0 for access in accesses
        )
    gaps = [math.dist(a, b) for a in stations for b in stations if a != b]
    assert min(gaps) > 200.0


def test_requests_are_at_suitable_places() -> None:
    for seed in range(5):
        rides = _generate(RIDES, SMALL, seed)
        ends = [
            _land_uses(rides, location)
            for r in rides.scenario.requests.values()
            for location in (r.pickup_location, r.delivery_location)
        ]
        assert {LandUse.OPEN_SPACE} not in ends
        homes = [bool(uses & {LandUse.RESIDENTIAL, LandUse.MIXED}) for uses in ends]
        assert 0.4 < sum(homes) / len(homes) < 1.0
        pickups = _generate(ProblemContext.VRPB, SMALL, seed)
        for r in pickups.scenario.requests.values():
            assert not _land_uses(pickups, r.location) <= {
                LandUse.RESIDENTIAL,
                LandUse.PUBLIC,
                LandUse.OPEN_SPACE,
            }


def test_rides_work_if_the_distant_villages_have_only_homes() -> None:
    """Long rides then lead from home to home instead of failing."""
    for seed in (12, 17):
        _generate(RIDES, SMALL, seed, type=ScenarioType.CLUSTERED, nr_depots=2)


def test_clusters_are_neighborhoods_with_demand() -> None:
    """Clustered requests are closer to each other than random ones."""

    def _spread(spatial_type: ScenarioType) -> float:
        gaps = []
        for seed in range(4):
            town = SMALL.make_map(seed)
            requests = _generate(FREIGHT, town, seed, type=spatial_type)
            spots = np.array([r.location for r in requests.scenario.requests.values()])
            pairs = np.hypot(*(spots[:, None] - spots[None]).transpose(2, 0, 1))
            np.fill_diagonal(pairs, np.inf)
            gaps.append(float(np.median(np.sort(pairs, axis=1)[:, 4])))
        return sum(gaps)

    assert _spread(ScenarioType.CLUSTERED) < _spread(ScenarioType.RANDOM)


def test_ride_lengths_scale_with_the_map() -> None:
    requests = _generate(RIDES, SMALL).scenario.requests.values()
    lengths = [math.dist(r.pickup_location, r.delivery_location) for r in requests]
    assert min(lengths) >= 0.1 * 7_900.0
    assert max(lengths) >= 0.6 * 7_900.0


def test_impossible_rides_fail_with_a_reason() -> None:
    # all demand is on a street of 1 km, but the map is 10 km long
    town = StreetMap(
        [(0.0, 0.0), (1_000.0, 0.0), (10_000.0, 0.0)],
        [Street(0, 1, 50.0), Street(1, 2, 50.0, demand=0.0)],
    )
    with pytest.raises(ValueError, match="no trips with a length of"):
        _generate(RIDES, town)


def test_suite_uses_a_new_town_for_each_instance(tmp_path) -> None:
    rows = InstanceMaker(seed=1).generate_suite(
        tmp_path, per_size=2, sizes=[ScenarioSize.XS], context=FREIGHT, streets=SMALL
    )
    towns = [
        ProblemInstance.from_json(row["instance_file"]).scenario.network.streets
        for row in rows
    ]
    assert towns[0] != towns[1]
