"""Integration tests: instances on a street map."""

import json
import math
import random

import pytest

from vrpmkr import (
    DrivingCycle,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    StreetPreset,
    sample_street_map,
    save_evrptw,
)

pytestmark = pytest.mark.integration


def _generate(streets, context=ProblemContext.DARP, **kwargs) -> ProblemInstance:
    return InstanceMaker(seed=2).generate_one(
        ScenarioSize.S,
        ScenarioType.MIXED,
        ScenarioArrival.INCREASING,
        kwargs.pop("timing", ScenarioTiming.LOOSE),
        kwargs.pop("stress", ScenarioStress.NORMAL),
        context=context,
        streets=streets,
        **kwargs,
    )


@pytest.mark.parametrize("stress", list(ScenarioStress))
@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPPD])
@pytest.mark.parametrize("preset", list(StreetPreset))
def test_every_location_and_trip_is_on_the_streets(preset, context, stress) -> None:
    instance = _generate(preset, context, stress=stress)
    instance.solution.validate_solution_feasibility()
    network = instance.scenario.network
    assert network.streets is not None
    for node in network.nodes:
        assert network.streets.snap(node.location) == pytest.approx(node.location)
    first, *others = network.nodes
    for node in others:
        route = network.streets.route(first.location, node.location)
        assert network.dist(first.name, node.name) == pytest.approx(route.distance_m)
        assert network.time(first.name, node.name) == pytest.approx(route.time_min)
        assert network.segments(first.name, node.name) == route.segments


@pytest.mark.parametrize("preset", list(StreetPreset))
def test_saved_instance_is_loaded_and_regenerated_unchanged(preset, tmp_path) -> None:
    instance = _generate(preset)
    path = tmp_path / "instance.json"
    instance.to_json(path)
    saved = json.loads(path.read_text())
    maker = InstanceMaker(seed=0)
    for other in (maker.load_from_json(path), maker.generate_from_json_seed(path)):
        assert json.loads(json.dumps(other.to_dict())) == saved
        assert other.scenario.trip_time == instance.scenario.trip_time
        assert other.scenario.trip_dist == instance.scenario.trip_dist


def test_own_street_map_is_used_and_kept_for_regeneration(tmp_path) -> None:
    streets = sample_street_map("old_town", 10_000.0, random.Random(8), (10e3, 10e3))
    instance = _generate(streets)
    assert instance.scenario.network.streets == streets
    path = tmp_path / "instance.json"
    instance.to_json(path)
    again = InstanceMaker(seed=0).generate_from_json_seed(path)
    assert again.scenario.network.streets == streets
    assert again.scenario.trip_time == instance.scenario.trip_time


def test_street_map_outside_of_the_sampling_area_is_rejected() -> None:
    streets = sample_street_map("old_town", 10_000.0, random.Random(8))
    with pytest.raises(ValueError, match="within the sampling area"):
        _generate(streets)


def test_driving_cycle_is_rejected_with_a_street_map() -> None:
    with pytest.raises(ValueError, match="no effect on a street map"):
        _generate("grid_city", driving_cycle=DrivingCycle.constant())


def test_straight_lines_are_the_default_also_after_using_a_street_map() -> None:
    maker = InstanceMaker(seed=2)
    args = (
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
    )
    before = maker.generate_one(*args, context=ProblemContext.VRPL)
    maker.generate_one(*args, context=ProblemContext.VRPL, streets="old_town")
    after = maker.generate_one(*args, context=ProblemContext.VRPL)
    assert before.scenario.network.streets is None
    assert before.to_dict() == after.to_dict()


def test_suite_uses_another_map_for_every_instance(tmp_path) -> None:
    rows = InstanceMaker(seed=1).generate_suite(
        tmp_path,
        per_size=2,
        sizes=[ScenarioSize.XS],
        context=ProblemContext.VRPB,
        streets=StreetPreset.OLD_TOWN,
    )
    assert all(row["feasible"] for row in rows)
    maps = [
        json.loads(p.read_text())["scenario"]["network"]["streets"]
        for p in sorted(tmp_path.glob("EMG*.json"))
    ]
    assert len(maps) == 2
    assert maps[0] != maps[1]


def test_evrptw_export_replaces_detours_by_a_lower_speed(tmp_path) -> None:
    """Readers of the file use straight lines, so times must fit those distances."""
    scenario = _generate("grid_city", ProblemContext.VRPL).scenario
    network = scenario.network
    path = tmp_path / "streets.txt"
    save_evrptw(scenario, path, approximate=True)
    speed = float(path.read_text().split("average Velocity /")[1].split("/")[0])
    pairs = [(a, b) for a in network.nodes for b in network.nodes]
    straight_km = sum(math.dist(a.location, b.location) for a, b in pairs) / 1_000.0
    minutes = sum(network.time(a.name, b.name) for a, b in pairs)
    assert speed == pytest.approx(straight_km / minutes)
