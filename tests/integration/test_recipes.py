"""Integration tests: recreating instances from recipes."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from vrpmkr import (
    BatterySwapStation,
    ChargingStation,
    DrivingCycle,
    FreightAgent,
    InstanceMaker,
    LinearFreightAgent,
    PassengerAgent,
    ProblemContext,
    ProblemInstance,
    RecipeError,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.registry import UnknownAgentTypeError, UnknownStationTypeError

HERE = {"location": (0.0, 0.0), "node_idx": 0}


class CustomAgent(FreightAgent):
    AGENT_TYPE = "custom_agent"


class CustomStation(ChargingStation):
    STATION_TYPE = "custom_station"


def _generate(maker: InstanceMaker | None = None, **kwargs: Any) -> ProblemInstance:
    arguments: dict[str, Any] = {
        "size": ScenarioSize.S,
        "type": ScenarioType.MIXED,
        "arrival": ScenarioArrival.OVERLAPPING,
        "timing": ScenarioTiming.TIGHT,
        "context": ProblemContext.VRPL,
    }
    return (maker or InstanceMaker(seed=3)).generate_one(**(arguments | kwargs))


def _assert_same(first: ProblemInstance, second: ProblemInstance) -> None:
    assert json.loads(json.dumps(first.to_dict())) == json.loads(
        json.dumps(second.to_dict())
    )


@pytest.mark.parametrize("context", list(ProblemContext))
def test_recipe_recreates_the_instance(context, tmp_path) -> None:
    instance = _generate(context=context)
    path = instance.recipe().save(tmp_path / "instance.recipe.json")
    _assert_same(InstanceMaker.from_recipe(path), instance)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "nr_depots": 2,
            "agent_pool": [
                (FreightAgent(**HERE, soc_beg=0.4), "depot_2"),
                (LinearFreightAgent(**HERE), "depot_1"),
                (
                    FreightAgent(**HERE, driving_cycle=DrivingCycle.constant(25)),
                    "depot_1",
                ),
            ],
        },
        {
            "size": ScenarioSize.M,
            "context": ProblemContext.DARP,
            "agent_pool": [(PassengerAgent(**HERE, soc_beg=0.5), "depot_1")],
            "station_pool": [
                BatterySwapStation(**HERE),
                ChargingStation(**HERE, kind="slow"),
            ],
        },
        {"driving_cycle": DrivingCycle.constant(30)},
        {"limits": ScenarioLimits(max_delay_min=0.0), "index": 7, "seed": 11},
        {
            "size": ScenarioSize.CUSTOM,
            "custom_counts": {
                "max_agents": 6,
                "requests": 9,
                "stations": 2,
                "duplicates": 3,
            },
        },
    ],
    ids=["agent_pool", "station_pool", "driving_cycle", "limits", "custom_counts"],
)
def test_recipe_keeps_every_argument(kwargs) -> None:
    instance = _generate(**kwargs)
    _assert_same(InstanceMaker.from_recipe(instance.recipe()), instance)


def test_recipe_keeps_the_settings_of_the_maker() -> None:
    maker = InstanceMaker(seed=3)
    maker.freight_window_share = 0.2
    maker.initial_charge = (0.3, 0.35)
    ranges = maker.size_ranges
    for by_size in ranges.values():
        by_size[ScenarioSize.S]["requests"] = (17, 17)
    maker.size_ranges = ranges
    instance = _generate(maker)
    assert len(instance.scenario.requests) == 17
    _assert_same(InstanceMaker.from_recipe(instance.recipe()), instance)


def test_recipe_does_not_change_with_the_objects_it_was_made_from() -> None:
    agent = FreightAgent(**HERE, soc_beg=0.5)
    instance = _generate(agent_pool=[(agent, "depot_1")])
    agent.soc_beg = 0.9
    _assert_same(InstanceMaker.from_recipe(instance.recipe()), instance)


def test_custom_classes_have_to_be_given() -> None:
    instance = _generate(
        size=ScenarioSize.CUSTOM,
        custom_counts={"max_agents": 6, "requests": 6, "stations": 2, "duplicates": 3},
        agent_pool=[(CustomAgent(**HERE), "depot_1")],
        station_pool=[CustomStation(**HERE)],
    )
    recipe = instance.recipe()
    agents = {"custom_agent": CustomAgent}
    with pytest.raises(UnknownAgentTypeError, match="agent_registry"):
        InstanceMaker.from_recipe(recipe)
    with pytest.raises(UnknownStationTypeError, match="station_registry"):
        InstanceMaker.from_recipe(recipe, agents)
    again = InstanceMaker.from_recipe(recipe, agents, {"custom_station": CustomStation})
    _assert_same(again, instance)


def test_loaded_instance_keeps_its_recipe(tmp_path) -> None:
    instance = _generate()
    loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "instance.json"))
    assert loaded.recipe() == instance.recipe()


def test_changed_scenario_has_no_recipe() -> None:
    instance = _generate()
    next(iter(instance.scenario.requests.values())).tw_late += 1.0
    with pytest.raises(RecipeError, match="changed after its generation"):
        instance.recipe()


def test_other_result_is_rejected() -> None:
    recipe = _generate().recipe()
    edited = replace(recipe, inputs=recipe.inputs | {"seed": 4})
    with pytest.raises(RecipeError, match="differs from the original"):
        InstanceMaker.from_recipe(edited)


def test_other_generator_version_is_rejected(monkeypatch) -> None:
    recipe = _generate().recipe()
    monkeypatch.setattr(
        "vrpmkr.recipe.GENERATOR_RELEASES",
        {"scenario": {recipe.generators["scenario"]: "0.4.0", 98: "0.5.0"}},
    )
    with pytest.raises(RecipeError, match=r"release: 0\.4\.0"):
        InstanceMaker.from_recipe(recipe)
    with pytest.raises(RecipeError, match="unknown to this version"):
        InstanceMaker.from_recipe(replace(recipe, generators={"scenario": 99}))
    with pytest.raises(RecipeError, match="uses the generators"):
        InstanceMaker.from_recipe(replace(recipe, generators={"map": 1}))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"schema": 99}, "schema version 99"),
        ({"schema": None}, "schema version None"),
        ({"extra": 1}, "not a valid recipe"),
    ],
)
def test_invalid_recipe_is_rejected(change, message, tmp_path) -> None:
    data = _generate().recipe().to_dict() | change
    path = Path(tmp_path / "recipe.json")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RecipeError, match=message):
        InstanceMaker.from_recipe(path)


def test_instance_file_is_not_a_recipe(tmp_path) -> None:
    path = _generate().to_json(tmp_path / "instance.json")
    with pytest.raises(RecipeError, match="no schema version"):
        InstanceMaker.from_recipe(path)


def test_suite_saves_a_recipe_for_each_instance(tmp_path) -> None:
    rows = InstanceMaker(seed=1).generate_suite(
        tmp_path, per_size=3, sizes=[ScenarioSize.XS], context=ProblemContext.VRPB
    )
    for row in rows:
        loaded = ProblemInstance.from_json(row["instance_file"])
        _assert_same(InstanceMaker.from_recipe(row["recipe_file"]), loaded)
