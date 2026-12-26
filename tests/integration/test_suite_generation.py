"""
Integration tests: generate_suite (manifest shape, feasibility, reproducibility,
and combination coverage).
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import ORIGIN

from vrpmkr import (
    FreightAgent,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    RecipeError,
    ScenarioLimits,
    ScenarioSize,
    ScenarioType,
    SuiteRecipe,
    TownStyle,
)

pytestmark = pytest.mark.integration

SMALL_TOWN = TownStyle.small_town()


def test_suite_generates_one_row_per_scenario_all_feasible(tmp_path) -> None:
    maker = InstanceMaker(seed=123)
    manifest = maker.generate_suite(
        outdir=tmp_path / "suite",
        base_seed=123,
        per_size=6,
        sizes=[ScenarioSize.XS, ScenarioSize.S],
        plots=False,
        validate=True,
        context=ProblemContext.VRPMDP,
        nr_depots=2,
    )
    assert len(manifest) == 12
    assert all(row["feasible"] for row in manifest)
    assert (tmp_path / "suite").exists()


def _files(folder: Path) -> dict[str, bytes]:
    """All files but the manifest, which holds the generation times."""
    return {
        path.name: path.read_bytes()
        for path in folder.iterdir()
        if not path.name.startswith("manifest")
    }


@pytest.mark.parametrize(
    ("arguments", "maps"),
    [
        ({"context": ProblemContext.VRPB, "nr_depots": 2}, set()),
        ({"context": ProblemContext.DARP, "streets": SMALL_TOWN}, {"map.json"}),
        (
            {
                "context": ProblemContext.VRPL,
                "streets": SMALL_TOWN,
                "map_per_size": True,
                "agent_pool": [(FreightAgent(**ORIGIN, soc_beg=0.5), "depot_1")],
                "station_pool": [],
                "limits": ScenarioLimits(max_delay_min=0.0),
            },
            {"map_XS.json", "map_S.json"},
        ),
        ({"context": ProblemContext.VRPL, "streets": "own"}, {"map.json"}),
    ],
    ids=["straight_lines", "one_map", "map_per_size", "own_map"],
)
def test_recipe_recreates_every_file(arguments, maps, town, tmp_path) -> None:
    if arguments.get("streets") == "own":
        arguments = arguments | {"streets": town}
    maker = InstanceMaker()
    maker.freight_window_share = 0.5
    maker.seed_step_by_size = dict.fromkeys(ScenarioSize, 77)
    sizes = [ScenarioSize.XS, ScenarioSize.S]
    maker.generate_suite(tmp_path / "a", 7, 2, sizes, **arguments)
    recipe = tmp_path / "a" / "suite.recipe.json"
    InstanceMaker.suite_from_recipe(recipe, tmp_path / "b")
    files = _files(tmp_path / "a")
    assert files == _files(tmp_path / "b")
    assert len(files) == 4 + len(maps) + 1
    assert {name for name in files if name.startswith("map")} == maps


def test_instances_share_the_map_but_not_depots_and_stations(tmp_path) -> None:
    rows = InstanceMaker().generate_suite(
        tmp_path, per_size=3, sizes=[ScenarioSize.S], streets=SMALL_TOWN
    )
    instances = [ProblemInstance.from_json(tmp_path / r["instance_file"]) for r in rows]
    first, *others = (i.scenario for i in instances)
    for other in others:
        assert other.network.streets is first.network.streets
        for places in ("depots", "stations"):
            here, there = getattr(first, places), getattr(other, places)
            assert {tuple(p.location) for p in here.values()} != {
                tuple(p.location) for p in there.values()
            }
    # one instance alone can be recreated or saved with its map, too
    again = InstanceMaker.from_recipe(instances[0].recipe())
    assert json.dumps(again.scenario.to_dict()) == json.dumps(first.to_dict())
    alone = instances[0].to_json(tmp_path / "elsewhere" / "alone.json")
    assert ProblemInstance.from_json(alone).to_dict() == instances[0].to_dict()


def test_half_of_the_clustered_rides_have_clustered_deliveries(tmp_path) -> None:
    rows = InstanceMaker().generate_suite(
        tmp_path, per_size=24, sizes=[ScenarioSize.XS], validate=False
    )
    ends = {"pickups": set(), "deliveries": set()}
    for row in rows:
        settings = row["type"], row["arrival"], row["timing"]
        if row["type"] == ScenarioType.RANDOM:
            assert row["clustered_ends"] is None
        else:
            ends[row["clustered_ends"]].add(settings)
    assert ends["pickups"] == ends["deliveries"]
    assert len(ends["pickups"]) == 8


def test_changed_suite_recipe_is_rejected(tmp_path) -> None:
    sizes = [ScenarioSize.XS]
    InstanceMaker().generate_suite(tmp_path, per_size=1, sizes=sizes)
    recipe = SuiteRecipe.load(tmp_path / "suite.recipe.json")
    edited = replace(recipe, inputs=recipe.inputs | {"base_seed": 1})
    with pytest.raises(RecipeError, match="differs from the original"):
        InstanceMaker.suite_from_recipe(edited, tmp_path / "b")


def test_large_suites_have_names_that_sort_well(tmp_path) -> None:
    maker = InstanceMaker()
    counts = {"max_agents": 2, "requests": 1, "stations": 0, "duplicates": 0}
    rows = maker.generate_suite(
        tmp_path, per_size=100, sizes=[ScenarioSize.CUSTOM], custom_counts=counts
    )
    names = [row["name"] for row in rows]
    assert names[0].startswith("RRP_CTM_001_")
    assert names == sorted(names)


def test_suite_covers_all_combination_dimensions(tmp_path) -> None:
    maker = InstanceMaker(seed=1)
    manifest = maker.generate_suite(
        outdir=tmp_path / "suite",
        base_seed=1,
        per_size=24,
        sizes=[ScenarioSize.XS],
        plots=False,
        validate=True,
        context=ProblemContext.DARP,
    )
    assert len({row["type"] for row in manifest}) == 3  # RANDOM/CLUSTERED/MIXED
    assert len({row["arrival"] for row in manifest}) == 2  # INCREASING/OVERLAPPING
    assert len({row["timing"] for row in manifest}) == 2  # TIGHT/LOOSE
