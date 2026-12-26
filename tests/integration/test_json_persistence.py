"""Integration test: saving an instance and loading it again."""

import json

import pytest
from conftest import generate, town_map

from vrpmkr import ProblemContext, ProblemInstance, StreetMap

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPB])
def test_to_json_from_json_round_trip(maker, tmp_path, context) -> None:
    instance = generate(maker, context=context)
    loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "instance.json"))
    loaded.solution.validate_solution_feasibility()
    assert json.dumps(loaded.to_dict()) == json.dumps(instance.to_dict())


def _texts(instance: ProblemInstance) -> tuple[str, str]:
    return json.dumps(instance.to_dict()), json.dumps(instance.recipe().to_dict())


@pytest.mark.parametrize("map_name", ["maps/map.json", "map.json", "../map.json"])
@pytest.mark.parametrize("is_generated", [True, False])
def test_map_can_have_its_own_file(maker, tmp_path, map_name, is_generated) -> None:
    streets = town_map("small_town")
    if not is_generated:
        streets = StreetMap.from_dict(streets.to_dict())
    folder = tmp_path / "suite"
    instance = generate(maker, streets=streets)
    path = instance.to_json(folder / "a.json", map_file=folder / map_name)
    assert "crossings" not in (folder / "a.json").read_text("utf-8")
    loaded = ProblemInstance.from_json(path)
    assert _texts(loaded) == _texts(instance)
    # files can be moved together, and saved again as one file
    moved = (tmp_path / "suite").rename(tmp_path / "moved")
    again = ProblemInstance.from_json(moved / "a.json")
    alone = ProblemInstance.from_json(again.to_json(tmp_path / "alone.json"))
    assert _texts(alone) == _texts(instance)


def test_missing_or_other_map_file_is_rejected(maker, tmp_path) -> None:
    instance = generate(maker, streets=town_map("small_town"))
    map_file = tmp_path / "map.json"
    path = instance.to_json(tmp_path / "a.json", map_file)
    with pytest.raises(ValueError, match="in a file of its own"):
        ProblemInstance.from_dict(json.loads((tmp_path / "a.json").read_text("utf-8")))
    town_map("small_town", seed=12).to_json(map_file)
    with pytest.raises(ValueError, match="not the street map of the instance"):
        ProblemInstance.from_json(path)
    with pytest.raises(ValueError, match="not the street map of the instance"):
        instance.to_json(tmp_path / "b.json", map_file)
    map_file.unlink()
    with pytest.raises(FileNotFoundError, match="keep both"):
        ProblemInstance.from_json(path)
