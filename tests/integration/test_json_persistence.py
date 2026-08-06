"""Integration tests: to_json/from_json and InstanceMaker.load_from_json."""

import pytest

from evrpgen import (
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPB])
def test_to_json_from_json_round_trip(maker, tmp_path, context) -> None:
    instance = maker.generate_one(
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
    )
    path = tmp_path / "instance.json"
    instance.to_json(str(path))

    reloaded = ProblemInstance.from_json(str(path))
    reloaded.solution.validate_solution_feasibility()
    assert reloaded.scenario.spec.name == instance.scenario.spec.name
    assert (
        reloaded.solution.solution_info.objective
        == instance.solution.solution_info.objective
    )


def test_load_from_json_regenerates_from_recorded_parameters(maker, tmp_path) -> None:
    instance = maker.generate_one(
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPPD,
        nr_depots=2,
    )
    path = tmp_path / "instance.json"
    instance.to_json(str(path))

    regenerated = maker.load_from_json(str(path))
    regenerated.solution.validate_solution_feasibility()
    assert regenerated.scenario.spec.name == instance.scenario.spec.name
    assert (
        regenerated.solution.solution_info.objective
        == instance.solution.solution_info.objective
    )


def test_serialization_is_consistent(maker, tmp_path) -> None:
    instance = maker.generate_one(
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
    )
    path1 = tmp_path / "a.json"
    path2 = tmp_path / "b.json"
    instance.to_json(str(path1))
    reloaded = ProblemInstance.from_json(str(path1))
    reloaded.to_json(str(path2))
    assert path1.read_text() == path2.read_text()
