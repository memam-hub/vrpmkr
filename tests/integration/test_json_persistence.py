"""Integration tests: to_json/from_json."""

import pytest

from vrpmkr import (
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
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


def test_serialization_is_consistent(maker, tmp_path) -> None:
    instance = maker.generate_one(
        ScenarioSize.XS,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
    )
    path1 = tmp_path / "a.json"
    path2 = tmp_path / "b.json"
    instance.to_json(str(path1))
    reloaded = ProblemInstance.from_json(str(path1))
    reloaded.to_json(str(path2))
    assert path1.read_text() == path2.read_text()
