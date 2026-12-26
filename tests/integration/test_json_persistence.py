"""Integration test: saving an instance and loading it again."""

import json

import pytest
from conftest import generate

from vrpmkr import ProblemContext, ProblemInstance

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPB])
def test_to_json_from_json_round_trip(maker, tmp_path, context) -> None:
    instance = generate(maker, context=context)
    loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "instance.json"))
    loaded.solution.validate_solution_feasibility()
    assert json.dumps(loaded.to_dict()) == json.dumps(instance.to_dict())
