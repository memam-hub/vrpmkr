"""
Regression tests: recorded results of fixed seeds.

If a value changes without an intended change of the generator or the heuristic, that is
a bug. After an intended change, update the values and explain why in CHANGELOG.md.
"""

import json

import pytest
from conftest import generate

from vrpmkr import InstanceMaker, ProblemContext, ScenarioSize, ScenarioType

pytestmark = pytest.mark.regression

DARP, VRPB = ProblemContext.DARP, ProblemContext.VRPB
RANDOM = ScenarioType.RANDOM
NO_STATIONS = {"max_agents": 3, "requests": 4, "stations": 0, "duplicates": 0}

# size XS and seed 42: (context, type) -> (agents, requests, objective)
GOLDEN = {
    (DARP, RANDOM): (1, 3, 80.88615675584913),
    (VRPB, RANDOM): (1, 6, 85.43210494688716),
    (ProblemContext.VRPL, RANDOM): (1, 6, 85.43210494688716),
    (ProblemContext.VRPMDP, RANDOM): (4, 6, 253.75821680468584),
    (ProblemContext.VRPPD, RANDOM): (1, 6, 84.50971032334024),
    (DARP, ScenarioType.CLUSTERED): (1, 3, 64.72770379114772),
    (VRPB, ScenarioType.CLUSTERED): (1, 6, 73.67322050292535),
    (DARP, ScenarioType.MIXED): (1, 3, 62.15116385750225),
    (VRPB, ScenarioType.MIXED): (1, 6, 88.15823418111358),
}


def _summary(instance) -> tuple[int, int, float]:
    data = instance.scenario.generation_data
    objective = instance.solution.solution_info.objective
    return data["nr_agents"], data["nr_requests"], objective


@pytest.mark.parametrize(("context", "spatial_type"), list(GOLDEN))
def test_seed_gives_the_recorded_result(context, spatial_type) -> None:
    instance = generate(
        InstanceMaker(seed=42), ScenarioSize.XS, context, spatial_type=spatial_type
    )
    assert _summary(instance) == pytest.approx(GOLDEN[context, spatial_type])


def test_seed_without_stations_gives_the_recorded_result() -> None:
    instance = generate(
        InstanceMaker(seed=42), ScenarioSize.CUSTOM, DARP, custom_counts=NO_STATIONS
    )
    assert _summary(instance) == pytest.approx((1, 4, 90.30295502914346))


def test_fresh_instance_makers_reproduce_identical_output() -> None:
    first, second = (
        generate(
            InstanceMaker(seed=99),
            context=ProblemContext.VRPMDP,
            spatial_type=ScenarioType.CLUSTERED,
        )
        for _ in range(2)
    )
    assert json.dumps(first.scenario.to_dict()) == json.dumps(second.scenario.to_dict())
    solutions = [i.solution.to_dict() for i in (first, second)]
    assert solutions[0] == solutions[1]
