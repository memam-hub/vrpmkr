"""Integration tests: export for learning algorithms."""

import pytest
from conftest import generate

from vrpmkr import ProblemContext

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("context", "columns"),
    [
        (
            ProblemContext.DARP,
            {"pickup_xy", "delivery_xy", "load", "tw_pickup", "tw_delivery"},
        ),
        (ProblemContext.VRPMDP, {"stop_xy", "load_pickup", "load_delivery", "tw"}),
    ],
)
def test_requests_are_normalized(maker, context, columns) -> None:
    scenario = generate(maker, context=context).scenario
    rows = scenario.to_learning_features()["requests"]
    assert [row.pop("name") for row in rows] == list(scenario.requests)
    for row in rows:
        assert set(row) == columns
        for value in row.values():
            for number in value if isinstance(value, (list, tuple)) else [value]:
                assert -1.1 <= number <= 1.1


def test_meta_contains_denormalization_constants(maker) -> None:
    instance = generate(maker, context=ProblemContext.VRPB, nr_depots=2)
    features = instance.scenario.to_learning_features()
    assert features["meta"]["context"] == str(ProblemContext.VRPB)
    assert features["meta"]["nr_depots"] == 2
    norm = features["meta"]["normalization"]
    assert norm["time_upper_bound"] > 0
    assert norm["max_load"] > 0
    assert len(features["depots"]) == 2
    assert len(features["stations"]) == len(instance.scenario.stations)
