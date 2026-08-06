"""Integration tests: to_learning_features() output shape and value ranges."""

import pytest

from evrpgen import (
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration

NORM_TOLERANCE = 1.10  # normalized values should stay within roughly [0, ~1.05]


def test_passenger_feature_rows_have_expected_shape(maker) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.DARP,
    )
    features = instance.scenario.to_learning_features()
    assert len(features["requests"]) == len(instance.scenario.requests)
    for row in features["requests"]:
        assert set(row) == {
            "name",
            "pickup_xy",
            "delivery_xy",
            "load",
            "tw_pickup",
            "tw_delivery",
        }
        assert -NORM_TOLERANCE <= row["load"] <= NORM_TOLERANCE
        for value in (
            *row["pickup_xy"],
            *row["delivery_xy"],
            *row["tw_pickup"],
            *row["tw_delivery"],
        ):
            assert -NORM_TOLERANCE <= value <= NORM_TOLERANCE


def test_freight_feature_rows_have_expected_shape(maker) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPMDP,
    )
    features = instance.scenario.to_learning_features()
    assert len(features["requests"]) == len(instance.scenario.requests)
    for row in features["requests"]:
        assert set(row) == {
            "name",
            "stop_xy",
            "load_pickup",
            "load_delivery",
            "tw",
        }
        for value in (
            *row["stop_xy"],
            row["load_pickup"],
            row["load_delivery"],
            *row["tw"],
        ):
            assert -NORM_TOLERANCE <= value <= NORM_TOLERANCE


def test_meta_contains_denormalization_constants(maker) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        nr_depots=2,
    )
    features = instance.scenario.to_learning_features()
    assert features["meta"]["context"] == str(ProblemContext.VRPB)
    assert features["meta"]["nr_depots"] == 2
    norm = features["meta"]["normalization"]
    assert norm["time_upper_bound"] > 0
    assert norm["max_load"] > 0
    assert len(features["depots"]) == 2
    assert len(features["stations"]) == len(instance.scenario.stations)
