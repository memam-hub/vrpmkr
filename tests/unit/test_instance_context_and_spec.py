"""Unit tests for ProblemContext/PROBLEM_CONTEXT_CONFIG and ScenarioSpec."""

import pytest

from evrpgen import (
    PROBLEM_CONTEXT_CONFIG,
    FreightAgent,
    FreightRequest,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.unit

VALID_REQUEST_AGENT_PAIRS = {
    (PassengerRequest, PassengerAgent),
    (FreightRequest, FreightAgent),
}


class TestProblemContextConfig:
    def test_every_context_has_a_config(self) -> None:
        for context in ProblemContext:
            assert context in PROBLEM_CONTEXT_CONFIG

    def test_every_config_uses_a_valid_request_agent_pairing(self) -> None:
        for cfg in PROBLEM_CONTEXT_CONFIG.values():
            assert (cfg.request_cls, cfg.agent_cls) in VALID_REQUEST_AGENT_PAIRS

    def test_load_states_are_valid(self) -> None:
        for cfg in PROBLEM_CONTEXT_CONFIG.values():
            assert cfg.start_load in {"empty", "full", "as_needed"}
            assert cfg.end_load in {"empty", "full"}

    def test_stop_policy_is_na_iff_darp(self) -> None:
        for context, cfg in PROBLEM_CONTEXT_CONFIG.items():
            if context == ProblemContext.DARP:
                assert cfg.stop_policy == "na"
                assert cfg.request_cls is PassengerRequest
            else:
                assert cfg.stop_policy in {
                    "pickup_only",
                    "delivery_only",
                    "mixed",
                    "any",
                }
                assert cfg.request_cls is FreightRequest

    @pytest.mark.parametrize(
        "context,expected_start,expected_end",
        [
            (ProblemContext.VRPB, "empty", "full"),
            (ProblemContext.VRPL, "full", "empty"),
            (ProblemContext.VRPMDP, "as_needed", "empty"),
            (ProblemContext.VRPPD, "as_needed", "empty"),
            (ProblemContext.DARP, "empty", "empty"),
        ],
    )
    def test_specific_context_load_policy(
        self, context, expected_start, expected_end
    ) -> None:
        cfg = PROBLEM_CONTEXT_CONFIG[context]
        assert cfg.start_load == expected_start
        assert cfg.end_load == expected_end


class TestScenarioSpecName:
    def _spec(self, **overrides) -> ScenarioSpec:
        defaults = dict(  # noqa: C408
            size=ScenarioSize.S,
            type=ScenarioType.RANDOM,
            arrival=ScenarioArrival.INCREASING,
            timing=ScenarioTiming.LOOSE,
            stress=ScenarioStress.NORMAL,
            index=1,
            seed=1,
            context=ProblemContext.DARP,
        )
        defaults.update(overrides)
        return ScenarioSpec(**defaults)

    def test_name_contains_every_discriminating_field(self) -> None:
        spec = self._spec()
        name = spec.name
        assert str(spec.context) in name
        assert str(spec.size) in name
        assert str(spec.type) in name
        assert str(spec.arrival) in name
        assert str(spec.timing) in name
        assert str(spec.stress) in name
        assert f"{spec.index:03d}" in name

    @pytest.mark.parametrize(
        "field,value",
        [
            ("context", ProblemContext.VRPB),
            ("size", ScenarioSize.L),
            ("type", ScenarioType.CLUSTERED),
            ("arrival", ScenarioArrival.OVERLAPPING),
            ("timing", ScenarioTiming.TIGHT),
            ("stress", ScenarioStress.STRESS),
            ("index", 2),
        ],
    )
    def test_changing_any_field_changes_the_name(self, field, value) -> None:
        base = self._spec()
        changed = self._spec(**{field: value})
        assert base.name != changed.name

    def test_default_context_is_darp(self) -> None:
        spec = ScenarioSpec(
            size=ScenarioSize.S,
            type=ScenarioType.RANDOM,
            arrival=ScenarioArrival.INCREASING,
            timing=ScenarioTiming.LOOSE,
            stress=ScenarioStress.NORMAL,
            index=1,
            seed=1,
        )
        assert spec.context == ProblemContext.DARP
