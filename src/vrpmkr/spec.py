"""
Scenario vocabulary: sizes, spatial/temporal/stress classes, problem contexts, and the
scenario specification.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, TypeVar

from .core import FreightAgent, FreightRequest, PassengerAgent, PassengerRequest

_T = TypeVar("_T")


class ScenarioSize(StrEnum):
    """Scenario size: X-Small, Small, Medium, Large, X-Large, XX-Large, and Custom."""

    XS = "XS"
    S = "S"
    M = "M"
    L = "L"
    XL = "XL"
    XXL = "XXL"
    CUSTOM = "CTM"


class ScenarioType(StrEnum):
    """Scenario type: Random, Clustered, or Mixed (random + clusters) spatial layout."""

    RANDOM = "R"
    CLUSTERED = "C"
    MIXED = "M"


class ScenarioArrival(StrEnum):
    """Scenario arrival time windows: Increasing, Overlapping."""

    INCREASING = "I"
    OVERLAPPING = "O"


class ScenarioTiming(StrEnum):
    """Scenario timing: Tight, Loose."""

    TIGHT = "T"
    LOOSE = "L"


class ScenarioStress(StrEnum):
    """Scenario CS Stress: Normal, Stress."""

    NORMAL = "N"
    STRESS = "S"


class ProblemContext(StrEnum):
    """
    Supported problem contexts (VRP/DARP family). Each context fixes the request
    class (PassengerRequest vs FreightRequest), the agent class (PassengerAgent vs
    FreightAgent), and the agent load state (empty/full) when leaving/returning to
    its depot -- see PROBLEM_CONTEXT_CONFIG. Problems are exclusive: a single scenario
    uses exactly one context, and therefore exactly one request/agent kind.

    DARP: Dial-a-Ride Problem, passenger pickup+delivery, agents start/end empty.
    VRPPD: General freight pickup-and-delivery. Each stop may deliver, pickup, or
        both, in any combination. Agents are dispatched pre-loaded with exactly enough
        to make their first assigned stop's delivery feasible (see "as_needed" below).
    VRPB: Pure backhaul. Every stop only picks up load; agents start empty and end full.
    VRPL: Pure delivery/linehaul. Every stop only delivers load; agents start full and
        end empty.
    VRPMDP: Mixed delivery-then-pickup. Every stop both delivers and picks up load.
        Agents are dispatched pre-loaded with exactly enough to make their first
        assigned stop's delivery feasible (see "as_needed" below).
    """

    DARP = "DARP"
    VRPPD = "VRPPD"
    VRPB = "VRPB"
    VRPL = "VRPL"
    VRPMDP = "VRPMDP"


@dataclass(frozen=True)
class ProblemContextConfig:
    """
    Fixed generation-policy configuration for a given ProblemContext.

    Attributes:
        request_cls: Concrete request class used by this context.
        agent_cls: Concrete agent class used by this context.
        start_load: Agent load state when leaving its depot: "empty", "full", or
            "as_needed". "as_needed" defers the decision until an otherwise-idle
            agent's first stop is actually assigned (see
            solvers.ConstructiveHeuristic): the agent is dispatched
            pre-loaded with exactly that stop's load_delivery (0 for a pickup-only
            first stop), which is the only choice that's feasible regardless of
            which stop ends up being assigned first to which agent -- a fixed
            "empty" is infeasible for any first stop requiring a delivery (you
            cannot deliver what you do not carry), and a fixed "full" can overflow
            on the first stop's pickup instead. Needed by contexts whose stops combine
            delivery and pickup (VRPMDP, VRPPD): a fixed empty/full start works
            for VRPB/VRPL because every stop there is one-directional only.
        end_load: Agent load state ("empty" or "full") when returning to its depot.
            Not itself enforced as a hard postcondition due to the integer-nature (see
            solvers.ConstructiveHeuristic), just the natural tendency that
            the request generation policy produces.
        stop_policy: For freight contexts, which FreightRequest fields generated
            requests are restricted to use: "pickup_only", "delivery_only", "mixed",
            or "any" (an unconstrained mix of all three). "na" for contexts that do not
            use FreightRequest, i.e., DARP.
    """

    request_cls: type[PassengerRequest | FreightRequest]
    agent_cls: type[PassengerAgent | FreightAgent]
    start_load: str
    end_load: str
    stop_policy: str


PROBLEM_CONTEXT_CONFIG: dict[ProblemContext, ProblemContextConfig] = {
    ProblemContext.DARP: ProblemContextConfig(
        PassengerRequest, PassengerAgent, "empty", "empty", "na"
    ),
    ProblemContext.VRPPD: ProblemContextConfig(
        FreightRequest, FreightAgent, "as_needed", "empty", "any"
    ),
    ProblemContext.VRPB: ProblemContextConfig(
        FreightRequest, FreightAgent, "empty", "full", "pickup_only"
    ),
    ProblemContext.VRPL: ProblemContextConfig(
        FreightRequest, FreightAgent, "full", "empty", "delivery_only"
    ),
    ProblemContext.VRPMDP: ProblemContextConfig(
        FreightRequest, FreightAgent, "as_needed", "empty", "mixed"
    ),
}


class RequestLoadClass(StrEnum):
    """
    Per-request load class for sampling requests: Light, Medium, Heavy.
    Sampled as a percentage of a reference agent capacity (the largest
    agent_pool template's max_load, or the context default if no pool is
    given), rounded up. The percentage range itself is RequestKind-specific
    (see InstanceMaker.LOAD_CLASS_CAPACITY_FRACTIONS):
        - DARP-like (PASSENGER): LIGHT 10-30%, MEDIUM 30-50%, HEAVY 50-90%.
        - VRP-like (FREIGHT): LIGHT 2-8%, MEDIUM 8-12%, HEAVY 12-16%, inferred
            from Solomon (1987).
    """

    LIGHT = "L"
    MEDIUM = "M"
    HEAVY = "H"


class RequestDistanceClass(StrEnum):
    """
    DARP-like (PASSENGER) only. Per-request pickup-delivery distance class: Near,
    Intermediate, Far. Samples the Euclidean spatial distance in meters between
    pickup and delivery nodes:
        - NEAR: [1_000, 3_000]
        - INTERMEDIATE: [3_000, 6_000].
        - FAR: >=8_000 m (uncapped besides the grid's own extent).
    """

    NEAR = "N"
    INTERMEDIATE = "I"
    FAR = "F"


class RequestTimingClass(StrEnum):
    """
    DARP-like (PASSENGER) only. Per-request routing timing class: Exact,
    Detour, Late. Scales the direct pickup-to-delivery travel time to
    determine the (earliest) time window at the delivery node:
        - EXACT: 1.0x direct travel time (tightest -- delivery window opens
        instantly when the direct trip would finish).
        - DETOUR: 1.2-1.5x, uniformly sampled (some slack, e.g. sharing the
        ride with another passenger's stop in between).
        - LATE: 1.8-2.5x, uniformly sampled (loosest -- most schedule slack).
    """

    EXACT = "E"
    DETOUR = "D"
    LATE = "L"


class RequestTimeWindowClass(StrEnum):
    """
    Per-request time-window width class: Tight, Loose. Width is uniformly
    sampled within the class's range (see InstanceMaker._sample_tw_width),
    and the range itself is RequestKind-specific -- freight windows are
    wider than passenger's, since freight service commitments are naturally
    looser than a DARP pickup:
        - DARP-like (PASSENGER): TIGHT 10-15 min, LOOSE 15-30 min.
        - VRP-like (FREIGHT): TIGHT 30-60 min, LOOSE 60-240 min, cf.
            Solomon (1987). Some stops have no window at all (see
            InstanceMaker.freight_window_share).
    """

    TIGHT = "T"
    LOOSE = "L"


@dataclass
class ScenarioSpec:
    """
    Identifies a scenario and configures its generation. An imported scenario (e.g., from
    a benchmark file) has only a label, size=CUSTOM, and a context; the generation
    settings are None.

    Attributes:
        context: Problem context (DARP, VRPPD, VRPB, VRPL, VRPMDP), fixing which
            request/agent classes and depot load policy the scenario uses.
        size: Scenario size (requests/stations/duplicates count ranges, plus a
            fleet-growth safety cap). Every scenario has one or more VRP/DARP-like
            depots; the fleet size itself is grown dynamically rather than sampled.
        type: Random, Clustered, or Mixed spatial layout.
        timing: Tight or Loose request time windows.
        arrival: Increasing or Overlapping request arrival time windows.
        stress: Normal or Stress test. Whether to use an enlarged grid to stress-test
            CS/depot reachability.
        index: Scenario index within its (size, type, load, timing) group.
        seed: Random seed, for reproducible generation.
        label: Name of an imported scenario. None for generated ones, whose name is made
            from their settings.
    """

    size: ScenarioSize
    type: ScenarioType | None = None
    arrival: ScenarioArrival | None = None
    timing: ScenarioTiming | None = None
    stress: ScenarioStress | None = None
    index: int | None = None
    seed: int | None = None
    context: ProblemContext = ProblemContext.DARP
    label: str | None = None

    def __post_init__(self) -> None:
        settings = (self.type, self.arrival, self.timing, self.stress)
        numbers = (self.index, self.seed)
        if self.label is None and None in (*settings, *numbers):
            raise ValueError("a scenario needs either a label or all settings")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScenarioSpec:
        """Create a specification from a dict with (at least) the keys of to_dict()."""

        def _get(key: str, convert: Callable[[Any], _T]) -> _T | None:
            value = data.get(key)
            return None if value is None else convert(value)

        return cls(
            size=ScenarioSize(data["size"]),
            type=_get("type", ScenarioType),
            arrival=_get("arrival", ScenarioArrival),
            timing=_get("timing", ScenarioTiming),
            stress=_get("stress", ScenarioStress),
            index=_get("index", int),
            seed=_get("seed", int),
            context=ProblemContext(data["context"]),
            label=_get("label", str),
        )

    @property
    def name(self) -> str:
        if self.label is not None:
            return self.label
        return (
            f"EMG_{self.context}_{self.size}_{self.index:03d}_{self.type}_"
            f"{self.arrival}_{self.timing}_{self.stress}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"name": self.name}
