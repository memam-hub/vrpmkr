"""
Scenario vocabulary: sizes, spatial/temporal classes, problem contexts, and the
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


class ClusteredEnds(StrEnum):
    """
    Which ends of the rides are in the clusters of a clustered or mixed scenario. The
    other ends are at a random distance and direction, or, on a street map, where the
    demand is.
    """

    PICKUPS = "pickups"
    DELIVERIES = "deliveries"


class ProblemContext(StrEnum):
    """
    Kind of problem. Each one fixes the class of the requests and agents, and the load
    with which agents leave and return to their depot (see PROBLEM_CONTEXT_CONFIG). A
    scenario has exactly one context.

    DARP: Dial-a-ride: passengers with a pickup and a delivery.
    VRPPD: General pickup and delivery: every stop delivers, picks up, or does both.
    VRPB: Backhaul: every stop only picks up.
    VRPL: Linehaul: every stop only delivers.
    VRPMDP: Mixed delivery and pickup: every stop first delivers, then picks up.
    """

    DARP = "DARP"
    VRPPD = "VRPPD"
    VRPB = "VRPB"
    VRPL = "VRPL"
    VRPMDP = "VRPMDP"


@dataclass(frozen=True)
class ProblemContextConfig:
    """
    What a problem context fixes.

    Attributes:
        request_cls: Class of the requests.
        agent_cls: Class that all agents must have.
        start_load: Load when an agent leaves its depot: "empty", "full", or
            "as_needed", i.e., the smallest load that covers every delivery on its
            route. The latter is for stops that both deliver and pick up: an empty agent
            could not deliver, and a full one could not pick up.
        end_load: Load when an agent returns, "empty" or "full". It follows from the
            requests, and is not enforced.
        stop_policy: What a freight stop does: "pickup_only", "delivery_only", "mixed"
            (both), or "any". "na" for passengers.
        name_prefix: Start of the names of generated scenarios and their files.
    """

    request_cls: type[PassengerRequest | FreightRequest]
    agent_cls: type[PassengerAgent | FreightAgent]
    start_load: str
    end_load: str
    stop_policy: str
    name_prefix: str


PROBLEM_CONTEXT_CONFIG: dict[ProblemContext, ProblemContextConfig] = {
    ProblemContext.DARP: ProblemContextConfig(
        PassengerRequest, PassengerAgent, "empty", "empty", "na", "RRP"
    ),
    ProblemContext.VRPPD: ProblemContextConfig(
        FreightRequest, FreightAgent, "as_needed", "empty", "any", "FRP-X"
    ),
    ProblemContext.VRPB: ProblemContextConfig(
        FreightRequest, FreightAgent, "empty", "full", "pickup_only", "FRP-P"
    ),
    ProblemContext.VRPL: ProblemContextConfig(
        FreightRequest, FreightAgent, "full", "empty", "delivery_only", "FRP-D"
    ),
    ProblemContext.VRPMDP: ProblemContextConfig(
        FreightRequest, FreightAgent, "as_needed", "empty", "mixed", "FRP-DP"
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
    When the delivery window of a passenger request opens, as a multiple of the direct
    trip after the pickup:
        - EXACT: 1.0, i.e., as soon as a direct trip can arrive.
        - DETOUR: 1.2-1.5, which leaves time to serve another passenger on the way.
        - LATE: 1.8-2.5.
    """

    EXACT = "E"
    DETOUR = "D"
    LATE = "L"


class RequestTimeWindowClass(StrEnum):
    """
    Width of the time windows (see InstanceMaker.TW_WIDTH_MIN_BY_CLASS):
        - Passengers: TIGHT 10-15 min, LOOSE 15-30 min.
        - Freight: TIGHT 30-60 min, LOOSE 60-240 min. Some stops have no window at all
          (see InstanceMaker.freight_window_share).
    """

    TIGHT = "T"
    LOOSE = "L"


@dataclass
class ScenarioSpec:
    """
    Name and settings of a scenario. An imported scenario (e.g., from a benchmark file)
    has only a label, size=CUSTOM, and a context; the generation settings are None.

    Attributes:
        context: Problem context.
        size: Size class: the ranges for the number of requests, stations, and station
            copies, and the largest fleet.
        type: Spatial layout: random, clustered, or mixed.
        timing: Tight or loose schedule and time windows.
        arrival: Increasing or overlapping opening times of the requests.
        index: Number of the scenario within its (size, type, arrival, timing) group.
        seed: Random seed.
        label: Name of an imported scenario. None for generated ones, whose name is made
            from their settings.
        index_digits: Smallest number of digits of the index in the name.
    """

    size: ScenarioSize
    type: ScenarioType | None = None
    arrival: ScenarioArrival | None = None
    timing: ScenarioTiming | None = None
    index: int | None = None
    seed: int | None = None
    context: ProblemContext = ProblemContext.DARP
    label: str | None = None
    index_digits: int = 2

    def __post_init__(self) -> None:
        settings = (self.type, self.arrival, self.timing)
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
            index=_get("index", int),
            seed=_get("seed", int),
            context=ProblemContext(data["context"]),
            label=_get("label", str),
            index_digits=_get("index_digits", int) or 2,
        )

    @property
    def name(self) -> str:
        """The label, or prefix, size, index, and the letters of the settings."""
        if self.label is not None:
            return self.label
        prefix = PROBLEM_CONTEXT_CONFIG[self.context].name_prefix
        index = str(self.index).zfill(self.index_digits)
        settings = f"{self.type}{self.arrival}{self.timing}"
        return f"{prefix}_{self.size}_{index}_{settings}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"name": self.name}
