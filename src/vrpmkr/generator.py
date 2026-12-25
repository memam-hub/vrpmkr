"""
EV/generic VRP and DARP scenario generator.
The generator creates capacity- and SoC-feasible pseudo-random scenarios for
MILP/Heuristics/Metaheuristics testing. Each scenario is generated from an
explicit seed, so running <generate_one(...)> with the same arguments reproduces
the same scenario and the same constructive heuristic solution.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
import zlib
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from . import __version__, registry
from .core import (
    AnyRequest,
    BaseAgent,
    BaseStation,
    ChargingStation,
    DepotNode,
    FreightRequest,
    PassengerRequest,
    RequestKind,
    Validator,
)
from .driving_cycles import DrivingCycle, DrivingProfile, TrafficLevel
from .instance import (
    ProblemInstance,
)
from .network import Network
from .recipe import (
    InstanceRecipe,
    RecipeError,
    generator_versions,
    scenario_checksum,
)
from .scenario import (
    ProblemScenario,
    ScenarioFeasibilityError,
    ScenarioLimits,
)
from .solution import (
    SolutionGenerationError,
)
from .spec import (
    PROBLEM_CONTEXT_CONFIG,
    ProblemContext,
    ProblemContextConfig,
    RequestDistanceClass,
    RequestLoadClass,
    RequestTimeWindowClass,
    RequestTimingClass,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioTiming,
    ScenarioType,
)
from .streets import LandUse, Point, RoadClass, StreetMap
from .towns import TownStyle


class InstanceGenerationError(RuntimeError):
    """Raised when a feasible instance (scenario/solution) could not be constructed."""


class _Purpose(StrEnum):
    """What happens at a request location. Decides which land uses are suitable."""

    HOME = "home"  # a ride starts or ends at home
    ACTIVITY = "activity"  # work, shopping, school, or a visit to a doctor
    DELIVERY = "delivery"  # freight, also if something is picked up as well
    PICKUP = "pickup"


class InstanceMaker:
    """
    Generates reproducible, capacity- and SoC-feasible VRP/DARP instances (scenario with
    constructive heuristic solution for each) from an explicit random seed.
    """

    GRID_MIN = 10_000
    GRID_MAX = 20_000
    BLOCK_SIZE = 1_000
    NR_BLOCKS = 10
    LOCATION_BUFFER_M = 500.0
    STREET_BUFFER_M = 50.0  # the same on street maps
    # Clustered/Mixed spatial family: k clusters, each a truncated 2D Gaussian in
    # meters (real density gradient, not a uniform disk). Cluster count scales
    # with request count so density stays roughly constant across scenario sizes;
    # per-cluster weight (demand share) and sigma are randomized so clusters
    # aren't all the same size.
    CLUSTER_COUNT_MIN = 2
    CLUSTER_COUNT_MAX = 6
    REQUESTS_PER_CLUSTER = 8
    CLUSTER_SIGMA_M = 700.0
    CLUSTER_TRUNCATION_SIGMAS = 3.0
    CLUSTER_MIN_SEPARATION_FACTOR = 1.5
    CLUSTER_EDGE_MARGIN_M = 1_500.0
    MIX_RATIO_RANGE = (0.3, 0.7)
    # DARP-like Euclidean distance ranges (meters) between pickup and delivery nodes
    # for each RequestDistanceClass; FAR's upper bound is filled in per-call from
    # the current grid extent.
    _DIST_CLASS_RANGES_M: ClassVar[
        dict[RequestDistanceClass, tuple[float, float | None]]
    ] = {
        RequestDistanceClass.NEAR: (1_000.0, 3_000.0),
        RequestDistanceClass.INTERMEDIATE: (3_000.0, 6_000.0),
        RequestDistanceClass.FAR: (6_000.0, None),
    }

    def __init__(
        self, seed: int | None = None, context: ProblemContext | None = None
    ) -> None:
        """
        Args:
            seed: Default random seed for generate_one/generate_suite calls
                that Do not override it.
            context: Optional. A context binding this maker for its entire lifetime.
                If given, generate_one/generate_suite cannot be invoked with a
                *different* context. This unlocks the custom-class registry features
                (register_agent_class/register_station_class/link_agent_stations);
                they are only meaningful once a context is fixed.
                If omitted (default), context= is a normal, freely overridable
                per-call argument for generate_xx, and the registry features are
                unavailable for this maker.
        """
        self.seed = seed
        self.context: ProblemContext | None = (
            ProblemContext(context) if context is not None else None
        )
        self._agent_registry: dict[str, type[BaseAgent]] = {}
        self._station_registry: dict[str, type[BaseStation]] = {}
        # based on scenario size: ranges of max_agents (fleet-growth safety cap),
        # requests, cs, and duplicates. The depot count is not size-dependent: every
        # scenario uses exactly one VRP/DARP-like depot (unless multiple agents
        # are bounded to different depots). Nested by RequestKind: DARP-like
        # and VRP-like get fully independent, explicitly defined, constant tables.
        self.size_ranges: dict[
            RequestKind, dict[ScenarioSize, dict[str, tuple[int, int]]]
        ] = {
            RequestKind.PASSENGER: {
                ScenarioSize.XS: {
                    "max_agents": (3, 5),
                    "requests": (3, 6),
                    "stations": (0, 1),
                    "duplicates": (0, 1),
                },
                ScenarioSize.S: {
                    "max_agents": (3, 6),
                    "requests": (5, 8),
                    "stations": (0, 2),
                    "duplicates": (0, 1),
                },
                ScenarioSize.M: {
                    "max_agents": (5, 9),
                    "requests": (10, 15),
                    "stations": (2, 3),
                    "duplicates": (1, 3),
                },
                ScenarioSize.L: {
                    "max_agents": (9, 18),
                    "requests": (20, 25),
                    "stations": (4, 5),
                    "duplicates": (3, 4),
                },
                ScenarioSize.XL: {
                    "max_agents": (10, 45),
                    "requests": (30, 50),
                    "stations": (4, 5),
                    "duplicates": (4, 8),
                },
                ScenarioSize.XXL: {
                    "max_agents": (16, 80),
                    "requests": (60, 80),
                    "stations": (4, 5),
                    "duplicates": (4, 10),
                },
            },
            RequestKind.FREIGHT: {
                ScenarioSize.XS: {
                    "max_agents": (3, 5),
                    "requests": (6, 12),
                    "stations": (0, 1),
                    "duplicates": (0, 1),
                },
                ScenarioSize.S: {
                    "max_agents": (3, 6),
                    "requests": (10, 16),
                    "stations": (0, 2),
                    "duplicates": (0, 1),
                },
                ScenarioSize.M: {
                    "max_agents": (5, 9),
                    "requests": (20, 30),
                    "stations": (2, 3),
                    "duplicates": (1, 3),
                },
                ScenarioSize.L: {
                    "max_agents": (25, 60),
                    "requests": (40, 50),
                    "stations": (5, 6),
                    "duplicates": (9, 12),
                },
                ScenarioSize.XL: {
                    "max_agents": (70, 110),
                    "requests": (60, 100),
                    "stations": (6, 8),
                    "duplicates": (13, 18),
                },
                ScenarioSize.XXL: {
                    "max_agents": (130, 180),
                    "requests": (120, 160),
                    "stations": (7, 9),
                    "duplicates": (18, 24),
                },
            },
        }
        # seed offset per size when generating a balanced suite (<generate_suite>);
        # protected + exposed via the seed_step_by_size property.
        self.seed_step_by_size: dict[ScenarioSize, int] = {
            ScenarioSize.XS: 100,
            ScenarioSize.S: 1_000,
            ScenarioSize.M: 10_000,
            ScenarioSize.L: 20_000,
            ScenarioSize.XL: 30_000,
            ScenarioSize.XXL: 40_000,
            ScenarioSize.CUSTOM: 12_345,
        }
        self.freight_window_share = 0.75
        self.initial_charge = (0.8, 1.0)
        self._rng = random.Random(seed)
        self._used_locations: list[tuple[float, float]] = []
        self._type: ScenarioType = ScenarioType.RANDOM
        self._clusters: list[dict] | None = None
        self._mix_ratio = 1.0
        self._grid_min = self.GRID_MIN
        self._grid_max = self.GRID_MAX
        self._nr_blocks = self.NR_BLOCKS
        self._streets: StreetMap | None = None
        self._demand_areas: list[np.ndarray] = []
        self._demand_samplers: dict[tuple[int, _Purpose], Callable[[float], Point]] = {}

    @property
    def size_ranges(
        self,
    ) -> dict[RequestKind, dict[ScenarioSize, dict[str, tuple[int, int]]]]:
        """
        Per-(RequestKind, size) (max_agents, requests, stations, duplicates)
        sampling ranges used by generate_one/generate_suite for every
        ScenarioSize except CUSTOM (which takes exact counts instead, see
        custom_counts). Nested by RequestKind (PASSENGER = DARP-like,
        FREIGHT = VRP-like), since VRP-like requests create half as many
        request nodes per (pickup + delivery) compared to DARP-like.
        Returns a copy, so mutating the returned dict in place cannot
        silently bypass the setter's validation: reassign the property instead.
        """
        return copy.deepcopy(self._size_ranges)

    @size_ranges.setter
    def size_ranges(
        self,
        value: dict[RequestKind, dict[ScenarioSize, dict[str, tuple[int, int]]]],
    ) -> None:
        """Setter (with validation) to accept user-defined size ranges."""

        Validator.has_exact_keys("size_ranges", value, set(RequestKind))
        expected_sizes = {s for s in ScenarioSize if s != ScenarioSize.CUSTOM}
        expected_keys = {"max_agents", "requests", "stations", "duplicates"}
        for request_kind, by_size in value.items():
            Validator.is_instance(f"size_ranges[{request_kind}]", by_size, dict)
            Validator.has_exact_keys(
                f"size_ranges[{request_kind}]", by_size, expected_sizes
            )
            for size, ranges in by_size.items():
                prefix = f"size_ranges[{request_kind}][{size}]"
                Validator.is_instance(prefix, ranges, dict)
                Validator.has_exact_keys(prefix, ranges, expected_keys)
                for key, bounds in ranges.items():
                    Validator.is_instance(f"{prefix}[{key}]", bounds, tuple)
                    if len(bounds) != 2:
                        raise ValueError(
                            f"{prefix}[{key}] must be a (low, high) tuple, "
                            f"got {bounds!r}"
                        )
                    lo, hi = bounds
                    Validator.is_non_negative(f"{prefix}[{key}][0]", lo)
                    Validator.is_non_negative(f"{prefix}[{key}][1]", hi)
                    Validator.is_less_equal(
                        f"{prefix}[{key}][0]", lo, f"{prefix}[{key}][1]", hi
                    )
        self._size_ranges = copy.deepcopy(value)

    @property
    def freight_window_share(self) -> float:
        """
        Expected share (0 to 1) of freight requests with their own time window. The
        others can be served all day. Defaults to 0.75, close to the average over the
        instances of Solomon (1987).
        """
        return self._freight_window_share

    @freight_window_share.setter
    def freight_window_share(self, value: float) -> None:
        """Setter (with validation) to accept a user-defined share."""
        Validator.is_between("freight_window_share", value, 0.0, 1.0)
        self._freight_window_share = value

    @property
    def initial_charge(self) -> tuple[float, float]:
        """
        Range (0 to 1) from which the initial charge of each default agent is drawn.
        Defaults to 0.8-1.0, with which agents rarely need to charge. Lower values, such
        as 0.3-0.35, make charging common. Agents from an agent_pool are not affected:
        they keep the soc_beg of their template.
        """
        return self._initial_charge

    @initial_charge.setter
    def initial_charge(self, value: tuple[float, float]) -> None:
        """Setter (with validation) to accept a user-defined range."""
        low, high = value
        Validator.is_between("initial_charge[0]", low, 0.0, 1.0)
        Validator.is_between("initial_charge[1]", high, 0.0, 1.0)
        Validator.is_less_equal("initial_charge[0]", low, "initial_charge[1]", high)
        self._initial_charge = (float(low), float(high))

    @property
    def seed_step_by_size(self) -> dict[ScenarioSize, int]:
        """
        Per-size seed offset used by generate_suite to decorrelate seeds
        across sizes. Returns a copy to avoid silent mutation.
        """
        return copy.deepcopy(self._seed_step_by_size)

    @seed_step_by_size.setter
    def seed_step_by_size(self, value: dict[ScenarioSize, int]) -> None:
        """Setter (with validation) to accept user-defined seed steps."""
        Validator.has_exact_keys("seed_step_by_size", value, set(ScenarioSize))
        for size, step in value.items():
            Validator.is_positive(f"seed_step_by_size[{size}]", step)
        self._seed_step_by_size = dict(value)

    def _require_bound_context(self, feature_name: str) -> ProblemContext:
        """
        Raise a clear error if this maker has no bound context; a registry
        feature needs one (to know which agent/station shapes are valid).

        Args:
            feature_name: The required context-specific feature name.

        Raises:
            ValueError: If this maker has no bound context.
        """
        if self.context is None:
            raise ValueError(
                f"{feature_name} requires an InstanceMaker bound to a context "
                "(InstanceMaker(seed=..., context=...)); this maker has none."
            )
        return self.context

    def register_agent_class(self, agent_type: str, cls: type[BaseAgent]) -> None:
        """
        Register a custom BaseAgent subclass under agent_type, so instances of
        it can be reloaded from JSON later (via ProblemScenario.from_dict/
        InstanceMaker.load_from_json). Only usable on a context-bound maker (see
        __init__); cls must match the expected AgentKind of this maker's context;
        e.g., a freight-context maker cannot register a passenger agent class.

        Args:
            agent_type: Registry key (should match cls.AGENT_TYPE).
            cls: The concrete BaseAgent subclass to register.

        Raises:
            ValueError: If this maker has no bound context, cls is not a
                BaseAgent subclass, or cls.KIND doesn't match the bound
                context's expected agent kind.
        """
        context = self._require_bound_context("register_agent_class")
        if not (isinstance(cls, type) and issubclass(cls, BaseAgent)):
            raise ValueError(  # noqa: TRY004 -- ValueError used uniformly for validation
                f"cls must be a BaseAgent subclass, got {cls!r}"
            )
        expected_kind = PROBLEM_CONTEXT_CONFIG[context].agent_cls.KIND
        if cls.KIND != expected_kind:
            raise ValueError(
                f"{cls.__name__}.KIND is {cls.KIND!r}, but this maker is bound "
                f"to context {context!r}, which expects agent kind "
                f"{expected_kind!r}."
            )
        self._agent_registry[agent_type] = cls

    def register_station_class(self, kind: str, cls: type[BaseStation]) -> None:
        """
        Register a custom BaseStation subclass under kind, so instances of it
        can be reloaded from JSON later. Only usable on a context-bound maker.

        Args:
            kind: Registry key (should match cls.STATION_TYPE).
            cls: The concrete BaseStation subclass to register.

        Raises:
            ValueError: If this maker has no bound context or cls is not a
                BaseStation subclass.
        """
        self._require_bound_context("register_station_class")
        if not (isinstance(cls, type) and issubclass(cls, BaseStation)):
            raise ValueError(  # noqa: TRY004 -- ValueError used uniformly for validation
                f"cls must be a BaseStation subclass, got {cls!r}"
            )
        self._station_registry[kind] = cls

    def link_agent_stations(self, agent: BaseAgent, station_kinds: list[str]) -> None:
        """
        Set agent.compatible_station_kinds to station_kinds, after validating
        every kind in it is essentially resolvable.

        Args:
            agent: The agent instance to link (mutated in place).
            station_kinds: Station kinds this agent may be replenished at.

        Raises:
            ValueError: If any kind in station_kinds is not resolvable.
        """
        classes = set(self._station_registry.values()) | set(
            registry.BUILTIN_STATION_REGISTRY.values()
        )
        known = (
            set(self._station_registry)
            | set(registry.BUILTIN_STATION_REGISTRY)
            | {cls.DEFAULT_KIND for cls in classes}
        )
        unknown = [k for k in station_kinds if k not in known]
        if unknown:
            raise ValueError(
                f"Unknown station kind(s) {unknown!r} -- not registered on this "
                f"maker and not a built-in kind. Known kinds: {sorted(known)}."
            )
        agent.compatible_station_kinds = list(station_kinds)

    def _resolve_context(self, context: ProblemContext | None) -> ProblemContext:
        """
        Resolve the context= argument to generate_one/generate_suite against
        this maker's bound context (if any):
            - omitted -> use the bound context (or ProblemContext.DARP if unbound,
                preserving pre-binding defaults);
            - given and matching (or maker unbound) -> use it;
            - given and disagreeing with a bound context -> raise.
        """
        if context is None:
            return self.context if self.context is not None else ProblemContext.DARP
        context = ProblemContext(context)
        if self.context is not None and context != self.context:
            raise ValueError(
                f"This InstanceMaker is bound to context {self.context!r}; "
                f"called with a different context={context!r}. Construct a "
                "separate InstanceMaker for a different context."
            )
        return context

    def generate_one(
        self,
        size: ScenarioSize,
        type: ScenarioType,
        arrival: ScenarioArrival,
        timing: ScenarioTiming,
        index: int = 1,
        seed: int | None = None,
        max_attempts: int = 300,
        custom_counts: dict[str, int] | None = None,
        context: ProblemContext | None = None,
        nr_depots: int = 1,
        agent_pool: list[tuple[BaseAgent, str]] | None = None,
        station_pool: list[BaseStation] | None = None,
        driving_cycle: DrivingCycle | None = None,
        limits: ScenarioLimits | None = None,
        streets: StreetMap | TownStyle | None = None,
        traffic: TrafficLevel = TrafficLevel.DENSE,
    ) -> ProblemInstance:
        """
        Generate one reproducible instance; a scenario and its heuristic solution.

        Args:
            size: Scenario size (requests/stations/duplicates count ranges, plus a
                max_agents fleet-growth safety cap). The fleet itself is grown
                dynamically (see _build_candidate) rather than sampled to an exact
                count.
            type: Random, clustered, or mixed (partially clustered) spatial layout.
            arrival: Distribution of earliest pickup time windows for requests.
            timing: Tight or loose request time windows.
            index: Scenario index within its (size, type, arrival, timing) group.
            seed: Random seed, for reproducible generation. Falls back to <self.seed>.
            max_attempts: Maximum number of retries before giving up.
            custom_counts: Exact counts for a custom-size scenario. Required when
                size=ScenarioSize.CUSTOM. Expected keys are max_agents (fleet-growth
                cap), requests, stations, and duplicates.
            context: Problem context (DARP, VRPPD, VRPB, VRPL, VRPMDP). Fixes which
                request/agent classes are sampled and the agents' depot load policy.
                If this maker is bound to a context (see __init__), context= may be
                omitted (the bound context is used); passing a *different* one
                raises. If this maker is unbound, defaults to ProblemContext.DARP.
            nr_depots: Number of depots to place on the grid. Every agent is
                dispatched from, and returns to, exactly one of them.
            agent_pool: Optional. List of (agent_template, depot_name) pairs to
                randomly sample from as the fleet grows, so the caller can mix
                agent models/capacities and control dispatching depots. Every
                agent_template must be an instance of the context's agent class
                (see PROBLEM_CONTEXT_CONFIG) and every depot_name must be one of
                the nr_depots generated depot names ("depot_1", "depot_2", ...).
                Defaults to one default-preset agent per generated depot (cycled
                round-robin as the fleet grows).
            station_pool: Optional. List of station templates (any BaseStation
                subclass -- ChargingStation, BatterySwapStation, RefuelStation,
                or a custom one) to randomly sample from as stations are placed
                (cycled round-robin), so that different replenishment kinds can
                coexist in one instance. Defaults to one default-preset
                ChargingStation kind. Use InstanceMaker.link_agent_stations (or
                set agent.compatible_station_kinds directly) to restrict which
                agents can use which station kinds.
            driving_cycle: Optional. Driving cycle of all agents that do not have their
                own (see BaseAgent.driving_cycle). Defaults to DrivingCycle.wltc().
            limits: Optional. Hard limits on delay and ride time. Defaults to
                ScenarioLimits.default(context): up to 15 min of delay for DARP, and
                soft time windows without a limit for freight. For hard time windows,
                use ScenarioLimits(max_delay_min=0.0).
            streets: Optional. Street map, or the style of a town, e.g.,
                TownStyle.old_town(), for which a map is generated from the seed. All
                locations are then on the streets, and every agent takes its fastest
                route. Requests follow the demand of the streets; stations and depots are
                on main roads. By default, agents travel in straight lines.
            traffic: Optional. Traffic level. In light traffic, agents use the next
                faster phase of their driving cycle.

        Returns:
            ProblemInstance: The generated instance (scenario and heuristic solution).

        Raises:
            ValueError: If no seed is available, or context= disagrees with this
                maker's bound context (see __init__).
            InstanceGenerationError: If no feasible scenario could be built within
                max_attempts.
        """
        context = self._resolve_context(context)
        size, type, arrival, timing = (
            ScenarioSize(size),
            ScenarioType(type),
            ScenarioArrival(arrival),
            ScenarioTiming(timing),
        )
        Validator.is_positive("nr_depots", nr_depots)
        custom_counts = self._validate_custom_counts(size, custom_counts)
        seed = self.seed if seed is None else seed
        if seed is None:
            raise ValueError("A seed must be provided for reproducible generation.")
        if isinstance(streets, TownStyle):
            # one map for all attempts, with its own seed
            self._rng = random.Random(seed)
            streets = streets.make_map(self._rng.getrandbits(32))
        traffic = TrafficLevel(traffic)
        self._streets = streets
        spec = ScenarioSpec(
            size=size,
            type=type,
            arrival=arrival,
            timing=timing,
            index=index,
            seed=seed,
            context=context,
        )
        limits = limits or ScenarioLimits.default(context)
        inputs = self._recipe_inputs(
            spec,
            max_attempts,
            custom_counts,
            nr_depots,
            agent_pool,
            station_pool,
            driving_cycle,
            limits,
            streets,
            traffic,
        )
        last_error = ""
        for attempt in range(max_attempts):
            # deterministic retry stream for the same scenario seed
            self._rng = random.Random(seed + 10_000 * attempt)
            self._used_locations = []
            # spatial family: random (full grid) vs clustered/mixed. Cluster
            # geometry itself is set up in _build_candidate (it needs the sampled
            # request count and depot locations, which aren't known yet here);
            # self._type still needs to be set here since sample_depots/
            # sample_stations/sample_requests are all called from _build_candidate
            # in the same attempt
            self._type = type
            try:
                instance = self._build_candidate(
                    spec,
                    attempt,
                    custom_counts,
                    nr_depots,
                    agent_pool,
                    station_pool,
                    driving_cycle or DrivingCycle.wltc(),
                    limits,
                    traffic,
                )
            except (
                InstanceGenerationError,
                ScenarioFeasibilityError,
                SolutionGenerationError,
            ) as excp:
                last_error = str(excp)
                continue
            instance.scenario.generation_data["recipe"] = InstanceRecipe(
                inputs=inputs,
                checksum=scenario_checksum(instance.scenario),
                generators=generator_versions(
                    has_generated_map=streets is not None and streets.origin is not None
                ),
            ).to_dict()
            return instance
        raise InstanceGenerationError(
            f"Could not generate feasible {spec.name} after {max_attempts} attempts.\n Last error: {last_error}"
        )

    def generate_suite(
        self,
        outdir: str | Path,
        base_seed: int = 3_407,
        per_size: int = 48,
        sizes: list[ScenarioSize | str] | None = None,
        plots: bool = False,
        custom_counts: dict[str, int] | None = None,
        validate: bool = True,
        context: ProblemContext | None = None,
        nr_depots: int = 1,
        agent_pool: list[tuple[BaseAgent, str]] | None = None,
        station_pool: list[BaseStation] | None = None,
        driving_cycle: DrivingCycle | None = None,
        limits: ScenarioLimits | None = None,
        streets: StreetMap | TownStyle | None = None,
        traffic: TrafficLevel = TrafficLevel.DENSE,
    ) -> list[dict[str, Any]]:
        """
        Generate a balanced scenario suite for a single problem context.

        Balanced coverage is applied over scenario type, arrival, and timing for
        each size. With the default per_size=48, each of the 12 combinations is
        generated four times per size. Combination order is shuffled (deterministically,
        from base_seed) before being cycled through, so a per_size smaller than the
        number of combinations still samples diversely across type/arrival/timing
        instead of only the first few combinations.

        Args:
            outdir: Directory to save the generated scenario/solution JSON files to.
            base_seed: Base random seed; combined with a per-size offset and a stable
                hash of (combination, repetition) for reproducible, non-overlapping,
                well-decorrelated seeds across the whole suite.
            per_size: Number of scenarios to generate per size.
            sizes: Scenario sizes to generate. Defaults to all defined sizes.
            plots: Whether to generate plots using the default plot settings.
            custom_counts: Exact entity counts when sizes contains ScenarioSize.CUSTOM.
            validate: Whether to run validate_solution_feasibility() on every
                generated instance and record the outcome in the manifest.
            context: Problem context (DARP, VRPPD, VRPB, VRPL, VRPMDP) used for every
                scenario in the suite.
            nr_depots: Number of depots per generated scenario.
            agent_pool: Optional list of (agent_template, depot_name) pairs to sample
                agents from; see generate_one.
            driving_cycle: Optional driving cycle; see generate_one.
            limits: Optional hard limits on delay and ride time; see generate_one.
            streets: Optional street map for all instances, or the style of a town, for
                which every instance gets its own map; see generate_one.
            traffic: Optional traffic level; see generate_one.

        Returns:
            list[dict[str, Any]]: Manifest rows, one per generated scenario.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        context = self._resolve_context(context)
        manifest: list[dict[str, Any]] = []
        combos = [
            (i, j, k)
            for i in ScenarioType
            for j in ScenarioArrival
            for k in ScenarioTiming
        ]
        random.Random(base_seed).shuffle(combos)
        selected_sizes = [ScenarioSize(s) for s in (sizes or list(ScenarioSize))]
        if ScenarioSize.CUSTOM in selected_sizes:
            selected_sizes.remove(ScenarioSize.CUSTOM)  # forcibly remove it
        idx_total = 0
        nr_total = per_size * len(selected_sizes)
        for size in selected_sizes:
            print(f"------Generating scenarios of size {size}------")
            seed_step = self._seed_step_by_size[size]
            for idx in range(per_size):
                s_type, s_arrival, s_timing = combos[idx % len(combos)]
                repetition = idx // len(combos)
                s_idx = idx + 1
                s_seed = (
                    base_seed
                    + seed_step
                    + self._suite_seed_offset(
                        size, s_type, s_arrival, s_timing, repetition
                    )
                )
                t0 = time.perf_counter()
                instance = self.generate_one(
                    size=size,
                    type=s_type,
                    arrival=s_arrival,
                    timing=s_timing,
                    index=s_idx,
                    seed=s_seed,
                    custom_counts=(
                        custom_counts if size == ScenarioSize.CUSTOM else None
                    ),
                    context=context,
                    nr_depots=nr_depots,
                    agent_pool=agent_pool,
                    station_pool=station_pool,
                    driving_cycle=driving_cycle,
                    streets=streets,
                    traffic=traffic,
                    limits=limits,
                )
                generation_time_s = time.perf_counter() - t0

                paths = {}
                outfile = str(outdir / instance.scenario.spec.name) + ".json"
                paths["instance_file"] = instance.to_json(outfile)
                paths["recipe_file"] = instance.recipe().save(
                    outdir / f"{instance.scenario.spec.name}.recipe.json"
                )
                if plots:
                    paths.update(instance.plot(outdir))

                feasible = True
                if validate:
                    try:
                        instance.solution.validate_solution_feasibility()
                    except Exception as excp:  # noqa: BLE001 -- do not abort the batch
                        feasible = False
                        print(
                            f"  VALIDATION FAILED for {instance.scenario.spec.name}: {excp}"
                        )

                g = instance.scenario.generation_data
                manifest.append(
                    instance.scenario.spec.to_dict()
                    | paths
                    | {
                        "feasible": feasible,
                        "generation_time_s": generation_time_s,
                        "attempts": g.get("attempt", 0) + 1,
                        "nr_agents": g.get("nr_agents"),
                        "max_agents": g.get("max_agents"),
                        "fleet_growth_steps": g.get("fleet_growth_steps"),
                        "nr_requests": g.get("nr_requests"),
                    }
                )
                idx_total += 1
                print(f"Generated scenario: {instance.scenario.spec.name}")
                print(f"Progress: {idx + 1}/{per_size}, total: {idx_total}/{nr_total}")
            print("------------------------------------")
        self._write_manifest(manifest, outdir)
        return manifest

    @staticmethod
    def _suite_seed_offset(
        size: ScenarioSize,
        s_type: ScenarioType,
        s_arrival: ScenarioArrival,
        s_timing: ScenarioTiming,
        repetition: int,
    ) -> int:
        """
        Stable (process-independent) hash of a suite combination and repetition index
        (covering generation failures) to derive well-decorrelated, reproducible seeds
        in generate_suite(). Uses zlib.crc32 rather than Python's built-in hash(),
        since str hashing is salted per-process (PYTHONHASHSEED) and would break seed
        reproducibility across runs.
        """
        key = f"{size}|{s_type}|{s_arrival}|{s_timing}|{repetition}".encode()
        return zlib.crc32(key) % 1_000_000

    @classmethod
    def from_recipe(
        cls,
        recipe: InstanceRecipe | str | Path,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> ProblemInstance:
        """
        Recreate a generated instance from its recipe, see ProblemInstance.recipe.

        Args:
            recipe: The recipe, or the path of its JSON file.
            agent_registry: Optional. Custom agent classes in the recipe, by agent_type.
            station_registry: Optional. Custom station classes, by station_type.

        Returns:
            ProblemInstance: The same scenario with the same heuristic solution.

        Raises:
            RecipeError: If the recipe was made by another version of the generators, or
                if the result differs from the original.
            UnknownAgentTypeError: If a custom agent class is missing.
            UnknownStationTypeError: If a custom station class is missing.
        """
        if not isinstance(recipe, InstanceRecipe):
            recipe = InstanceRecipe.load(recipe)
        recipe.check_versions()
        inputs = copy.deepcopy(recipe.inputs)
        context = ProblemContext(inputs.pop("context"))
        size = ScenarioSize(inputs.pop("size"))
        agent_pool = inputs.pop("agent_pool")
        station_pool = inputs.pop("station_pool")
        driving_cycle = inputs.pop("driving_cycle")
        streets = inputs.pop("streets")
        if streets is None:
            street_map = None
        elif "style" in streets:
            street_map = TownStyle.from_dict(streets["style"]).make_map(streets["seed"])
        else:
            street_map = StreetMap.from_dict(streets)

        maker = cls(context=context)
        maker.freight_window_share = inputs.pop("freight_window_share")
        maker.initial_charge = inputs.pop("initial_charge")
        count_ranges = inputs.pop("count_ranges")
        if count_ranges is not None:
            size_ranges = maker.size_ranges
            size_ranges[PROBLEM_CONTEXT_CONFIG[context].request_cls.KIND][size] = {
                key: (low, high) for key, (low, high) in count_ranges.items()
            }
            maker.size_ranges = size_ranges
        instance = maker.generate_one(
            size=size,
            agent_pool=(
                None
                if agent_pool is None
                else [
                    (registry.agent_from_dict(agent, agent_registry), depot_name)
                    for agent, depot_name in agent_pool
                ]
            ),
            station_pool=(
                None
                if station_pool is None
                else [
                    registry.station_from_dict(station, station_registry)
                    for station in station_pool
                ]
            ),
            driving_cycle=(
                None if driving_cycle is None else DrivingCycle.from_dict(driving_cycle)
            ),
            streets=street_map,
            limits=ScenarioLimits.from_dict(inputs.pop("limits")),
            **inputs,
        )
        if instance.recipe().checksum != recipe.checksum:
            raise RecipeError(
                f"{instance.scenario.spec.name} differs from the original, which was "
                f"made with vrpmkr {recipe.vrpmkr_version} (this is {__version__}). "
                "Check that the recipe was not edited, and that custom classes are the "
                "same."
            )
        return instance

    def _recipe_inputs(
        self,
        spec: ScenarioSpec,
        max_attempts: int,
        custom_counts: dict[str, int] | None,
        nr_depots: int,
        agent_pool: list[tuple[BaseAgent, str]] | None,
        station_pool: list[BaseStation] | None,
        driving_cycle: DrivingCycle | None,
        limits: ScenarioLimits,
        streets: StreetMap | None,
        traffic: TrafficLevel,
    ) -> dict[str, Any]:
        """
        Collect what the result of generate_one depends on: its arguments, and the
        settings of this maker. None stands for a built-in default.
        """
        request_kind = PROBLEM_CONTEXT_CONFIG[spec.context].request_cls.KIND
        inputs = {
            "context": spec.context,
            "size": spec.size,
            "type": spec.type,
            "arrival": spec.arrival,
            "timing": spec.timing,
            "index": spec.index,
            "seed": spec.seed,
            "max_attempts": max_attempts,
            "custom_counts": custom_counts,
            "nr_depots": nr_depots,
            "agent_pool": (
                None
                if agent_pool is None
                else [(agent.to_dict(), depot_name) for agent, depot_name in agent_pool]
            ),
            "station_pool": (
                None
                if station_pool is None
                else [station.to_dict() for station in station_pool]
            ),
            "driving_cycle": (
                None if driving_cycle is None else driving_cycle.to_dict()
            ),
            "streets": (
                None if streets is None else streets.origin or streets.to_dict()
            ),
            "traffic": traffic,
            "limits": limits.to_dict(),
            "count_ranges": (
                None
                if spec.size == ScenarioSize.CUSTOM
                else self._size_ranges[request_kind][spec.size]
            ),
            "freight_window_share": self._freight_window_share,
            "initial_charge": self._initial_charge,
        }
        # an independent copy, with lists instead of tuples as after loading a file
        copied: dict[str, Any] = json.loads(json.dumps(inputs))
        return copied

    def load_from_json(self, file_json: str | Path) -> ProblemInstance:
        """
        Load a stored instance (scenario and solution) exactly as saved, without
        generation. Resolves custom agent/station classes via this maker's own
        registries (see register_agent_class/register_station_class), falling
        back to built-ins.

        Args:
            file_json: Path of the problem instance.
        """
        return ProblemInstance.from_json(
            file_json, self._agent_registry, self._station_registry
        )

    def _build_candidate(
        self,
        spec: ScenarioSpec,
        attempt: int,
        custom_counts: dict[str, int] | None,
        nr_depots: int,
        agent_pool: list[tuple[BaseAgent, str]] | None,
        station_pool: list[BaseStation] | None,
        driving_cycle: DrivingCycle,
        limits: ScenarioLimits,
        traffic: TrafficLevel,
    ) -> ProblemInstance:
        """
        Build one instance (scenario) candidate with its constructive solution.

        Fleet size is not sampled up front: depots are placed first, then a small
        fleet size (starting from a single capability-appropriate agent), for
        which the existing constructive heuristic succeeds is found, via
        exponential probing + binary search (see _grow_fleet), up to a per-size
        safety cap (max_agents). In other words, this follows `"start with one
        agent, after exhausting all available CS visits/insertions, add agents
        until it works"`, while reusing the constructive heuristic's own feasibility
        outcome as the growth signal, avoiding an expensive rebuild-from-scratch
        at every fleet size in-between.
        """
        cfg = PROBLEM_CONTEXT_CONFIG[spec.context]
        if spec.type is None or spec.arrival is None or spec.timing is None:
            raise ValueError("an imported scenario has no settings to generate from")
        counts = self._sample_counts(spec.size, spec.context, custom_counts)
        # Depots/stations are always placed on the full grid, independent of the
        # request spatial family.
        stations = self.sample_stations(counts["stations"], station_pool)
        depots = self.sample_depots(nr_depots, cfg.request_cls.KIND)
        self._setup_clusters(spec.type, counts["requests"])
        if agent_pool is not None:
            self._validate_agent_pool(agent_pool, depots, cfg)
            reference_max_load = max(template.max_load for template, _ in agent_pool)
        else:
            reference_max_load = cfg.agent_cls(location=(0.0, 0.0), node_idx=0).max_load
        requests = self.sample_requests(
            counts["requests"],
            spec.arrival,
            spec.timing,
            driving_cycle,
            spec.context,
            reference_max_load,
            agent_pool,
            depots,
            traffic,
        )

        def _try_build(nr_agents: int) -> tuple[ProblemInstance | None, str]:
            """Attempt one fleet size; returns (instance, "") on success, or
            (None, error) if infeasible."""
            agents = self.sample_agents(nr_agents, depots, spec.context, agent_pool)
            # Cheap pre-check: every request needs at least one agent able to
            # carry its peak load, regardless of routing/energy feasibility
            for r_name, request in requests.items():
                if not any(
                    agent.can_carry(request.peak_load) for agent in agents.values()
                ):
                    return None, f"{r_name} load is incompatible with every agent"
            # Duplicate count scales with the fleet as it grows, so charging
            # capacity is never the (unintended) reason a bigger fleet gets
            # rejected. If no physical stations exist, agents return to their
            # depots after energy depletion; new agents are dispatched.
            if counts["stations"] == 0:
                nr_duplicates = 0
            else:
                nr_duplicates = max(
                    counts["duplicates"],
                    math.ceil(nr_agents / counts["stations"]) - 1,
                )
            network = Network.from_data(
                agents,
                requests,
                stations,
                depots,
                nr_duplicates,
                driving_cycle,
                self._streets,
                traffic,
            )
            generation_data = spec.to_dict() | {
                "context": str(spec.context),
                "attempt": attempt,
                "nr_agents": len(agents),
                "max_agents": counts["max_agents"],
                "fleet_growth_steps": nr_agents,
                "nr_requests": len(requests),
                "nr_physical_cs": len(stations),
                "nr_duplicates_per_cs": nr_duplicates,
                "nr_total_cs_copies": len(stations) * (nr_duplicates + 1),
                "nr_depots": len(depots),
                "grid": (
                    {
                        "min_m": self._grid_min,
                        "max_m": self._grid_max,
                        "block_size_m": self.BLOCK_SIZE,
                        "nr_blocks": self._nr_blocks,
                    }
                    if self._streets is None
                    else None
                ),
                "workday_min": self.WORKDAY_MIN[cfg.request_cls.KIND],
                "clusters": self._clusters,
                "mix_ratio": (
                    self._mix_ratio if spec.type == ScenarioType.MIXED else None
                ),
            }
            try:
                scenario = ProblemScenario(
                    spec=spec,
                    agents=agents,
                    requests=requests,
                    stations=stations,
                    depots=depots,
                    nr_duplicates=nr_duplicates,
                    network=network,
                    generation_data=generation_data,
                    limits=limits,
                )
                return ProblemInstance(scenario=scenario, make_solution_in=True), ""
            except (ScenarioFeasibilityError, SolutionGenerationError) as excp:
                return None, str(excp)

        return self._grow_fleet(counts["max_agents"], _try_build)

    @staticmethod
    def _grow_fleet(
        max_agents: int,
        try_build: Callable[[int], tuple[ProblemInstance | None, str]],
    ) -> ProblemInstance:
        """
        Find a small feasible fleet size (1..max_agents), via exponential probing
        followed by binary search, rather than trying every size 1, 2, 3, ... in
        turn -- each build is a full network + constructive-heuristic pass, so for
        instances that end up needing a large fleet (more likely at bigger sizes,
        since the greedy heuristic's per-agent utilization degrades somewhat as
        request counts grow), a linear scan means O(needed) expensive builds
        where O(log(needed)) suffices.

        This assumes feasibility is (mostly) monotonic in fleet size -- more
        agents can only help, since the greedy heuristic could always leave an
        extra one unused -- which holds in practice but is not *strictly*
        guaranteed by a greedy constructive heuristic (a different fleet size
        can make different greedy choices upstream). In the rare case that
        assumption doesn't hold locally, this may return a slightly larger fleet
        than the true minimum, but it will still return a feasible instance:
        binary search only narrows within an already-confirmed-feasible upper
        bound, it never discards that bound.

        Args:
            max_agents: Upper bound (safety cap) on fleet size to try.
            try_build: Callable(nr_agents) -> (instance, error); instance is None
                and error is a message on failure.

        Returns:
            ProblemInstance: The instance built with a small feasible fleet.

        Raises:
            InstanceGenerationError: If no fleet size up to max_agents works.
        """
        best_n: int | None = None
        best_instance: ProblemInstance | None = None
        last_error = ""

        def probe(n: int) -> bool:
            # Only the smallest successful build found so far is kept in memory
            # (not every probed success): each ProblemInstance holds full trip
            # matrices, so retaining several at once (one per probe) would multiply
            # explode memory usage (with no benefit); only keep the current best
            nonlocal last_error, best_n, best_instance
            instance, error = try_build(n)
            if instance is not None:
                if best_n is None or n < best_n:
                    best_n, best_instance = n, instance
                return True
            last_error = error
            return False

        lo_fail = 0  # largest fleet size confirmed infeasible so far (0 = none)
        n = 1
        hi_success = None
        while n <= max_agents:
            if probe(n):
                hi_success = n
                break
            lo_fail = n
            n *= 2
        else:
            # Doubling overshot past max_agents without ever landing exactly on
            # it (e.g., lo_fail=2, next would be 4 > max_agents=3) and max_agents
            # itself was never tried. So, try it explicitly as a last resort
            # before giving up -- otherwise a fleet size that would have worked
            # was silently skipped
            if lo_fail < max_agents and probe(max_agents):
                hi_success = max_agents
        if hi_success is None or best_instance is None:
            raise InstanceGenerationError(
                f"could not build a feasible fleet within {max_agents} agents "
                f"(dynamic fleet growth); last error: {last_error}"
            )

        low, high = lo_fail + 1, hi_success - 1
        while low <= high:
            mid = (low + high) // 2
            if probe(mid):
                high = mid - 1
            else:
                low = mid + 1
        return best_instance

    @staticmethod
    def _validate_agent_pool(
        agent_pool: list[tuple[BaseAgent, str]],
        depots: dict[str, DepotNode],
        cfg: ProblemContextConfig,
    ) -> None:
        """
        Validate that every pool entry matches the context's expected agent kind and
        an existing generated depot. Checked via KIND to ensure custom user-defined
        BaseAgent subclasses are just as valid as the built-ins, provided that
        their KIND matches.
        """
        Validator.is_non_empty_dict("agent_pool", dict(enumerate(agent_pool)))
        for template, depot_name in agent_pool:
            Validator.is_instance("agent_pool template", template, BaseAgent)
            if template.KIND != cfg.agent_cls.KIND:
                raise ValueError(
                    f"agent_pool template {template!r} has KIND={template.KIND!r}, "
                    f"expected {cfg.agent_cls.KIND!r} for this context"
                )
            Validator.is_in("agent_pool depot_name", depot_name, set(depots))

    @staticmethod
    def _validate_custom_counts(
        size: ScenarioSize, custom_counts: dict[str, int] | None
    ) -> dict[str, int] | None:
        """Validate and normalize exact entity counts for a custom scenario size."""
        if size != ScenarioSize.CUSTOM:
            if custom_counts is not None:
                raise ValueError(
                    "custom_counts may only be given for ScenarioSize.CUSTOM"
                )
            return None
        if custom_counts is None:
            raise ValueError("custom_counts are required for ScenarioSize.CUSTOM")
        Validator.is_non_empty_dict("custom_counts", custom_counts)
        expected = {"max_agents", "requests", "stations", "duplicates"}
        Validator.has_exact_keys("custom_counts", custom_counts, expected)
        counts = {key: int(custom_counts[key]) for key in expected}
        for key in ("max_agents", "requests"):
            Validator.is_positive(f"custom_counts[{key}]", counts[key])
        Validator.is_non_negative("custom_counts[stations]", counts["stations"])
        Validator.is_non_negative("custom_counts[duplicates]", counts["duplicates"])
        # with no physical stations at all, agents must return to depot after
        # energy depletion (i.e., new agents disptach from depot), so
        # the CS-copy-vs-fleet-size sufficiency check below doesn't apply.
        # note: ConstructiveHeuristic's hub-reachability fallback
        if counts["stations"] > 0:
            nr_cs_copies = counts["stations"] * (counts["duplicates"] + 1)
            if nr_cs_copies < counts["max_agents"]:
                raise ValueError(
                    "custom_counts must provide at least as many total CS copies as "
                    f"max_agents, but had {nr_cs_copies} copies for "
                    f"{counts['max_agents']} max_agents"
                )
        return counts

    def _sample_counts(
        self,
        size: ScenarioSize,
        context: ProblemContext,
        custom_counts: dict[str, int] | None = None,
    ) -> dict[str, int]:
        """Get exact custom counts or sample entity counts for a standard size."""
        if size == ScenarioSize.CUSTOM:
            if custom_counts is None:
                raise ValueError("custom_counts are required for ScenarioSize.CUSTOM")
            return custom_counts.copy()
        request_kind = PROBLEM_CONTEXT_CONFIG[context].request_cls.KIND
        return {
            key: self._rng.randint(*value)
            for key, value in self._size_ranges[request_kind][size].items()
        }

    def sample_agents(
        self,
        nr_gen: int,
        depots: dict[str, DepotNode],
        context: ProblemContext,
        agent_pool: list[tuple[BaseAgent, str]] | None = None,
    ) -> dict[str, BaseAgent]:
        """
        Generate a fleet of <nr_gen> agents, each dispatched from (and returning to)
        one of the given depots.

        Default agents start with a random charge (see initial_charge). Agents from an
        agent_pool keep the soc_beg of their template.

        Args:
            nr_gen: Number of agents to generate.
            depots: Generated depots; every agent is assigned exactly one, by name.
            context: Problem context, fixing the agent class (and its default
                preset) used when agent_pool is not given.
            agent_pool: Optional list of (agent_template, depot_name) pairs to
                randomly sample from (cycled round-robin); every depot_name must be
                a key of <depots>. Defaults to one default-preset agent per depot.
        """
        Validator.is_positive("nr_gen", nr_gen)
        cfg = PROBLEM_CONTEXT_CONFIG[context]
        initial_charge = self._initial_charge if agent_pool is None else None
        if agent_pool is None:
            agent_pool = [
                (cfg.agent_cls(location=(0.0, 0.0), node_idx=0), depot_name)
                for depot_name in depots
            ]

        def _sample_agent(i: int) -> BaseAgent:
            template, depot_name = agent_pool[i % len(agent_pool)]
            depot = depots[depot_name]
            agent = copy.deepcopy(template)
            agent.location = depot.location
            agent.node_idx = 0
            agent.depot_name = depot_name
            if initial_charge is not None:
                agent.soc_beg = self._rng.uniform(*initial_charge)
            return agent

        return {cfg.agent_cls.make_name(i + 1): _sample_agent(i) for i in range(nr_gen)}

    def sample_requests(
        self,
        nr_gen: int,
        arrival: ScenarioArrival,
        timing: ScenarioTiming,
        driving_cycle: DrivingCycle,
        context: ProblemContext = ProblemContext.DARP,
        reference_max_load: float | None = None,
        agent_pool: list[tuple[BaseAgent, str]] | None = None,
        depots: dict[str, DepotNode] | None = None,
        traffic: TrafficLevel = TrafficLevel.DENSE,
    ) -> Mapping[str, AnyRequest]:
        """
        Generate a group of requests for the given context, balanced-cycling over
        distance/timing/time-window classes (passenger contexts) or load/time-window
        classes (freight contexts) while keeping random choices inside each class.
        Every request's earliest-service time follows the same arrival-time
        scheduling (increasing or overlapping sections) regardless of context, and
        every request fits into the working day (see WORKDAY_MIN).

        Args:
            reference_max_load: Reference capacity (in the context's agent
                class's native load unit) that light/medium/heavy load classes
                are sampled as a percentage of (10-30/30-50/50-90%, rounded
                up) -- typically the largest agent in the fleet's agent_pool,
                or the context's default agent preset's max_load if no pool is
                given. Defaults to a fresh default-preset agent's max_load.
            agent_pool: Optional. The time windows leave enough time for the slowest
                agent of the pool on each trip. Defaults to the built-in agent.
            depots: The depots. Only needed on a street map.
            traffic: Traffic level.
        """
        Validator.is_positive("nr_gen", nr_gen)
        arrival = ScenarioArrival(arrival)
        timing = ScenarioTiming(timing)
        cfg = PROBLEM_CONTEXT_CONFIG[context]
        # every agent can reach the first request in time from any depot, and be back at
        # any depot after the last one before the working day ends
        agents = (
            [cfg.agent_cls(location=(0.0, 0.0), node_idx=0)]
            if agent_pool is None
            else [agent for agent, _ in agent_pool]
        )
        profiles = {
            DrivingProfile(
                agent.driving_cycle or driving_cycle, agent.max_speed_km_h, traffic
            )
            for agent in agents
        }
        trip_time = self._slowest_trip_time(profiles)
        longest_there, longest_back = self._longest_trips_min(profiles, depots)
        service_end = self.WORKDAY_MIN[cfg.request_cls.KIND] - longest_back
        latest_start = service_end - self.LATEST_START_BUFFER_MIN
        if latest_start <= longest_there:
            raise ValueError(
                "the street map is too large: requests cannot be reached and left within "
                "a working day"
            )
        e_starts = self._sample_arrival_times(
            nr_gen,
            arrival,
            timing,
            longest_there,
            latest_start,
        )
        if reference_max_load is None:
            reference_max_load = cfg.agent_cls(location=(0.0, 0.0), node_idx=0).max_load
        if cfg.request_cls is PassengerRequest:
            return self._sample_passenger_requests(
                nr_gen,
                timing,
                trip_time,
                e_starts,
                reference_max_load,
                service_end,
            )
        return self._sample_freight_requests(
            nr_gen, timing, e_starts, cfg.stop_policy, reference_max_load, service_end
        )

    def _sample_arrival_times(
        self,
        nr_gen: int,
        arrival: ScenarioArrival,
        timing: ScenarioTiming,
        earliest: float,
        latest: float,
    ) -> list[float]:
        """
        Sample nr_gen earliest-service times, monotonically increasing or in
        overlapping chunks. If they run past the latest allowed time, all of them are
        moved closer together, so that they still fit into the working day.

        Args:
            nr_gen: Number of requests.
            arrival: Arrival pattern.
            timing: Timing class, sets the typical gap between requests.
            earliest: Start of the pattern (min).
            latest: Latest allowed earliest-service time (min).
        """

        def timing_delay(t_spec: ScenarioTiming) -> float:
            """Return a random delay based on the scenario timing specification."""
            return (
                float(round(self._rng.uniform(10, 30)))
                if t_spec == ScenarioTiming.TIGHT
                else float(round(self._rng.uniform(20, 40)))
            )

        e_starts: list[float] = []
        if arrival == ScenarioArrival.INCREASING:
            current = timing_delay(timing)
            e_starts.append(current)
            for _ in range(1, nr_gen):
                current += timing_delay(timing)
                e_starts.append(current)
        else:
            nr_sections = self._rng.randint(4, 6)
            section_size = math.ceil(nr_gen / nr_sections)
            for i in range(nr_sections):
                current = (i * self._rng.random() + 1) * timing_delay(timing)
                e_starts.append(current)
                for _ in range(1, section_size):
                    if len(e_starts) >= nr_gen:
                        break
                    current += timing_delay(timing)
                    e_starts.append(current)
            e_starts = e_starts[:nr_gen]
        scale = min(1.0, (latest - earliest) / max(e_starts))
        return [float(math.floor(earliest + e * scale)) for e in e_starts]

    def _slowest_trip_time(
        self, profiles: set[DrivingProfile]
    ) -> Callable[[Point, Point], float]:
        """
        Return a function for the travel time (min) between two locations that agents
        with any of the profiles can meet.
        """
        if (streets := self._streets) is not None:
            return lambda a, b: max(streets.route(a, b, p).time_min for p in profiles)
        return lambda a, b: max(
            sum(t for _, t in p.segments(math.dist(a, b))) for p in profiles
        )

    def _longest_trips_min(
        self, profiles: set[DrivingProfile], depots: dict[str, DepotNode] | None
    ) -> tuple[float, float]:
        """
        Upper limits for the travel time (min) from the depots to any request, and back.
        On the grid, both are the time from corner to corner.
        """
        if self._streets is not None:
            places = [depot.location for depot in (depots or {}).values()]
            limits = [self._streets.longest_trips_min(places, p) for p in profiles]
            return max(there for there, _ in limits), max(back for _, back in limits)
        side = float(self._nr_blocks * self.BLOCK_SIZE)
        longest = self._slowest_trip_time(profiles)((0.0, 0.0), (side, side))
        return longest, longest

    def _sample_tw_class(self, timing: ScenarioTiming) -> RequestTimeWindowClass:
        """
        Sample a request time-window strictness, biased by the ScenarioTiming;
        a TIGHT scenario should have move tight requests, LOOSE mostly loose.
        """
        timing_class_prob = {
            ScenarioTiming.TIGHT: 0.8,
            ScenarioTiming.LOOSE: 0.2,
        }
        return (
            RequestTimeWindowClass.TIGHT
            if self._rng.random() < timing_class_prob[timing]
            else RequestTimeWindowClass.LOOSE
        )

    def _sample_tw_width(
        self, req_tw_class: RequestTimeWindowClass, request_kind: RequestKind
    ) -> float:
        """
        Sample a RequestKind-specific time-window width (minutes) for a TW class.
        See TW_WIDTH_MIN_BY_CLASS.
        """
        lo, hi = self.TW_WIDTH_MIN_BY_CLASS[request_kind][req_tw_class]
        return float(round(self._rng.uniform(lo, hi)))

    # Working day (minutes): every request can be served, and its agent can be back at
    # any depot, within this time. More requests make an instance denser, not longer.
    WORKDAY_MIN: ClassVar[dict[RequestKind, float]] = {
        RequestKind.PASSENGER: 480.0,
        RequestKind.FREIGHT: 600.0,
    }
    # Room (minutes) kept after the latest window opening: the longest service (two heavy
    # freight operations) plus the narrowest LOOSE freight window.
    LATEST_START_BUFFER_MIN: ClassVar[float] = 100.0

    # Time-window widths (minutes). Passenger windows follow the 15-minute windows of
    # Cordeau (2006). Freight windows cover 5-10% (TIGHT) and 10-40% (LOOSE) of the
    # working day, like most type-1 instances of Solomon (1987).
    TW_WIDTH_MIN_BY_CLASS: ClassVar[
        dict[RequestKind, dict[RequestTimeWindowClass, tuple[float, float]]]
    ] = {
        RequestKind.PASSENGER: {
            RequestTimeWindowClass.TIGHT: (10.0, 15.0),
            RequestTimeWindowClass.LOOSE: (15.0, 30.0),
        },
        RequestKind.FREIGHT: {
            RequestTimeWindowClass.TIGHT: (30.0, 60.0),
            RequestTimeWindowClass.LOOSE: (60.0, 240.0),
        },
    }

    # Base and scaling parameters for request service times.
    # DARP-like is proportional to the number of passengers, cf. set b of Cordeau (2006).
    # VRP-like is reliant on demand: ~2-5 min for a light parcel up to ~10-20 min
    # for a large delivery.
    PASSENGER_SERVICE_PER_PSG_MIN: ClassVar[float] = 1.0
    FREIGHT_SERVICE_MIN_BY_CLASS: ClassVar[
        dict[RequestLoadClass, tuple[float, float]]
    ] = {
        RequestLoadClass.LIGHT: (2.0, 5.0),
        RequestLoadClass.MEDIUM: (5.0, 10.0),
        RequestLoadClass.HEAVY: (10.0, 20.0),
    }

    # Light/medium/heavy load classes are sampled as this percentage range of
    # a reference agent capacity (see sample_requests' reference_max_load),
    # rounded up when needed.
    # DARP-like is number of passengers, so heavy (90%) means a fullhouse.
    # VRP-like is weight in kg, so heavy (16% of 1200kg truck) is already a
    # sizable shipment.
    LOAD_CLASS_CAPACITY_FRACTIONS: ClassVar[
        dict[RequestKind, dict[RequestLoadClass, tuple[float, float]]]
    ] = {
        RequestKind.PASSENGER: {
            RequestLoadClass.LIGHT: (0.10, 0.30),
            RequestLoadClass.MEDIUM: (0.30, 0.50),
            RequestLoadClass.HEAVY: (0.50, 0.90),
        },
        RequestKind.FREIGHT: {
            RequestLoadClass.LIGHT: (0.02, 0.08),
            RequestLoadClass.MEDIUM: (0.08, 0.12),
            RequestLoadClass.HEAVY: (0.12, 0.16),
        },
    }

    def _sample_load_class_value(
        self,
        req_load_class: RequestLoadClass,
        reference_max_load: float,
        request_kind: RequestKind,
    ) -> float:
        """
        Sample a load value for the given class as a percentage of
        reference_max_load (see LOAD_CLASS_CAPACITY_FRACTIONS), rounded up to
        the nearest whole unit.
        """
        lo, hi = self.LOAD_CLASS_CAPACITY_FRACTIONS[request_kind][req_load_class]
        return math.ceil(self._rng.uniform(lo, hi) * reference_max_load)

    def _sample_passenger_requests(
        self,
        nr_gen: int,
        timing: ScenarioTiming,
        trip_time: Callable[[Point, Point], float],
        e_pickups: list[float],
        reference_max_load: float,
        service_end: float,
    ) -> dict[str, PassengerRequest]:
        """Generate PassengerRequests (DARP-like: two-nodes, pickup + delivery)."""
        req_loads = list(RequestLoadClass)
        req_dists = list(RequestDistanceClass)
        req_timings = list(RequestTimingClass)
        requests: dict[str, PassengerRequest] = {}
        for i in range(nr_gen):
            req_load_class = req_loads[i % len(req_loads)]
            req_dist_class = req_dists[(i + self._rng.randint(0, 2)) % len(req_dists)]
            req_timing_class = req_timings[
                (i + self._rng.randint(0, 2)) % len(req_timings)
            ]
            req_tw_class = self._sample_tw_class(timing)
            load = int(
                self._sample_load_class_value(
                    req_load_class, reference_max_load, RequestKind.PASSENGER
                )
            )
            service = load * self.PASSENGER_SERVICE_PER_PSG_MIN
            p_loc, d_loc = self._sample_request_locations(req_dist_class)
            p_width = self._sample_tw_width(req_tw_class, RequestKind.PASSENGER)
            d_width = self._sample_tw_width(req_tw_class, RequestKind.PASSENGER)
            travel_pd = trip_time(p_loc, d_loc)
            if req_timing_class == RequestTimingClass.EXACT:
                factor = 1.0
            elif req_timing_class == RequestTimingClass.DETOUR:
                factor = self._rng.uniform(1.2, 1.5)
            else:
                factor = self._rng.uniform(1.8, 2.5)
            # time from the opening of the pickup window to the closing of the delivery
            # window; a long trip late in the day is moved forward to fit
            duration = p_width + math.ceil(factor * travel_pd) + d_width
            e_p = min(e_pickups[i], float(math.floor(service_end - service - duration)))
            l_p = e_p + p_width
            l_d = e_p + duration
            e_d = l_d - d_width
            request = PassengerRequest(
                pickup_location=p_loc,
                delivery_location=d_loc,
                pickup_node_idx=0,
                delivery_node_idx=0,
                load_psg=load,
                service_time=service,
                tw_pickup_early=e_p,
                tw_pickup_late=l_p,
                tw_delivery_early=e_d,
                tw_delivery_late=l_d,
            )
            requests[request.make_name(i + 1)] = request
        return requests

    def _sample_freight_requests(
        self,
        nr_gen: int,
        timing: ScenarioTiming,
        e_starts: list[float],
        stop_policy: str,
        reference_max_load: float,
        service_end: float,
    ) -> dict[str, FreightRequest]:
        """
        Generate FreightRequests (single-node, delivery-then-pickup), restricted per
        stop_policy: "pickup_only" (VRPB), "delivery_only" (VRPL), "mixed" (VRPMDP),
        or "any" (VRPPD: an unconstrained per-stop mix of the previous three).

        For "any", agents start empty (see PROBLEM_CONTEXT_CONFIG), so a
        delivery-only or mixed stop can only be genuinely servable if sufficient
        load been picked up earlier in the schedule. Capping every request's delivery
        to a single earliest-stop check is not enough: a later stop can still demand
        more than what was accumulated so far. Instead, a running pool (pickup
        volume minus delivery volume scheduled so far, in temporal order) caps each
        delivery-only/mixed stop's delivery amount to what the pool can support,
        falling back to a pickup-only stop if the pool cannot support any
        delivery at all yet. This is a generation-time heuristic (not a proof of
        per-agent feasibility, since agents accumulate load independently), but
        it eliminates the class of stop that's unservable by construction,
        regardless of fleet size.
        """
        req_loads = list(RequestLoadClass)
        stop_kinds = ("pickup_only", "delivery_only", "mixed")

        def _sample_load_kg(req_load_class: RequestLoadClass) -> tuple[float, float]:
            """
            Return (load_kg, service_time_min) for a given load class. Service
            time is flat per class, cf. Solomon (1987), FREIGHT_SERVICE_MIN_BY_CLASS.
            """
            load = self._sample_load_class_value(
                req_load_class, reference_max_load, RequestKind.FREIGHT
            )
            lo, hi = self.FREIGHT_SERVICE_MIN_BY_CLASS[req_load_class]
            service = float(round(self._rng.uniform(lo, hi)))
            return load, service

        requests: dict[str, FreightRequest] = {}
        # stops without a time window are open all day, i.e., from t = 0
        has_window = [
            self._rng.random() < self._freight_window_share for _ in range(nr_gen)
        ]
        openings = [e if w else 0.0 for e, w in zip(e_starts, has_window, strict=True)]
        order = sorted(range(nr_gen), key=lambda i: openings[i])
        pool = 0.0  # running proxy for plausibly-accumulated, not-yet-delivered load
        for i in order:
            req_load_class = req_loads[i % len(req_loads)]
            req_tw_class = self._sample_tw_class(timing)
            kind = stop_policy if stop_policy != "any" else self._rng.choice(stop_kinds)
            load_pickup = load_delivery = 0.0
            service_pickup = service_delivery = 0.0
            if kind in ("pickup_only", "mixed"):
                load_pickup, service_pickup = _sample_load_kg(req_load_class)
            if kind in ("delivery_only", "mixed"):
                proposed, service_delivery = _sample_load_kg(req_load_class)
                if stop_policy == "any":
                    proposed = min(proposed, pool)
                load_delivery = proposed
            if load_pickup <= 0.0 and load_delivery <= 0.0:
                # the delivery component vanished (pool couldn't support it yet):
                # fall back to a pickup-only stop instead of an invalid empty one.
                load_pickup, service_pickup = _sample_load_kg(req_load_class)
                load_delivery, service_delivery = 0.0, 0.0
            pool += load_pickup - load_delivery
            loc = self._random_location(
                _Purpose.PICKUP if load_delivery <= 0.0 else _Purpose.DELIVERY
            )
            e = openings[i]
            latest = float(math.floor(service_end - service_pickup - service_delivery))
            if has_window[i]:
                width = self._sample_tw_width(req_tw_class, RequestKind.FREIGHT)
                latest = min(latest, e + width)
            request = FreightRequest(
                location=loc,
                node_idx=0,
                load_pickup=load_pickup,
                load_delivery=load_delivery,
                service_time_pickup=service_pickup,
                service_time_delivery=service_delivery,
                tw_early=e,
                tw_late=latest,
            )
            requests[request.make_name(i + 1)] = request
        return requests

    def sample_stations(
        self, nr_gen: int, station_pool: list[BaseStation] | None = None
    ) -> dict[str, BaseStation]:
        """
        Generate physical charging/replenishment stations, mutually separated
        on the grid. Always placed on the full grid, independent of the
        request spatial family (see _sample_separated_blocks) -- a coverage-
        oriented siting choice, since real replenishment infrastructure is not
        sited to follow wherever customer demand happens to cluster.

        nr_gen=0 is valid and natively supported: a scenario with no stations
        at all, where agents can must return to depot after depletion (see
        ConstructiveHeuristic's hub-reachability
        fallback).

        Args:
            nr_gen: Number of stations to generate.
            station_pool: Optional list of station templates (any BaseStation
                subclass, built-in or custom ChargingStation, BatterySwapStation,
                RefuelStation, or user-defined, to randomly sample from (cycled
                round-robin), so different replenishment kinds can coexist in
                one instance. Defaults to one default-preset ChargingStation kind.
        """
        Validator.is_non_negative("nr_gen", nr_gen)
        if nr_gen == 0:
            return {}
        if station_pool is not None:
            Validator.is_non_empty_dict("station_pool", dict(enumerate(station_pool)))
            for template in station_pool:
                Validator.is_instance("station_pool template", template, BaseStation)
        else:
            station_pool = [ChargingStation(location=(0.0, 0.0), node_idx=0)]
        locations = self._sample_separated_locations(
            nr_gen, self.STATION_LAND_USES, near_demand=True
        )
        stations: dict[str, BaseStation] = {}
        for i, location in enumerate(locations):
            template = station_pool[i % len(station_pool)]
            station = copy.deepcopy(template)
            station.location = location
            station.node_idx = 0
            stations[template.make_name(i + 1)] = station
        return stations

    def sample_depots(
        self, nr_gen: int, request_kind: RequestKind = RequestKind.FREIGHT
    ) -> dict[str, DepotNode]:
        """
        Generate final depots/hubs, mutually separated on the grid. Always
        placed on the full grid, independent of the request spatial family
        (see sample_stations).

        Args:
            nr_gen: Number of depots to generate.
            request_kind: What the depots serve; decides where they are on a street map.
        """
        Validator.is_positive("nr_gen", nr_gen)
        depots: dict[str, DepotNode] = {}
        for i, location in enumerate(
            self._sample_separated_locations(
                nr_gen, self.DEPOT_LAND_USES[request_kind], near_demand=False
            )
        ):
            depot = DepotNode(location=location, node_idx=0)
            depots[DepotNode.make_name(i + 1)] = depot
        return depots

    # Stations, and depots, on a street map are at first this far apart, as a share of the
    # longer side of the map. The distance is lowered until all of them fit.
    STREET_SEPARATION_SHARE = 0.4

    # Weight of each land use when placing something on a street map; 0 if not given. For
    # requests, they multiply the demand of the street. These are assumptions, not
    # measured values.
    DEPOT_LAND_USES: ClassVar[dict[RequestKind, dict[LandUse, float]]] = {
        RequestKind.PASSENGER: {LandUse.INDUSTRIAL: 1.0, LandUse.COMMERCIAL: 1.0},
        RequestKind.FREIGHT: {LandUse.INDUSTRIAL: 1.0},
    }
    STATION_LAND_USES: ClassVar[dict[LandUse, float]] = {
        LandUse.COMMERCIAL: 2.0,
        LandUse.MIXED: 1.0,
        LandUse.PUBLIC: 1.0,
    }
    REQUEST_LAND_USES: ClassVar[dict[_Purpose, dict[LandUse, float]]] = {
        _Purpose.HOME: {
            LandUse.RESIDENTIAL: 1.0,
            LandUse.MIXED: 1.0,
            LandUse.FARMLAND: 1.0,
        },
        _Purpose.ACTIVITY: {
            LandUse.COMMERCIAL: 3.0,
            LandUse.PUBLIC: 3.0,
            LandUse.MIXED: 1.0,
            LandUse.INDUSTRIAL: 1.0,
        },
        _Purpose.DELIVERY: {
            LandUse.COMMERCIAL: 3.0,
            LandUse.MIXED: 2.0,
            LandUse.RESIDENTIAL: 1.0,
            LandUse.INDUSTRIAL: 1.0,
            LandUse.PUBLIC: 1.0,
            LandUse.FARMLAND: 1.0,
        },
        _Purpose.PICKUP: {
            LandUse.INDUSTRIAL: 3.0,
            LandUse.COMMERCIAL: 2.0,
            LandUse.MIXED: 1.0,
            LandUse.FARMLAND: 1.0,
        },
    }
    # Share of rides that start or end at home. The others lead from one activity to
    # another.
    HOME_RIDE_SHARE = 0.8
    # Share of stations at a junction of a highway, if the map has any, and their
    # distance (m) from it.
    JUNCTION_STATION_SHARE = 0.2
    JUNCTION_STATION_M = 100.0

    def _sample_separated_locations(
        self, nr_gen: int, land_uses: Mapping[LandUse, float], near_demand: bool
    ) -> list[Point]:
        """
        Sample locations for depots or stations, away from each other. On a street map,
        they are on main roads with a suitable land use, or if there are none, on any
        main road but not in a park.

        Args:
            nr_gen: Number of locations.
            land_uses: Weight of each suitable land use.
            near_demand: Whether they are where the demand is, or at a highway. Otherwise,
                all main roads count the same.
        """
        if (streets := self._streets) is None:
            blocks = self._sample_separated_blocks(nr_gen, min_chebyshev=4)
            return [self._jitter_within_block(block) for block in blocks]
        is_main = np.array([s.road == RoadClass.ARTERIAL for s in streets.streets])
        size = is_main * (streets.demand if near_demand else streets.lengths)
        no_park = dict.fromkeys(set(LandUse) - {LandUse.OPEN_SPACE}, 1.0)
        weights = next(
            weights
            for weights in (
                size * streets.land_use_weights(land_uses),
                size * streets.land_use_weights(no_park),
                streets.demand,
            )
            if weights.any()
        )
        draw = streets.sampler(weights)
        accesses = (
            streets.highway_accesses(self.JUNCTION_STATION_M) if near_demand else []
        )
        separation = self.STREET_SEPARATION_SHARE * streets.side_m
        locations: list[Point] = []
        while len(locations) < nr_gen:
            for _ in range(100):
                if accesses and self._rng.random() < self.JUNCTION_STATION_SHARE:
                    spot = self._rng.choice(accesses)
                else:
                    spot = draw(self._rng.random())
                location = self._round_location(*spot)
                if all(math.dist(location, other) >= separation for other in locations):
                    locations.append(location)
                    break
            else:
                separation *= 0.8
        return locations

    def _setup_street_demand(self, streets: StreetMap) -> None:
        """
        Prepare the sampling of request locations on a street map: the demand of the
        whole map, and that of the neighborhood of each cluster.
        """
        self._demand_areas = [streets.demand]
        for cluster in self._clusters or []:
            away = np.hypot(*(streets.middles - cluster["center"]).T)
            sigma = cluster["sigma_m"]
            weights = streets.demand * np.exp(-0.5 * (away / sigma) ** 2)
            near = away <= self.CLUSTER_TRUNCATION_SIGMAS * sigma
            if (weights * near).any():
                weights = weights * near
            self._demand_areas.append(weights)
        self._demand_samplers = {}

    def _demand_sampler(self, area: int, purpose: _Purpose) -> Callable[[float], Point]:
        """
        Return a function that turns random numbers into request locations.

        Args:
            area: 0 = the whole map, otherwise the number of a cluster. If the cluster has
                no suitable place, the whole map is used instead.
            purpose: What happens at the location.
        """
        assert self._streets is not None
        if (area, purpose) not in self._demand_samplers:
            suitable = self._streets.land_use_weights(self.REQUEST_LAND_USES[purpose])
            weights = self._demand_areas[area] * suitable
            if weights.any():
                sampler = self._streets.sampler(weights)
            elif area > 0:
                sampler = self._demand_sampler(0, purpose)
            else:  # a map without any suitable place
                sampler = self._streets.sampler(self._streets.demand)
            self._demand_samplers[area, purpose] = sampler
        return self._demand_samplers[area, purpose]

    def _street_location(self, purpose: _Purpose) -> Point:
        """Sample a request location on a street map, by demand and land use."""
        area = 0
        if self._draw_from_cluster():
            weights = [cluster["weight"] for cluster in self._clusters or []]
            area = self._rng.choices(range(1, len(weights) + 1), weights=weights)[0]
        return self._round_location(
            *self._demand_sampler(area, purpose)(self._rng.random())
        )

    def _setup_clusters(
        self,
        type: ScenarioType,
        nr_requests: int,
    ) -> None:
        """
        Set up Clustered/Mixed spatial-family cluster geometry (self._clusters),
        each a truncated 2D Gaussian in meters: cluster count scales with
        nr_requests so density stays roughly constant across scenario sizes;
        each cluster gets a random weight (demand share), with its footprint
        sigma scaled accordingly (bigger share -> bigger footprint), so clusters
        aren't all the same size. Cluster centers are kept apart from each other
        and away from the grid edge.

        Args:
            type: Scenario spatial family (only CLUSTERED/MIXED set up clusters).
            nr_requests: Sampled request count, used to scale cluster count.
        """
        self._mix_ratio = (
            round(self._rng.uniform(*self.MIX_RATIO_RANGE), 2)
            if type == ScenarioType.MIXED
            else 1.0
        )
        self._clusters = None
        if self._streets is not None:
            self._setup_street_demand(self._streets)
        if type not in (ScenarioType.CLUSTERED, ScenarioType.MIXED):
            return
        k = min(
            self.CLUSTER_COUNT_MAX,
            max(self.CLUSTER_COUNT_MIN, round(nr_requests / self.REQUESTS_PER_CLUSTER)),
        )
        weights = self._sample_cluster_weights(k)
        clusters: list[dict] = []
        for weight in weights:
            sigma_m = self.CLUSTER_SIGMA_M * math.sqrt(weight * k)
            if self._streets is not None:  # the constant is for a map of 10 km
                sigma_m *= self._streets.side_m / 10_000.0
            center = self._sample_cluster_center(clusters, sigma_m)
            clusters.append({"center": center, "sigma_m": sigma_m, "weight": weight})
        self._clusters = clusters
        if self._streets is not None:
            self._setup_street_demand(self._streets)

    def _sample_cluster_weights(self, k: int) -> list[float]:
        """
        Random per-cluster demand-share weights: a Dirichlet(1)-like draw via
        normalized uniforms, floored so no cluster collapses to a near-zero share,
        i.e., a near-zero footprint.
        """
        raw = [self._rng.random() + 0.15 for _ in range(k)]
        total = sum(raw)
        return [r / total for r in raw]

    def _sample_cluster_center(
        self,
        existing: list[dict],
        sigma_m: float,
    ) -> tuple[float, float]:
        """
        Sample one cluster center within an edge-inset sub-area of the grid
        (no cluster touching the grid border), kept apart from already-placed
        clusters' footprints (CLUSTER_MIN_SEPARATION_FACTOR times the sum of
        truncation radii).

        Args:
            existing: Clusters already placed (each a dict with "center" and
                "sigma_m"), to keep this new one separated from.
            sigma_m: This cluster's sigma (meters); its truncation radius is
                CLUSTER_TRUNCATION_SIGMAS * sigma_m.

        Returns:
            tuple[float, float]: The sampled cluster center (meters).
        """
        radius = self.CLUSTER_TRUNCATION_SIGMAS * sigma_m
        grid_extent = self._nr_blocks * self.BLOCK_SIZE
        margin = min(self.CLUSTER_EDGE_MARGIN_M, grid_extent / 2 - 1.0)
        lo = self._grid_min + margin
        hi = self._grid_min + grid_extent - margin

        def _separated(pt: tuple[float, float]) -> bool:
            return all(
                math.dist(pt, c["center"])
                >= self.CLUSTER_MIN_SEPARATION_FACTOR
                * (radius + self.CLUSTER_TRUNCATION_SIGMAS * c["sigma_m"])
                for c in existing
            )

        def _candidate() -> Point:
            if self._streets is not None:
                # a neighborhood with much demand, or a village
                draw = self._demand_sampler(0, _Purpose.DELIVERY)
                return self._round_location(*draw(self._rng.random()))
            return self._round_location(
                self._rng.uniform(lo, hi), self._rng.uniform(lo, hi)
            )

        for _ in range(100):
            pt = _candidate()
            if _separated(pt):
                return pt
        # separation is a nice-to-have, never fail generation over it
        return _candidate()

    def _draw_from_cluster(self) -> bool:
        """
        Whether the current location draw should come from a cluster: always
        True for Clustered; always False for Random; a per-draw Bernoulli(_mix_ratio)
        result for Mixed.
        """
        if not self._clusters:
            return False
        if self._type == ScenarioType.MIXED:
            return self._rng.random() <= self._mix_ratio
        return True

    def _sample_within_cluster(self) -> tuple[float, float]:
        """
        Sample one demand location from a randomly chosen cluster (weighted by
        each cluster's demand-share), as a 2D Gaussian jitter around its center,
        truncated at CLUSTER_TRUNCATION_SIGMAS and clipped to the grid.
        """
        if not self._clusters:
            raise ValueError("no clusters are set up for this scenario")
        cluster = self._rng.choices(
            self._clusters, weights=[c["weight"] for c in self._clusters]
        )[0]
        cx, cy = cluster["center"]
        sigma = cluster["sigma_m"]
        truncation = self.CLUSTER_TRUNCATION_SIGMAS * sigma
        grid_lo = self._grid_min
        grid_hi = self._grid_min + self._nr_blocks * self.BLOCK_SIZE
        for _ in range(200):
            dx, dy = self._rng.gauss(0.0, sigma), self._rng.gauss(0.0, sigma)
            if dx * dx + dy * dy > truncation * truncation:
                continue  # truncate beyond CLUSTER_TRUNCATION_SIGMAS
            x, y = cx + dx, cy + dy
            if grid_lo <= x <= grid_hi and grid_lo <= y <= grid_hi:
                return self._round_location(x, y)
        # fallback: clip the (untruncated) center to the grid bounds
        return (
            min(max(cx, grid_lo), grid_hi),
            min(max(cy, grid_lo), grid_hi),
        )

    @staticmethod
    def _round_location(x: float, y: float) -> tuple[float, float]:
        """
        Round a sampled location to 1 mm, so that the tiny differences between the math
        libraries of operating systems cannot add up to another instance.
        """
        return round(float(x), 3), round(float(y), 3)

    def _jitter_within_block(self, block: tuple[int, int]) -> tuple[float, float]:
        """
        Sample a location uniformly within the given grid block. Used for
        depot/CS placement and as a fallback for the full-grid background
        case in _random_location.
        """
        bx, by = block
        x = self._grid_min + bx * self.BLOCK_SIZE + self._rng.uniform(50, 950)
        y = self._grid_min + by * self.BLOCK_SIZE + self._rng.uniform(50, 950)
        return self._round_location(x, y)

    def _random_location(
        self, purpose: _Purpose = _Purpose.DELIVERY
    ) -> tuple[float, float]:
        """
        Sample a random demand (x, y) location, at least <LOCATION_BUFFER_M>
        away from every previously sampled location: a Gaussian jitter around a
        (possibly weighted-random) cluster center for Clustered/Mixed draws
        (check _sample_within_cluster); Otherwise uniform over the whole grid.

        Args:
            purpose: What happens at the location. Only matters on a street map.
        """
        full_grid = [
            (x, y) for x in range(self._nr_blocks) for y in range(self._nr_blocks)
        ]
        buffer = (
            self.LOCATION_BUFFER_M if self._streets is None else self.STREET_BUFFER_M
        )
        for _ in range(2000):
            if self._streets is not None:
                loc = self._street_location(purpose)
            elif self._draw_from_cluster():
                loc = self._sample_within_cluster()
            else:
                loc = self._jitter_within_block(self._rng.choice(full_grid))
            if all(math.dist(loc, used) >= buffer for used in self._used_locations):
                self._used_locations.append(loc)
                return loc
        # Fallback without buffer if the grid/cluster/map becomes too crowded.
        loc = (
            self._street_location(purpose)
            if self._streets is not None
            else self._sample_within_cluster()
            if self._draw_from_cluster()
            else self._jitter_within_block(self._rng.choice(full_grid))
        )
        self._used_locations.append(loc)
        return loc

    def _sample_request_locations(
        self, dist_class: RequestDistanceClass
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        Sample a (pickup, delivery) location pair at a Euclidean distance within
        <dist_class>'s range, honoring the current cluster/random spatial family
        for the pickup location (the delivery is then placed at a random
        direction and distance from it, so it may land inside the same cluster,
        a different one, or the open background, depending on distance class).
        """
        if self._streets is not None:
            return self._sample_street_trip(self._streets, dist_class)
        p_loc = self._random_location()
        lo, hi = self._DIST_CLASS_RANGES_M[dist_class]
        if hi is None:
            hi = self._nr_blocks * self.BLOCK_SIZE
        grid_lo = self._grid_min
        grid_hi = self._grid_min + self._nr_blocks * self.BLOCK_SIZE

        def _candidate() -> tuple[float, float]:
            angle = self._rng.uniform(0.0, 2 * math.pi)
            dist = self._rng.uniform(lo, hi)
            return (
                p_loc[0] + dist * math.cos(angle),
                p_loc[1] + dist * math.sin(angle),
            )

        for _ in range(2000):
            x, y = _candidate()
            if not (grid_lo <= x <= grid_hi and grid_lo <= y <= grid_hi):
                continue
            d_loc = self._round_location(x, y)
            if all(
                math.dist(d_loc, used) >= self.LOCATION_BUFFER_M
                for used in self._used_locations
            ):
                self._used_locations.append(d_loc)
                return p_loc, d_loc
        # fallback: relax the separation buffer but keep the distance range and
        # grid bounds (clip if needed)
        x, y = _candidate()
        d_loc = self._round_location(
            min(max(x, grid_lo), grid_hi), min(max(y, grid_lo), grid_hi)
        )
        self._used_locations.append(d_loc)
        return p_loc, d_loc

    # Straight-line trip lengths on a street map, as a share of its longer side. The same
    # as _DIST_CLASS_RANGES_M on a side of 10 km.
    _DIST_CLASS_SHARES: ClassVar[dict[RequestDistanceClass, tuple[float, float]]] = {
        RequestDistanceClass.NEAR: (0.1, 0.3),
        RequestDistanceClass.INTERMEDIATE: (0.3, 0.6),
        RequestDistanceClass.FAR: (0.6, math.inf),
    }

    def _sample_street_trip(
        self, streets: StreetMap, dist_class: RequestDistanceClass
    ) -> tuple[Point, Point]:
        """
        Sample a pickup and a delivery location on a street map, with a trip length of
        the given class. Most rides start or end at home. The pickup honors the spatial
        family, the delivery follows the demand of the whole map.

        Raises:
            ValueError: If the map has no such trip.
        """
        lo, hi = (
            share * streets.side_m for share in self._DIST_CLASS_SHARES[dist_class]
        )

        beg = end = _Purpose.ACTIVITY
        if self._rng.random() < self.HOME_RIDE_SHARE:
            if self._rng.random() < 0.5:
                beg = _Purpose.HOME
            else:
                end = _Purpose.HOME

        def _anywhere(purpose: _Purpose) -> Point:
            draw = self._demand_sampler(0, purpose)
            return self._round_location(*draw(self._rng.random()))

        for i in range(20_000):
            if i == 10_000:  # e.g., only homes in the villages that are far enough
                beg = end = _Purpose.DELIVERY  # any place but a park
            # no cluster may be far enough from all other places
            pickup = self._street_location(beg) if i < 5_000 else _anywhere(beg)
            delivery = _anywhere(end)
            if not lo <= math.dist(pickup, delivery) <= hi:
                continue
            # keep a distance from other locations, unless the map is too crowded
            if i >= 15_000 or all(
                math.dist(location, used) >= self.STREET_BUFFER_M
                for location in (pickup, delivery)
                for used in self._used_locations
            ):
                self._used_locations += [pickup, delivery]
                return pickup, delivery
        raise ValueError(
            f"the street map has no trips with a length of {lo:.0f} to {hi:.0f} m between "
            "places with demand"
        )

    def _sample_separated_blocks(
        self, n: int, min_chebyshev: int
    ) -> list[tuple[int, int]]:
        """
        Sample <n> grid blocks that are pairwise at least <min_chebyshev> apart
        (Chebyshev distance), from the full grid. Used for charging stations and
        depots, which are always placed independent of the request spatial
        family (see sample_stations/sample_depots).
        """
        full_grid = [
            (x, y) for x in range(self._nr_blocks) for y in range(self._nr_blocks)
        ]
        for _ in range(2000):
            chosen: list[tuple[int, int]] = []
            candidates = full_grid[:]
            self._rng.shuffle(candidates)
            for b in candidates:
                if all(
                    max(abs(b[0] - c[0]), abs(b[1] - c[1])) >= min_chebyshev
                    for c in chosen
                ):
                    chosen.append(b)
                    if len(chosen) == n:
                        return chosen
        raise InstanceGenerationError("could not sample separated blocks")

    def _plot_cluster_diagnostic(
        self,
        type: ScenarioType = ScenarioType.CLUSTERED,
        nr_requests: int = 15,
        nr_depots: int = 1,
        nr_samples: int = 6,
        nr_draws: int = 300,
        base_seed: int | None = None,
        show: bool = True,
        outfile: str = "",
    ) -> None:
        """
        Diagnostic visualization of the Clustered/Mixed spatial-family cluster
        geometry: for <nr_samples> independent seeds, plots the sampled depots,
        cluster centers (with 1-sigma and truncation-sigma circles), and
        <nr_draws> example demand-location draws, one panel per seed. Does not
        generate a full scenario (no requests/stations/agents); useful for
        visually sanity-checking cluster count/size/separation/weighting after
        changing the sampling logic, much faster than a full generate_one call.

        Args:
            type: Spatial family to diagnose (CLUSTERED or MIXED; RANDOM has no
                clusters to visualize).
            nr_requests: Request count to scale cluster count against (see
                _setup_clusters); no requests are actually generated.
            nr_depots: Number of depots to sample per panel.
            nr_samples: Number of independent seeds (panels) to show.
            nr_draws: Number of example demand-location draws to scatter per
                panel.
            base_seed: Base seed; panel i uses base_seed + i. Falls back to
                <self.seed>.
            show: Whether to display the figure.
            outfile: If given, save the figure to this path.

        Raises:
            ValueError: If type is RANDOM, or no seed is available.
        """
        if type not in (ScenarioType.CLUSTERED, ScenarioType.MIXED):
            raise ValueError(
                "_plot_cluster_diagnostic only applies to CLUSTERED/MIXED types"
            )
        base_seed = self.seed if base_seed is None else base_seed
        if base_seed is None:
            raise ValueError("A seed must be provided (or set on InstanceMaker).")

        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        ncols = min(3, nr_samples)
        nrows = math.ceil(nr_samples / ncols)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 5 * nrows), squeeze=False
        )
        for i in range(nr_samples):
            ax = axes[i // ncols][i % ncols]
            self._rng = random.Random(base_seed + i)
            self._used_locations = []
            self._streets = None
            self._type = type

            depots = self.sample_depots(nr_depots)
            self._setup_clusters(type, nr_requests)

            for depot in depots.values():
                ax.scatter(
                    *depot.location,
                    marker="o",
                    s=110,
                    c="tab:gray",
                    edgecolor="k",
                    linewidth=0.6,
                    zorder=5,
                )
            for cluster in self._clusters or []:
                cx, cy = cluster["center"]
                sigma = cluster["sigma_m"]
                ax.scatter([cx], [cy], marker="x", s=60, c="k", zorder=4)
                for n_sigma, ls in ((1.0, "-."), (self.CLUSTER_TRUNCATION_SIGMAS, "-")):
                    ax.add_patch(
                        plt.Circle(
                            (cx, cy),
                            n_sigma * sigma,
                            fill=False,
                            ls=ls,
                            color="tab:red",
                            linewidth=1.2,
                            alpha=0.7,
                        )
                    )
            draws = [self._random_location() for _ in range(nr_draws)]
            if draws:
                xs, ys = zip(*draws)
                ax.scatter(xs, ys, s=8, c="tab:blue", alpha=0.8, zorder=2)

            # set limits for better visuals
            edge_pad = 200
            area_min = self._grid_min
            area_max = self._grid_min + self._nr_blocks * self.BLOCK_SIZE
            ax.set_xlim(area_min - edge_pad, area_max + edge_pad)
            ax.set_ylim(area_min - edge_pad, area_max + edge_pad)
            # draw a bounding square around the sampling area
            area_bounds = [
                [area_min, area_max, area_max, area_min, area_min],
                [area_min, area_min, area_max, area_max, area_min],
            ]
            ax.plot(
                area_bounds[0],
                area_bounds[1],
                color="k",
                linewidth=1.0,
                linestyle="--",
                alpha=0.5,
                zorder=-1,
            )
            ax.set_aspect("equal")
            ax.set_title(f"seed={base_seed + i}")
        for i in range(nr_samples, nrows * ncols):
            axes[i // ncols][i % ncols].axis("off")

        fig.suptitle(
            f"Cluster diagnostic: {type.value}, "
            f"nr_requests={nr_requests}, nr_depots={nr_depots}"
        )
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="tab:gray",
                markersize=9,
                label="depot",
            ),
            Line2D(
                [0],
                [0],
                marker="x",
                color="k",
                linestyle="",
                markersize=8,
                label="cluster center",
            ),
            Line2D([0], [0], color="tab:red", linestyle="-.", label="1-sigma"),
            Line2D(
                [0],
                [0],
                color="tab:red",
                linestyle="-",
                label=f"{self.CLUSTER_TRUNCATION_SIGMAS:g}-sigma (truncation)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="tab:blue",
                alpha=0.8,
                markersize=6,
                label="demand draw",
            ),
            Line2D([0], [0], color="k", linestyle="--", label="sampling area"),
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02)
        )
        fig.tight_layout()
        if outfile:
            fig.savefig(outfile, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)

    @staticmethod
    def _write_manifest(manifest: list[dict[str, Any]], outdir: Path) -> None:
        """Write the generation manifest to both JSON and CSV files under <outdir>."""
        with open(outdir / "manifest.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        if manifest:
            keys = sorted({k for row in manifest for k in row})
            with open(outdir / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=keys)
                writer.writeheader()
                writer.writerows(manifest)
