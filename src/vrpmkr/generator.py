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
    SuiteRecipe,
    generator_versions,
    scenario_checksum,
)
from .scenario import (
    ObjectiveComponents,
    ObjectiveCostParameters,
    ProblemScenario,
    ScenarioFeasibilityError,
    ScenarioLimits,
)
from .solution import (
    SolutionGenerationError,
)
from .spec import (
    PROBLEM_CONTEXT_CONFIG,
    ClusteredEnds,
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


def _serialized(data: dict[str, Any]) -> dict[str, Any]:
    """An independent copy, with lists instead of tuples as after loading a file."""
    copied: dict[str, Any] = json.loads(json.dumps(data))
    return copied


def _total_cost(instance: ProblemInstance) -> float:
    """Objective of the built-in solution of an instance."""
    return instance.solution.solution_info.objective


def _delay_cost(instance: ProblemInstance) -> float:
    """Penalty for late visits in the built-in solution of an instance."""
    _, components, _ = instance.scenario.evaluate_objective(
        instance.solution.agent_journeys
    )
    return components[ObjectiveComponents.DELAY]


class InstanceMaker:
    """
    Generates reproducible, capacity- and SoC-feasible VRP/DARP instances (scenario with
    constructive heuristic solution for each) from an explicit random seed.
    """

    GRID_MIN = 0
    GRID_MAX = 10_000
    BLOCK_SIZE = 1_000
    NR_BLOCKS = 10
    # Requests on a map without streets are at least this far apart, up to 25 locations.
    # With more, the distance shrinks with their mean spacing, so that all of them fit.
    LOCATION_BUFFER_M = 500.0
    STREET_BUFFER_M = 50.0  # the same on street maps, for any number of locations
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
            seed: Seed for all calls that do not pass their own.
            context: Optional. Problem context of all instances of this maker. Needed
                for custom classes (register_agent_class, register_station_class,
                link_agent_stations). By default, every call can choose its context.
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
                    "max_agents": (5, 5),
                    "requests": (5, 5),
                    "stations": (1, 1),
                    "duplicates": (0, 1),
                },
                ScenarioSize.S: {
                    "max_agents": (15, 15),
                    "requests": (10, 15),
                    "stations": (2, 3),
                    "duplicates": (0, 1),
                },
                ScenarioSize.M: {
                    "max_agents": (25, 25),
                    "requests": (20, 50),
                    "stations": (4, 8),
                    "duplicates": (1, 2),
                },
                ScenarioSize.L: {
                    "max_agents": (35, 35),
                    "requests": (60, 100),
                    "stations": (20, 20),
                    "duplicates": (1, 2),
                },
                ScenarioSize.XL: {
                    "max_agents": (60, 60),
                    "requests": (200, 200),
                    "stations": (20, 30),
                    "duplicates": (1, 2),
                },
                ScenarioSize.XXL: {
                    "max_agents": (90, 90),
                    "requests": (400, 400),
                    "stations": (30, 40),
                    "duplicates": (1, 2),
                },
            },
            RequestKind.FREIGHT: {
                ScenarioSize.XS: {
                    "max_agents": (5, 5),
                    "requests": (5, 5),
                    "stations": (1, 1),
                    "duplicates": (0, 1),
                },
                ScenarioSize.S: {
                    "max_agents": (10, 10),
                    "requests": (10, 15),
                    "stations": (2, 3),
                    "duplicates": (0, 1),
                },
                ScenarioSize.M: {
                    "max_agents": (20, 20),
                    "requests": (25, 50),
                    "stations": (4, 8),
                    "duplicates": (1, 2),
                },
                ScenarioSize.L: {
                    "max_agents": (35, 35),
                    "requests": (100, 100),
                    "stations": (20, 20),
                    "duplicates": (1, 2),
                },
                ScenarioSize.XL: {
                    "max_agents": (80, 80),
                    "requests": (200, 400),
                    "stations": (20, 30),
                    "duplicates": (1, 2),
                },
                ScenarioSize.XXL: {
                    "max_agents": (180, 180),
                    "requests": (600, 1000),
                    "stations": (30, 40),
                    "duplicates": (1, 2),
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
        self._location_buffer_m = self.LOCATION_BUFFER_M
        self._type: ScenarioType = ScenarioType.RANDOM
        self._clusters: list[dict] | None = None
        self._mix_ratio = 1.0
        self._grid_min = self.GRID_MIN
        self._grid_max = self.GRID_MAX
        self._nr_blocks = self.NR_BLOCKS
        self._streets: StreetMap | None = None
        self._clustered_ends = ClusteredEnds.PICKUPS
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
        objective_costs: ObjectiveCostParameters | None = None,
        streets: StreetMap | TownStyle | None = None,
        traffic: TrafficLevel = TrafficLevel.DENSE,
        clustered_ends: ClusteredEnds = ClusteredEnds.PICKUPS,
        index_digits: int = 2,
    ) -> ProblemInstance:
        """
        Generate one instance: a scenario and the solution of the built-in heuristic.

        Args:
            size: Size class. The fleet grows until the heuristic finds a feasible
                solution.
            type: Random, clustered, or mixed spatial layout.
            arrival: Increasing or overlapping opening times of the requests.
            timing: Tight or loose schedule and time windows.
            index: Number of the scenario within its (size, type, arrival, timing)
                group.
            seed: Random seed. Defaults to the seed of the maker.
            max_attempts: How often to try again if a sampled scenario is infeasible.
            custom_counts: Exact counts for size=ScenarioSize.CUSTOM, with the keys
                max_agents (largest fleet), requests, stations, and duplicates.
            context: Problem context. Defaults to the one of the maker, or to DARP.
            nr_depots: Number of depots. Every agent starts at one of them and returns
                to it.
            agent_pool: Optional. List of (agent, depot name) pairs. As the fleet grows,
                copies of these agents are added in turn. The agents must have the class
                of the context, and the depots are "depot_1", "depot_2", etc. Defaults
                to one built-in agent per depot.
            station_pool: Optional. List of stations, copies of which are placed in
                turn. Defaults to one built-in ChargingStation. An empty list gives a
                scenario without stations. To restrict which agents can use which kinds,
                see InstanceMaker.link_agent_stations.
            driving_cycle: Optional. Driving cycle of all agents that do not have their
                own (see BaseAgent.driving_cycle). Defaults to DrivingCycle.wltc().
            limits: Optional. Hard limits on delay and ride time. Defaults to
                ScenarioLimits.default(context): up to 15 min of delay for DARP, and
                soft time windows without a limit for freight. For hard time windows,
                use ScenarioLimits(max_delay_min=0.0).
            objective_costs: Optional. Penalties for waiting and delays, per minute. A
                higher penalty for delays gives larger fleets, see _grow_fleet.
            streets: Optional. Street map, or the style of a town, e.g.,
                TownStyle.old_town(), for which a map is generated from the seed. All
                locations are then on the streets, and every agent takes its fastest
                route. Requests follow the demand of the streets; stations and depots
                are on main roads. By default, agents travel in straight lines.
            traffic: Optional. Traffic level. In light traffic, agents use the next
                faster phase of their driving cycle.
            clustered_ends: Whether the pickups or the deliveries of rides are in the
                clusters. No effect on freight or on type=ScenarioType.RANDOM.
            index_digits: Smallest number of digits of the index in the name.

        Returns:
            ProblemInstance: The scenario and its solution.

        Raises:
            ValueError: If there is no seed, or the context differs from that of the
                maker.
            InstanceGenerationError: If no attempt gave a feasible scenario.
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
        self._clustered_ends = ClusteredEnds(clustered_ends)
        spec = ScenarioSpec(
            size=size,
            type=type,
            arrival=arrival,
            timing=timing,
            index=index,
            seed=seed,
            context=context,
            index_digits=index_digits,
        )
        limits = limits or ScenarioLimits.default(context)
        objective_costs = objective_costs or ObjectiveCostParameters()
        inputs = _serialized(
            self._shared_inputs(
                context,
                nr_depots,
                agent_pool,
                station_pool,
                driving_cycle,
                limits,
                objective_costs,
                streets,
                traffic,
            )
            | {
                "size": size,
                "type": type,
                "arrival": arrival,
                "timing": timing,
                "index": index,
                "index_digits": index_digits,
                "seed": seed,
                "max_attempts": max_attempts,
                "custom_counts": custom_counts,
                "clustered_ends": self._clustered_ends,
                "size_ranges": {
                    size: ranges
                    for size, ranges in self._size_ranges_of(context).items()
                    if size == spec.size
                },
            }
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
                    objective_costs,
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
        objective_costs: ObjectiveCostParameters | None = None,
        streets: StreetMap | TownStyle | None = None,
        traffic: TrafficLevel = TrafficLevel.DENSE,
        clustered_ends: ClusteredEnds | None = None,
        map_per_size: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Generate a balanced set of instances for one problem context.

        Each size covers the 12 combinations of type, arrival, and timing equally often:
        four times each with the default per_size=48. Their order is random (from
        base_seed), so that a smaller per_size covers all settings, too.

        All instances share one street map, if there is one, but each draws its own
        depots, stations, and requests. The folder then contains:
          - a file per instance, see ProblemInstance.from_json,
          - map.json, or a map per size: the instances refer to it, so keep them together,
          - manifest.json and manifest.csv: a row per instance,
          - suite.recipe.json: a small file from which suite_from_recipe() generates the
            whole folder again.

        Args:
            outdir: Folder for all files.
            base_seed: Seed from which the seeds of all instances are derived.
            per_size: Number of instances per size.
            sizes: Sizes to generate. Defaults to all of them, without CUSTOM.
            plots: Whether to save all plots of every instance.
            custom_counts: Exact counts if sizes contains ScenarioSize.CUSTOM.
            validate: Whether to validate every solution, and record the result in the
                manifest.
            context: Problem context of all instances.
            nr_depots: Number of depots per instance.
            agent_pool: Optional; see generate_one.
            driving_cycle: Optional; see generate_one.
            limits: Optional; see generate_one.
            objective_costs: Optional; see generate_one.
            streets: Optional street map, or the style of a town, for which a map is
                generated from base_seed; see generate_one.
            station_pool: Optional; see generate_one.
            traffic: Optional; see generate_one.
            clustered_ends: Optional; see generate_one. By default, half of the clustered
                and mixed instances of each size have clustered pickups, and the others
                clustered deliveries.
            map_per_size: Whether each size gets its own generated map.

        Returns:
            list[dict[str, Any]]: Rows of the manifest, one per instance.
        """
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        context = self._resolve_context(context)
        if map_per_size and not isinstance(streets, TownStyle):
            raise ValueError("map_per_size needs the style of a town as streets")
        combos = [
            (i, j, k)
            for i in ScenarioType
            for j in ScenarioArrival
            for k in ScenarioTiming
        ]
        random.Random(base_seed).shuffle(combos)
        selected_sizes = (
            [size for size in ScenarioSize if size != ScenarioSize.CUSTOM]
            if sizes is None
            else [ScenarioSize(size) for size in sizes]
        )
        limits = limits or ScenarioLimits.default(context)
        objective_costs = objective_costs or ObjectiveCostParameters()
        inputs = _serialized(
            self._shared_inputs(
                context,
                nr_depots,
                agent_pool,
                station_pool,
                driving_cycle,
                limits,
                objective_costs,
                streets,
                traffic,
            )
            | {
                "base_seed": base_seed,
                "per_size": per_size,
                "sizes": selected_sizes,
                "custom_counts": custom_counts,
                "clustered_ends": clustered_ends,
                "map_per_size": map_per_size,
                "size_ranges": self._size_ranges_of(context),
                "seed_step_by_size": self._seed_step_by_size,
            }
        )
        manifest: list[dict[str, Any]] = []
        checksums: dict[str, str] = {}
        street_map = streets if isinstance(streets, StreetMap) else None
        map_file = outdir / "map.json"
        if street_map is not None:
            street_map.to_json(map_file)
        for size in selected_sizes:
            print(f"------Generating scenarios of size {size}------")
            if isinstance(streets, TownStyle) and (map_per_size or street_map is None):
                part = str(size) if map_per_size else "suite"
                street_map = streets.make_map(
                    zlib.crc32(f"{base_seed}|map|{part}".encode())
                )
                if map_per_size:
                    map_file = outdir / f"map_{size}.json"
                street_map.to_json(map_file)
            nr_clustered = 0
            for idx in range(per_size):
                s_type, s_arrival, s_timing = combos[idx % len(combos)]
                ends = clustered_ends or ClusteredEnds.PICKUPS
                if s_type != ScenarioType.RANDOM:
                    # every other one, starting with the other end in each repetition, so
                    # that every combination gets both
                    if clustered_ends is None:
                        ends = list(ClusteredEnds)[
                            (nr_clustered + idx // len(combos)) % 2
                        ]
                    nr_clustered += 1
                t0 = time.perf_counter()
                instance = self.generate_one(
                    size=size,
                    type=s_type,
                    arrival=s_arrival,
                    timing=s_timing,
                    index=idx + 1,
                    index_digits=max(2, len(str(per_size))),
                    seed=(
                        base_seed
                        + self._seed_step_by_size[size]
                        + self._suite_seed_offset(
                            size, s_type, s_arrival, s_timing, idx // len(combos)
                        )
                    ),
                    custom_counts=(
                        custom_counts if size == ScenarioSize.CUSTOM else None
                    ),
                    context=context,
                    nr_depots=nr_depots,
                    agent_pool=agent_pool,
                    station_pool=station_pool,
                    driving_cycle=driving_cycle,
                    streets=street_map,
                    traffic=traffic,
                    limits=limits,
                    objective_costs=objective_costs,
                    clustered_ends=ends,
                )
                generation_time_s = time.perf_counter() - t0
                name = instance.scenario.spec.name
                recipe = instance.scenario.generation_data["recipe"]
                checksums[name] = recipe["checksum"]
                instance.to_json(
                    outdir / f"{name}.json", None if street_map is None else map_file
                )
                files = {"instance_file": f"{name}.json"}
                if street_map is not None:
                    files["map_file"] = map_file.name
                if plots:
                    files |= {
                        kind: Path(path).name
                        for kind, path in instance.plot(outdir).items()
                    }
                feasible = True
                if validate:
                    try:
                        instance.solution.validate_solution_feasibility()
                    except Exception as excp:  # noqa: BLE001 -- do not abort the batch
                        feasible = False
                        print(f"  VALIDATION FAILED for {name}: {excp}")

                g = instance.scenario.generation_data
                manifest.append(
                    instance.scenario.spec.to_dict()
                    | files
                    | {
                        "feasible": feasible,
                        "generation_time_s": generation_time_s,
                        "attempts": g.get("attempt", 0) + 1,
                        "nr_agents": g.get("nr_agents"),
                        "max_agents": g.get("max_agents"),
                        "fleet_growth_steps": g.get("fleet_growth_steps"),
                        "nr_requests": g.get("nr_requests"),
                        "nr_stations": g.get("nr_physical_cs"),
                        "clustered_ends": g.get("clustered_ends"),
                    }
                )
                print(f"Generated scenario: {name} ({idx + 1}/{per_size})")
        self._write_manifest(manifest, outdir)
        SuiteRecipe(
            inputs=inputs,
            checksums=checksums,
            generators=generator_versions(
                has_generated_map=isinstance(streets, TownStyle)
                or (streets is not None and streets.origin is not None)
            ),
        ).save(outdir / "suite.recipe.json")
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
        maker, inputs = cls._maker_and_arguments(
            recipe.inputs, agent_registry, station_registry
        )
        instance = maker.generate_one(**inputs)
        if instance.recipe().checksum != recipe.checksum:
            raise cls._other_result(instance.scenario.spec.name, recipe.vrpmkr_version)
        return instance

    @classmethod
    def suite_from_recipe(
        cls,
        recipe: SuiteRecipe | str | Path,
        outdir: str | Path,
        plots: bool = False,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Generate all files of a suite again from its recipe, see generate_suite. Only the
        generation times in the manifest differ.

        Args:
            recipe: The recipe, or the path of its JSON file.
            outdir: Folder for all files.
            plots: Whether to save all plots of every instance.
            agent_registry: Optional. Custom agent classes in the recipe, by agent_type.
            station_registry: Optional. Custom station classes, by station_type.

        Returns:
            list[dict[str, Any]]: Rows of the manifest, one per instance.

        Raises:
            RecipeError: If the recipe was made by another version of the generators, or
                if an instance differs from the original.
        """
        if not isinstance(recipe, SuiteRecipe):
            recipe = SuiteRecipe.load(recipe)
        recipe.check_versions()
        maker, inputs = cls._maker_and_arguments(
            recipe.inputs, agent_registry, station_registry
        )
        maker.seed_step_by_size = {
            ScenarioSize(size): step
            for size, step in inputs.pop("seed_step_by_size").items()
        }
        manifest = maker.generate_suite(outdir, plots=plots, **inputs)
        found = SuiteRecipe.load(Path(outdir) / "suite.recipe.json").checksums
        for name in recipe.checksums.keys() | found.keys():
            if recipe.checksums.get(name) != found.get(name):
                raise cls._other_result(name, recipe.vrpmkr_version)
        return manifest

    @staticmethod
    def _other_result(name: str, version: str) -> RecipeError:
        """The error for a recipe that gives another scenario than the original."""
        return RecipeError(
            f"{name} differs from the original, which was made with vrpmkr {version} "
            f"(this is {__version__}). Check that the recipe was not edited, and that "
            "custom classes are the same."
        )

    @classmethod
    def _maker_and_arguments(
        cls,
        inputs: dict[str, Any],
        agent_registry: dict[str, type[BaseAgent]] | None,
        station_registry: dict[str, type[BaseStation]] | None,
    ) -> tuple[InstanceMaker, dict[str, Any]]:
        """
        Turn the inputs of a recipe back into a maker with the same settings, and the
        arguments of generate_one or generate_suite.
        """
        inputs = copy.deepcopy(inputs)
        context = ProblemContext(inputs["context"])
        maker = cls(context=context)
        maker.freight_window_share = inputs.pop("freight_window_share")
        maker.initial_charge = inputs.pop("initial_charge")
        size_ranges = maker.size_ranges
        for size, ranges in inputs.pop("size_ranges").items():
            size_ranges[PROBLEM_CONTEXT_CONFIG[context].request_cls.KIND][
                ScenarioSize(size)
            ] = {key: (low, high) for key, (low, high) in ranges.items()}
        maker.size_ranges = size_ranges
        if (agents := inputs["agent_pool"]) is not None:
            inputs["agent_pool"] = [
                (registry.agent_from_dict(agent, agent_registry), depot_name)
                for agent, depot_name in agents
            ]
        if (stations := inputs["station_pool"]) is not None:
            inputs["station_pool"] = [
                registry.station_from_dict(station, station_registry)
                for station in stations
            ]
        if (cycle := inputs["driving_cycle"]) is not None:
            inputs["driving_cycle"] = DrivingCycle.from_dict(cycle)
        inputs["limits"] = ScenarioLimits.from_dict(inputs["limits"])
        inputs["objective_costs"] = ObjectiveCostParameters.from_dict(
            inputs["objective_costs"]
        )
        if (streets := inputs["streets"]) is not None:
            if "style" not in streets:
                inputs["streets"] = StreetMap.from_dict(streets)
            else:
                style = TownStyle.from_dict(streets["style"])
                inputs["streets"] = (
                    style.make_map(streets["seed"]) if "seed" in streets else style
                )
        return maker, inputs

    def _size_ranges_of(
        self, context: ProblemContext
    ) -> dict[ScenarioSize, dict[str, tuple[int, int]]]:
        """The size ranges that apply to a problem context."""
        return self._size_ranges[PROBLEM_CONTEXT_CONFIG[context].request_cls.KIND]

    def _shared_inputs(
        self,
        context: ProblemContext,
        nr_depots: int,
        agent_pool: list[tuple[BaseAgent, str]] | None,
        station_pool: list[BaseStation] | None,
        driving_cycle: DrivingCycle | None,
        limits: ScenarioLimits,
        objective_costs: ObjectiveCostParameters,
        streets: StreetMap | TownStyle | None,
        traffic: TrafficLevel,
    ) -> dict[str, Any]:
        """
        Collect what the results of both generate_one and generate_suite depend on:
        arguments, and settings of this maker. None stands for a built-in default.
        """
        return {
            "context": context,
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
                {"style": streets.to_dict()}
                if isinstance(streets, TownStyle)
                else None
                if streets is None
                else streets.origin or streets.to_dict()
            ),
            "traffic": traffic,
            "limits": limits.to_dict(),
            "objective_costs": objective_costs.to_dict(),
            "freight_window_share": self._freight_window_share,
            "initial_charge": self._initial_charge,
        }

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
        objective_costs: ObjectiveCostParameters,
        traffic: TrafficLevel,
    ) -> ProblemInstance:
        """
        Build one candidate with its solution: sample everything but the fleet, then
        find a small fleet for which the heuristic succeeds (see _grow_fleet).
        """
        cfg = PROBLEM_CONTEXT_CONFIG[spec.context]
        if spec.type is None or spec.arrival is None or spec.timing is None:
            raise ValueError("an imported scenario has no settings to generate from")
        counts = self._sample_counts(spec.size, spec.context, custom_counts)
        if station_pool == []:
            counts["stations"] = counts["duplicates"] = 0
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
                "clustered_ends": (
                    str(self._clustered_ends)
                    if self._clusters and cfg.request_cls is PassengerRequest
                    else None
                ),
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
                    objective_costs=objective_costs,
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
        Find a small feasible fleet by doubling its size, then bisecting. Every step
        builds the network and runs the heuristic, so trying 1, 2, 3, etc. would take
        much longer.

        This assumes that more agents never hurt. The heuristic does not guarantee that,
        so the result can be slightly larger than the smallest feasible fleet, but it is
        always feasible.

        If some visits are still late, one agent more is added as long as this lowers the
        total cost. Otherwise, an instance without a maximum delay could have so few
        agents that the penalties for delays cost more than the missing agents.

        Args:
            max_agents: Largest fleet to try.
            try_build: Function of the fleet size that returns (instance, error). If it
                fails, the instance is None and error is a message.

        Returns:
            ProblemInstance: The instance with the fleet found.

        Raises:
            InstanceGenerationError: If no fleet up to max_agents works.
        """
        best_n: int | None = None
        best_instance: ProblemInstance | None = None
        last_error = ""

        def probe(n: int) -> bool:
            # keep only the smallest feasible instance, as each one holds large matrices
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
            # doubling can skip max_agents (e.g., 1, 2, 4 with max_agents=3): try it, too
            if lo_fail < max_agents and probe(max_agents):
                hi_success = max_agents
        if hi_success is None or best_n is None or best_instance is None:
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

        while best_n < max_agents and _delay_cost(best_instance) > 0.0:
            larger, _ = try_build(best_n + 1)
            if larger is None or _total_cost(larger) >= _total_cost(best_instance):
                break
            best_n, best_instance = best_n + 1, larger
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
        Create a fleet. Every agent starts at one of the depots and returns to it.

        Default agents start with a random charge (see initial_charge). Agents from an
        agent_pool keep the soc_beg of their template.

        Args:
            nr_gen: Number of agents.
            depots: The depots by name.
            context: Problem context, which fixes the class of the agents.
            agent_pool: Optional; see generate_one.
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
        Sample requests for the given context. The classes of distance, timing, load,
        and time window occur equally often, with random values inside each class. All
        requests fit into the working day (see WORKDAY_MIN).

        Args:
            reference_max_load: Capacity (in the unit of the agents) of which the loads
                are a share (see LOAD_CLASS_CAPACITY_FRACTIONS), rounded up. Usually
                that of the largest agent in the pool. Defaults to that of the built-in
                agent.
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
        nr_locations = nr_gen * (2 if cfg.request_cls is PassengerRequest else 1)
        self._location_buffer_m = self.LOCATION_BUFFER_M * min(
            1.0, math.sqrt(25 / max(1, nr_locations))
        )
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
        Sample freight stops that follow a stop_policy (see ProblemContextConfig).

        With "any", a stop can only deliver what was picked up before. So the pickups
        minus the deliveries of all earlier stops limit each delivery, and a stop
        without anything to deliver becomes a pickup. This does not guarantee that a
        single agent has enough on board, but it avoids stops that no fleet could serve.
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
        Place stations with some distance between them. They cover the whole map,
        whatever the layout of the requests.

        Args:
            nr_gen: Number of stations. With 0, agents have to return to the depot
                before their battery is empty.
            station_pool: Optional; see generate_one.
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
            blocks = self._sample_separated_blocks(nr_gen)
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
        Sample a location for a request, in a cluster or anywhere on the map, depending
        on the spatial type. It keeps a distance from all earlier ones, unless the map
        is too crowded (see LOCATION_BUFFER_M).

        Args:
            purpose: What happens at the location. Only matters on a street map.
        """
        full_grid = [
            (x, y) for x in range(self._nr_blocks) for y in range(self._nr_blocks)
        ]
        buffer = (
            self._location_buffer_m if self._streets is None else self.STREET_BUFFER_M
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
        for one end (see ClusteredEnds). The other end is then placed at a random
        direction and distance from it, so it may land inside the same cluster,
        a different one, or the open background, depending on distance class.
        """
        if self._streets is not None:
            return self._sample_street_trip(self._streets, dist_class)
        first = self._random_location()

        def _pair(second: Point) -> tuple[Point, Point]:
            self._used_locations.append(second)
            if self._clustered_ends == ClusteredEnds.DELIVERIES:
                return second, first
            return first, second

        lo, hi = self._DIST_CLASS_RANGES_M[dist_class]
        if hi is None:
            hi = self._nr_blocks * self.BLOCK_SIZE
        grid_lo = self._grid_min
        grid_hi = self._grid_min + self._nr_blocks * self.BLOCK_SIZE

        def _candidate() -> tuple[float, float]:
            angle = self._rng.uniform(0.0, 2 * math.pi)
            dist = self._rng.uniform(lo, hi)
            return (
                first[0] + dist * math.cos(angle),
                first[1] + dist * math.sin(angle),
            )

        for _ in range(2000):
            x, y = _candidate()
            if not (grid_lo <= x <= grid_hi and grid_lo <= y <= grid_hi):
                continue
            second = self._round_location(x, y)
            if all(
                math.dist(second, used) >= self._location_buffer_m
                for used in self._used_locations
            ):
                return _pair(second)
        # fallback: relax the separation buffer but keep the distance range and
        # grid bounds (clip if needed)
        x, y = _candidate()
        return _pair(
            self._round_location(
                min(max(x, grid_lo), grid_hi), min(max(y, grid_lo), grid_hi)
            )
        )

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
        the given class. Most rides start or end at home. One end honors the spatial
        family (see ClusteredEnds), the other follows the demand of the whole map.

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
            draw = self._street_location if i < 5_000 else _anywhere
            if self._clustered_ends == ClusteredEnds.DELIVERIES:
                pickup, delivery = _anywhere(beg), draw(end)
            else:
                pickup, delivery = draw(beg), _anywhere(end)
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

    # Stations, and depots, on a map without streets are this many blocks apart in at least
    # one direction, or less if not all of them fit
    BLOCK_SEPARATION = 4

    def _sample_separated_blocks(self, n: int) -> list[tuple[int, int]]:
        """Sample blocks of the whole grid that are apart, see BLOCK_SEPARATION."""
        full_grid = [
            (x, y) for x in range(self._nr_blocks) for y in range(self._nr_blocks)
        ]
        for separation in range(self.BLOCK_SEPARATION, 0, -1):
            if n > math.ceil(self._nr_blocks / separation) ** 2:
                continue  # they cannot fit
            for _ in range(2000):
                chosen: list[tuple[int, int]] = []
                candidates = full_grid[:]
                self._rng.shuffle(candidates)
                for b in candidates:
                    if all(
                        max(abs(b[0] - c[0]), abs(b[1] - c[1])) >= separation
                        for c in chosen
                    ):
                        chosen.append(b)
                        if len(chosen) == n:
                            return chosen
        raise InstanceGenerationError(
            f"{n} stations or depots do not fit into {len(full_grid)} blocks"
        )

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
