"""
Scenario classes for EV/generic VRP and DARP instances.
Data structures and utilities for generating, loading and visualizing scenarios.
"""

from __future__ import annotations

import copy
import itertools
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import InitVar, asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D

from . import registry
from .core import (
    AgentKind,
    AnyRequest,
    BaseAgent,
    BaseRequest,
    BaseStation,
    DepotNode,
    FreightAgent,
    FreightRequest,
    PassengerAgent,
    PassengerRequest,
    Validator,
)
from .network import (
    Network,
    NodeName,
    NodeType,
)

# --------------------------------------------------
# Readability and documentation
# --------------------------------------------------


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
            ProblemSolution._delay_start_if_unused): the agent is dispatched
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
            ProblemSolution.build_feasible_solution), just the natural tendency that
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
        - VRP-like (FREIGHT): TIGHT 30-45 min, LOOSE 45-90 min, inferred
            from Solomon (1987).
    """

    TIGHT = "T"
    LOOSE = "L"


class SolutionStatus(StrEnum):
    """Solution status: Unknown, Infeasible, Feasible, Optimal."""

    UNKNOWN = "Unknown"
    INFEASIBLE = "Infeasible"
    FEASIBLE = "Feasible"
    OPTIMAL = "Optimal"


class ObjectiveComponents(StrEnum):
    """
    Components of the objective (cost) function:
        - Dispatch: One-time cost incurred when an agent leaves its depot.
        - Operation: Operating cost per km of traveled distance.
        - Charging: Cost of charging at a replenish (charging) station per min.
        - Waiting: Penalized time due to early arrivals (before time window opens).
        - Delay: Penalized time due to late departures (after time window closes).
    """

    DISPATCH = "dispatch"
    OPERATION = "operation"
    CHARGING = "charging"
    WAITING = "waiting"
    DELAY = "delay"


@dataclass
class ObjectiveCostParameters:
    """
    Scenario-specific objective coefficients.

    Attributes:
        cost_wtg: Penalized cost of waiting (due to early arrivals) per minute.
        cost_dly: Penalized cost of delays (due to late departures) per minute.
    """

    cost_wtg: float = 0.00
    cost_dly: float = 0.625

    def __post_init__(self) -> None:
        Validator.is_non_negative("cost_wtg", self.cost_wtg)
        Validator.is_non_negative("cost_dly", self.cost_dly)

    @classmethod
    def from_dict(cls, data: dict | None) -> ObjectiveCostParameters:
        return cls(**(data or {}))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass
class ScenarioSpec:
    """
    Identifies and configures a single scenario generation request.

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
    """

    size: ScenarioSize
    type: ScenarioType
    arrival: ScenarioArrival
    timing: ScenarioTiming
    stress: ScenarioStress
    index: int
    seed: int
    context: ProblemContext = ProblemContext.DARP

    @property
    def name(self) -> str:
        return (
            f"EMG_{self.context}_{self.size}_{self.index:03d}_{self.type}_"
            f"{self.arrival}_{self.timing}_{self.stress}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"name": self.name}


@dataclass
class SolutionInfo:
    """
    Contains an overview of the solution information for reporting purposes.

    Attributes:
        status: Solution status (Unknown, Infeasible, Feasible, Optimal).
        solution_time: Time taken to reach the solution.
        objective: Objective function value.
        lower_bound: Lower bound of the objective (determined only when solved as MILP).
        upper_bound: Upper bound of the objective (determined only when solved as MILP).
        solver_name: Name of the user solver. Constructive is the default heuristic.
        solver_options: Additional solver options used by the MILP.
    """

    status: SolutionStatus = SolutionStatus.UNKNOWN
    solution_time: float = 0.0
    objective: float = 1.0e38
    lower_bound: float = -1.0e38
    upper_bound: float = 1.0e38
    solver_name: str = "Constructive"
    solver_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = SolutionStatus(self.status)

    @classmethod
    def from_dict(cls, data: dict) -> SolutionInfo:
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------
# Solution nodes and agent journey
# --------------------------------------------------


@dataclass
class BaseSolutionNode:
    """
    Base heuristic-solution node: an agent's visit to a network node, with its
    arrival/departure time, load, and SoC. See additional solution nodes for
    node-type specific attributes.

    Attributes:
        name: Unique node name, check Network naming convention.
        type: Network node type.
        t_arr: Arrival time.
        t_dep: Departure time.
        load_arr: Load upon arrival.
        load_dep: Load upon departure.
        soc_arr: SoC on arrival.
        soc_dep: SoC on departure.
    """

    name: str
    type: NodeType
    location: tuple[float, float]
    t_arr: float = 0.0
    t_dep: float = 0.0
    load_arr: float = 0.0
    load_dep: float = 0.0
    soc_arr: float = 0.0
    soc_dep: float = 0.0

    def __post_init__(self) -> None:
        self.type = NodeType(self.type)

    @classmethod
    def from_dict(cls, data: dict) -> SolutionNode:
        """
        Create a solution node from a dictionary. Dispatches to the appropriate class
        based on the node type, so that mixed-type nodes(i.e., a full agent route)
        are reconstructed with a single call per node.
        """
        node_type = NodeType(data["type"])
        target_cls: type[BaseSolutionNode] = {
            NodeType.initial: InitialSolutionNode,
            NodeType.pickup: RequestSolutionNode,
            NodeType.delivery: RequestSolutionNode,
            NodeType.freight: RequestSolutionNode,
            NodeType.station: StationSolutionNode,
            NodeType.final: FinalSolutionNode,
        }.get(node_type, BaseSolutionNode)
        return target_cls(**{**data, "type": node_type})

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass
class InitialSolutionNode(BaseSolutionNode):
    """
    An initial solution node, inherits from the base solution node and includes
    waiting time at the start and the associated hub name.

    Attributes:
        t_wtg: Waiting time at initial node.
        hub_name: Name of the associated hub (depot) node.
    """

    t_wtg: float = 0.0
    hub_name: str = ""


@dataclass
class RequestSolutionNode(BaseSolutionNode):
    """
    A pickup or delivery visit, inherits from the base solution node and includes the
    request name and TW deviations.

    Attributes:
        request_name: Associated request name.
        t_wtg: Waiting time due to early arrival.
        t_dly: Delay time due to late departure.
    """

    request_name: str = ""
    t_wtg: float = 0.0
    t_dly: float = 0.0


@dataclass
class StationSolutionNode(BaseSolutionNode):
    """
    A charging-station visit, inherits from the base solution node and includes
    the physical station name and charging data (target SoC and charging time).

    Attributes:
        cs_name: Associated physical CS name.
        charge_time: Charging time needed to reach soc_target.
        soc_target: Desired SoC upon departure.
    """

    cs_name: str = ""
    charge_time: float = 0.0
    soc_target: float = 1.0


@dataclass
class FinalSolutionNode(BaseSolutionNode):
    """A final solution node, inherits from the base solution node and includes
    the associated hub name.

    Attributes:
        hub_name: Name of the associated hub (depot) node.
    """

    hub_name: str = ""


"""Type alias for all solution node types"""
SolutionNode: TypeAlias = (
    BaseSolutionNode
    | InitialSolutionNode
    | RequestSolutionNode
    | StationSolutionNode
    | FinalSolutionNode
)


class JourneyFeasibilityError(RuntimeError):
    """Raised when an agent journey is infeasible."""


@dataclass
class BaseJourney(ABC):
    """
    An agent's journey through the network: a sequence of visited nodes.
    Abstract base for PassengerJourney (DARP-like) and FreightJourney
    (VRP-like) with shared functionalities. Excludes each subclass's
    own request-insertion method: _insert_request for PassengerJourney,
    _insert_freight_stop for FreightJourney.

    BaseJourney.new(...) dispatches on the agent's KIND to readily
    select the correct concrete subclass, rather than instantiating
    PassengerJourney/FreightJourney explicitly.

    Args:
        scenario_in: The problem scenario.
        agent_name_in: The agent name.
        nodes_in: Optional. List of visited nodes composing the journey.
    Attributes:
        _nodes: List of visited nodes.
        _requests: Dict of currently served requests. For each request, pickup and
            delivery node names and their respective indices are stored.
        _stations: Dict of currently visited stations. For each station, its index
            in the agent route is stored.
    Properties:
        is_unused: True if route does not serve any requests; False otherwise.
        is_valid: A preliminary check if the route passes basic validity.
        assigned_requests: List of currently served requests.
        visited_stations: List of currently visited stations.
        route: The list of node names in route (visited) order.
        nodes: Copy of the list of nodes in route (visited) order.
    """

    scenario_in: InitVar[ProblemScenario]
    agent_name_in: InitVar[str]
    nodes_in: InitVar[list[SolutionNode] | None] = None

    _nodes: list[SolutionNode] = field(init=False, default_factory=list)
    _requests: dict[str, dict[str, int]] = field(init=False, default_factory=dict)
    _stations: dict[str, int] = field(init=False, default_factory=dict)

    @property
    def is_unused(self) -> bool:
        """Helper to identify unused agents (not serving any requests)."""
        return len(self._requests) == 0

    @property
    def is_valid(self) -> bool:
        """
        Check the basic route validity: Starting at an initial agent node, ending at
        a final node, and having no consecutive station visits.

        Returns:
            bool: True if route is valid; False otherwise.
        """
        if not isinstance(self.node(0), InitialSolutionNode):
            return False
        if not isinstance(self.node(-1), FinalSolutionNode):
            return False
        for i in self._stations.values():
            if isinstance(self.node(i - 1), StationSolutionNode):
                return False
        return True

    @property
    def assigned_requests(self) -> list[str]:
        """Return a list of currently served requests in this journey."""
        return list(self._requests)

    @property
    def visited_stations(self) -> list[str]:
        """Return a list of currently visited stations in this journey."""
        return list(self._stations)

    @property
    def route(self) -> list[str]:
        """Return the list of node names in route (visited) order."""
        return [node.name for node in self._nodes]

    @property
    def nodes(self) -> list[SolutionNode]:
        """Return a copy of the list of nodes in route (visited) order."""
        return [copy.deepcopy(node) for node in self._nodes]

    def __post_init__(
        self,
        scenario_in: ProblemScenario,
        agent_name_in: str,
        nodes_in: list[SolutionNode] | None,
    ) -> None:
        """
        Store internal variables and construct the initial journey if needed.

        Args:
            scenario_in: The problem scenario.
            agent_name_in: The agent name.
            nodes_in: Optional, list of visited nodes composing the journey. If given,
                they are assumed feasible (no route checking/updating is performed).
        """
        self._scenario = scenario_in
        self._agent_name = agent_name_in
        self._agent = self._scenario.agents[self._agent_name]
        if not nodes_in:
            return
        self._nodes = [copy.deepcopy(node) for node in nodes_in]
        self._refresh_indices(0)

    @classmethod
    def new(
        cls,
        scenario_in: ProblemScenario,
        agent_name_in: str,
        nodes_in: list[SolutionNode] | None = None,
    ) -> BaseJourney:
        """
        Construct the correct concrete journey subclass (PassengerJourney or
        FreightJourney) for the given agent, dispatching on its KIND. QoL feature,
        simpler than explicitly instantiating PassengerJourney/FreightJourney.
        """
        agent = scenario_in.agents[agent_name_in]
        target_cls = (
            PassengerJourney if agent.KIND == AgentKind.PASSENGER else FreightJourney
        )
        return target_cls(
            scenario_in=scenario_in, agent_name_in=agent_name_in, nodes_in=nodes_in
        )

    def _fix_idx(self, idx: int) -> int:
        """
        Get corrected index if negative indexing is used.

        Args:
            idx: Desired index, can be negative (-1, -2, ...) for easier referencing.

        Returns:
            int: Corrected index with respect to journey length (0, 1, 2, ...).
        """
        if idx < 0:
            return len(self._nodes) + idx
        return idx

    def node(self, idx: int) -> SolutionNode:
        """
        Return the node by its visited index.

        Args:
            idx: Node visit index in the sorted route.

        Returns:
            SolutionNode: The desired node.
        """
        return self._nodes[self._fix_idx(idx)]

    def _refresh_indices(self, i_beg: int) -> None:
        """
        Refresh indices (route positions) of served request nodes and visited stations,
        starting at the given index.

        Args:
            i_beg: Index to start parsing the data of new/modified nodes.
        """
        for idx in range(i_beg, len(self._nodes)):
            node = self.node(idx)
            if isinstance(node, StationSolutionNode):
                self._stations[node.name] = idx
            elif isinstance(node, RequestSolutionNode):
                if node.request_name not in self._requests:
                    self._requests[node.request_name] = {}
                self._requests[node.request_name][node.name] = idx

    @abstractmethod
    def _request_node_timing_and_load(
        self,
        node: RequestSolutionNode,
        tol: float,
    ) -> tuple[float, float, float, bool]:
        """
        Return (tw_early, tw_late, load_delta, extra_feasible) for a
        request-type node -- the one piece of _update_route that genuinely
        differs between passenger (pickup/delivery, load in passenger count)
        and freight (single delivery-then-pickup stop, load in kg) journeys.
        extra_feasible carries any kind-specific pre-check beyond the shared
        time-window/can_carry checks _update_route already does (e.g.
        freight's delivery-before-pickup ordering check); True if there's
        nothing extra to check.

        Args:
            node: The request-type node being propagated.
            tol: Feasibility tolerance, matching _update_route's own.
        """

    def _update_route(self, i_beg: int, tol: float = 1.0e-6) -> bool:
        """
        Partly update/propagate the route starting at the first modified node, assuming
        feasibility of unmodified nodes. Also check SoC feasibility of modified nodes.

        Args:
            i_beg: Index of the first modified node in journey.
            tol: Tolerance for SoC feasibility check.

        Returns:
            bool: True if route is SoC feasible after propagation; False otherwise.
        """
        if i_beg == 0:
            raise JourneyFeasibilityError("initial node cannot be modified.")
        soc_feasible = True
        a_name = self._agent_name
        for idx in range(i_beg, len(self._nodes)):
            n_curr = self._nodes[idx]
            n_prev = self._nodes[idx - 1]
            n_curr.t_arr = n_prev.t_dep + self._scenario.network.time(
                n_prev.name, n_curr.name, a_name
            )
            n_curr.load_arr = n_prev.load_dep
            n_curr.soc_arr = n_prev.soc_dep - self._scenario.travel_soc_drop_agent(
                a_name, n_prev.name, n_curr.name, n_prev.load_dep
            )
            if (n_curr.soc_arr - tol) < self._agent.soc_min:
                soc_feasible = False
            if isinstance(n_curr, RequestSolutionNode):
                request = self._scenario.requests[n_curr.request_name]
                tw_early, tw_late, load_delta, extra_feasible = (
                    self._request_node_timing_and_load(n_curr, tol)
                )
                if not extra_feasible:
                    soc_feasible = False
                t_wtg = max(0.0, tw_early - n_curr.t_arr)
                t_dep = n_curr.t_arr + t_wtg + request.service_time
                t_dly = max(0.0, t_dep - tw_late)
                n_curr.t_wtg = t_wtg
                n_curr.t_dly = t_dly
                n_curr.t_dep = t_dep
                n_curr.load_dep = n_curr.load_arr + load_delta
                n_curr.soc_dep = n_curr.soc_arr
                # a negative load_dep (e.g., delivering more than currently carried)
                # or one exceeding capacity is caught by can_carry (min_load=0.0)
                if not self._agent.can_carry(n_curr.load_dep):
                    soc_feasible = False
            elif isinstance(n_curr, StationSolutionNode):
                soc_dep = min(1.0, max(n_curr.soc_target, n_curr.soc_arr))
                cs = self._scenario.stations[n_curr.cs_name]
                t_chg = cs.replenish_time(n_curr.soc_arr, soc_dep)
                t_dep = n_curr.t_arr + t_chg + self._agent.service_time
                n_curr.charge_time = t_chg
                n_curr.t_dep = t_dep
                n_curr.load_dep = n_curr.load_arr
                n_curr.soc_dep = soc_dep
            elif isinstance(n_curr, FinalSolutionNode):
                n_curr.t_dep = n_curr.t_arr
                n_curr.load_dep = n_curr.load_arr
                n_curr.soc_dep = n_curr.soc_arr
                elapsed_min = n_curr.t_arr - self._nodes[0].t_dep
                if elapsed_min > (self._agent.max_drive_time_h * 60.0) + tol:
                    soc_feasible = False
            else:
                raise JourneyFeasibilityError("invalid node type.")
        return soc_feasible

    def _full_update(self, i_beg: int, tol: float = 1.0e-6) -> bool:
        """
        Refresh indices and update route, starting at the given index.

        Args:
            i_beg: Index of the first modified node in journey.
            tol: Tolerance for SoC feasibility check.

        Returns:
            bool: True if route is SoC feasible after propagation; False otherwise.
        """
        self._refresh_indices(i_beg)
        return self._update_route(i_beg, tol)

    def _remove_request(self, r_name: str) -> tuple[bool, bool]:
        """
        Remove pickup and delivery of a request by its name. Propagate route afterwards
        and return whether the new route is SoC feasible.

        Args:
            r_name: Request name to be removed.

        Returns:
            bool: True if SoC is feasible after route propagation; False otherwise. If
                request is not served by agent, no route update occurs, and SoC is
                considered feasible by default.
            bool: True if request was removed successfully; False if request does not
                exist (is not served) in the agent journey.
        """
        if r_name not in self._requests:
            return (True, False)
        r_nodes = self._requests.pop(r_name)
        for idx in sorted([v for v in r_nodes.values()], reverse=True):
            self._nodes.pop(idx)
        soc_feasible = self._full_update(idx)  # starting at pickup
        if not soc_feasible:
            raise JourneyFeasibilityError(
                f"Journey should be SoC feasible after request removal of {r_name}."
            )
        return (soc_feasible, True)

    def _remove_station(self, s_name: str) -> tuple[bool, bool]:
        """
        Remove one charging station visit by its name. Propagate route afterwards and
        return whether the new route is SoC feasible.

        Args:
            s_name: Name of the specific visited station *node* (e.g., a
                duplicate-copy name like "f_1_1", as tracked by
                visited_stations) -- not the abstract physical station id
                (e.g., "station_1").

        Returns:
            bool: True if SoC is feasible after route propagation; False otherwise. If
                station is not visited by agent, no route update occurs, and SoC is
                considered feasible by default.
            bool: True if station was removed successfully; False if station does not
                exist (is not visited) in the agent journey.
        """
        if s_name not in self._stations:
            return (True, False)
        idx = self._stations.pop(s_name)
        self._nodes.pop(idx)
        soc_feasible = self._full_update(idx)
        return (soc_feasible, True)

    def _insert_at(
        self, node: RequestSolutionNode | StationSolutionNode, idx: int
    ) -> None:
        """
        Insert a request or station node at the give index (shifts nodes to the right).

        Args:
            node: Node to be inserted.
            idx: Route index, at which the node is to be inserted.
        """
        self._nodes.insert(idx, copy.deepcopy(node))

    def _insert_station(self, node: StationSolutionNode, idx: int) -> bool:
        """
        Insert station node before idx. Propagate route afterwards and return whether
        the new route is SoC feasible.

        Args:
            node: Station node.
            idx: Route index, at which the station node is to be inserted.

        Returns:
            bool: True if SoC is feasible after route propagation; False otherwise.
        """
        idx = self._fix_idx(idx)
        name = node.name
        if name in self._stations:
            raise JourneyFeasibilityError(f"Station {name} already exists in journey")
        self._insert_at(node, idx)
        return self._full_update(idx)

    def _append(self, node: SolutionNode) -> bool:
        """
        Append a node (insert at the end). Propagate route afterwards and return whether
        the new route is SoC feasible.

        Args:
            node: Solution node, to be added at the end of the current route.

        Returns:
            bool: True if SoC is feasible after route propagation; False otherwise.
        """
        self._nodes.append(copy.deepcopy(node))
        return self._full_update(len(self._nodes) - 1)

    @classmethod
    def from_dict(
        cls, data: dict, scenario_in: ProblemScenario, agent_name_in: str
    ) -> BaseJourney:
        """
        Reconstruct the correct concrete journey subclass from a dictionary
        and a problem scenario (dispatches via new(), based on the agent's
        KIND -- same as constructing fresh).

        Args:
            data: Serialized agent journey, contains (nodes) data as an ordered list.
            scenario_in: Problem scenario.
            agent_name_in: Associated agent name.
        """
        nodes = data.get("nodes", [])
        if nodes:
            nodes = [BaseSolutionNode.from_dict(n) for n in nodes]
        return cls.new(
            scenario_in=scenario_in, agent_name_in=agent_name_in, nodes_in=nodes
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation with useful reporting data."""
        return {
            "is_unused": self.is_unused,
            "assigned_requests": self.assigned_requests,
            "visited_stations": self.visited_stations,
            "route": self.route,
            "nodes": [n.to_dict() for n in self.nodes],
        }


@dataclass
class PassengerJourney(BaseJourney):
    """DARP-like journey: requests are pickup+delivery node pairs, load is a
    passenger count."""

    def _request_node_timing_and_load(
        self, node: RequestSolutionNode, tol: float
    ) -> tuple[float, float, float, bool]:
        request = self._scenario.passenger_request(node.request_name)
        if node.type == NodeType.pickup:
            return (
                request.tw_pickup_early,
                request.tw_pickup_late,
                float(request.load_psg),
                True,
            )
        return (
            request.tw_delivery_early,
            request.tw_delivery_late,
            -float(request.load_psg),
            True,
        )

    def _insert_request(
        self,
        p_node: RequestSolutionNode,
        d_node: RequestSolutionNode,
        p_idx: int,
        d_idx: int,
    ) -> bool:
        """
        Insert request nodes: pickup before p_idx, delivery before d_idx. Note that the
        given indices refer to the original route and that d_idx is automatically
        incremented by 1. For example, invoking this function with (p_idx=1, d_idx=1)
        will insert the pickup and delivery nodes directly after each other, with the
        pickup node at index 1 and delivery at index 2 in the new (shifted) route. The
        original node at index 1 is shifted to index 3. Propagate route afterwards and
        return whether the new route is SoC feasible.

        Args:
            p_node: Request pickup node.
            d_node: Request delivery node.
            p_idx: Route index, at which the pickup node is to be inserted.
            d_idx: Route index, at which the delivery node is to be inserted.

        Returns:
            bool: True if SoC is feasible after route propagation; False otherwise.
        """
        p_idx = self._fix_idx(p_idx)
        d_idx = self._fix_idx(d_idx)
        if d_idx < p_idx:
            raise JourneyFeasibilityError(
                f"Delivery index {d_idx} must be after pickup index {p_idx}"
            )
        r_name = p_node.request_name
        if r_name != d_node.request_name:
            raise JourneyFeasibilityError(
                f"Inconsistent request name for {p_node.name} and {d_node.name}"
            )
        if r_name in self._requests:
            raise JourneyFeasibilityError(f"Request {r_name} already exists in journey")
        # insert pickup and delivery, increment (shift) delivery index by one
        self._insert_at(p_node, p_idx)
        d_idx += 1
        self._insert_at(d_node, d_idx)
        return self._full_update(p_idx)


@dataclass
class FreightJourney(BaseJourney):
    """VRP-like journey: requests are single delivery-then-pickup stops,
    load is in kg."""

    def _request_node_timing_and_load(
        self, node: RequestSolutionNode, tol: float
    ) -> tuple[float, float, float, bool]:
        request = self._scenario.freight_request(node.request_name)
        # Delivery happens before pickup at this stop: the agent cannot
        # deliver more than it is currently carrying, even if a
        # simultaneous pickup would bring the *net* change back to
        # something that looks valid (e.g., pickup=delivery=50kg nets to 0,
        # but is still infeasible from an empty start).
        extra_feasible = (node.load_arr + tol) >= request.load_delivery
        return request.tw_early, request.tw_late, request.net_load_delta, extra_feasible

    def _insert_freight_stop(self, node: RequestSolutionNode, idx: int) -> bool:
        """
        Insert a single freight-stop node (delivery-then-pickup) before idx.
        Propagate route afterwards and return whether the new route is feasible.

        Args:
            node: Freight-stop request node (type=NodeType.freight).
            idx: Route index, at which the node is to be inserted.

        Returns:
            bool: True if SoC/load/max-drive-time are feasible after route
                propagation; False otherwise.
        """
        idx = self._fix_idx(idx)
        r_name = node.request_name
        if r_name in self._requests:
            raise JourneyFeasibilityError(f"Request {r_name} already exists in journey")
        self._insert_at(node, idx)
        return self._full_update(idx)


# --------------------------------------------------
# Problem scenario and solution (generation)
# --------------------------------------------------


class ScenarioFeasibilityError(RuntimeError):
    """Raised when the scenario data fails a basic feasibility check."""


class SolutionGenerationError(RuntimeError):
    """Raised when the constructive heuristic cannot generate a feasible solution."""


class SolutionFeasibilityError(RuntimeError):
    """
    Raised when a stored solution fails feasibility validation. Examples include:
        Starting at an incorrect initial node.
        Cycles/Loops detected in the travel routes.
        Load mismatch at request nodes.
        Incomplete routes terminating before hubs.
    """


class InstanceCompatibilityError(RuntimeError):
    """Raised when the instance scenario and solution scenario are incompatible."""


@dataclass
class ProblemScenario:
    """
    A fully specified VRP/DARP scenario: its spec, agents, requests, charging
    stations, depots, road network, and all inferred trip data.

    Attributes:
        spec: Scenario specifications and configurations.
        agents: Dict of agents, keyed by name.
        requests: Dict of requests, keyed by name.
        stations: Dict of network stations (with copies/duplicates), keyed by name.
        depots: Dict of network hubs, keyed by name.
        nr_duplicates: Number of CS copies for each physical CS.
        network: Problem (road) network.
        generation_data: Dict of additional generation-related data.
        objective_costs: Dict of objective (cost) parameters, e.g., cost_dly.
        trip_dist: Inferred data. Dist matrix with key (i, j) -- agent-independent
            (purely geometric).
        trip_time: Inferred data. Time matrix with key (i, j) -- agent-independent
            (one shared driving cycle per instance). Energy consumption itself
            is *not* precomputed into a matrix (unlike dist/time): it's
            agent-specific and, since agents are now pluggable, is not assumed
            to follow any particular formula -- see travel_soc_drop_agent,
            which calls each agent's own energy_per_trip() on demand, reusing
            the (agent-independent, already-cached) raw segment breakdown
            from Network.segments().
    """

    spec: ScenarioSpec
    agents: dict[str, BaseAgent]
    requests: Mapping[str, AnyRequest]
    stations: dict[str, BaseStation]
    depots: dict[str, DepotNode]
    nr_duplicates: int
    network: Network
    generation_data: dict[str, Any]
    objective_costs: ObjectiveCostParameters = field(
        default_factory=ObjectiveCostParameters
    )
    trip_dist: dict[tuple, float] = field(init=False, default_factory=dict)
    trip_time: dict[tuple, float] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        """Compute inferred trip data and validate the scenario elements."""
        self.trip_dist, self.trip_time = self._build_trip_dicts(self.network)
        self.validate_basic_feasibility(
            self.agents, self.requests, self.stations, self.network
        )

    def passenger_request(self, r_name: str) -> PassengerRequest:
        """
        Return a passenger request by its name.

        Raises:
            TypeError: If the request is of another kind.
        """
        request = self.requests[r_name]
        if not isinstance(request, PassengerRequest):
            raise TypeError(f"{r_name} is not a passenger request")
        return request

    def freight_request(self, r_name: str) -> FreightRequest:
        """
        Return a freight request by its name.

        Raises:
            TypeError: If the request is of another kind.
        """
        request = self.requests[r_name]
        if not isinstance(request, FreightRequest):
            raise TypeError(f"{r_name} is not a freight request")
        return request

    @staticmethod
    def _build_trip_dicts(
        network: Network,
    ) -> tuple[dict[tuple, float], dict[tuple, float]]:
        """
        Precompute trip dist/time for every node pair. Agent-independent
        (purely geometric + one shared driving cycle per instance), so this
        is the only precomputed trip data -- energy consumption is agent-
        specific and computed on demand (see travel_soc_drop_agent), since
        agents are pluggable and their energy_per_trip() is not assumed to
        follow any particular formula.

        Args:
            network: The problem network with unique node names.

        Returns:
            dict[tuple, float]: Dist matrix with key (i, j).
            dict[tuple, float]: Time matrix with key (i, j).
        """
        dist: dict[tuple, float] = {}
        time: dict[tuple, float] = {}
        names = [n.name for n in network.nodes]
        for n_i in names:
            for n_j in names:
                dist[(n_i, n_j)] = network.dist(n_i, n_j)
                time[(n_i, n_j)] = network.time(n_i, n_j)
        return dist, time

    def travel_soc_drop_agent(
        self,
        a_name: str,
        n_beg: str,
        n_end: str,
        load_native: float = 0.0,
    ) -> float:
        """
        Return the resource (SoC-like) fraction consumed traveling from n_beg
        to n_end, via the agent's own energy_per_trip() -- computed on demand
        from the raw segment breakdown (the network's nominal one, or this
        specific agent's own driving-cycle override if it has one -- see
        BaseAgent.driving_cycle/Network.segments), so this works uniformly for
        any BaseAgent implementation, built-in or user-supplied.

        Args:
            a_name: Agent name.
            n_beg: Name of outbound (first) node.
            n_end: Name of inbound (second) node.
            load_native: Load carried during the trip, in the agent's own
                native load unit (passenger count, kg, ...).

        Returns:
            float: Resource fraction consumed when a_name travels from n_beg
                to n_end with the given load.
        """
        agent = self.agents[a_name]
        segments = self.network.segments(n_beg, n_end, a_name)
        return agent.energy_per_trip(segments, load_native)

    def travel_arc(
        self,
        a_name: str,
        n_beg: str,
        n_end: str,
        t_beg: float,
        soc_beg: float,
        load_native: float = 0.0,
    ) -> tuple[float, float]:
        """
        Return arrival time and SoC, respecting a_name's own driving-cycle
        override if it has one (see BaseAgent.driving_cycle).

        Args:
            a_name: Agent name.
            n_beg: Name of outbound (first) node.
            n_end: Name of inbound (second) node.
            t_beg: Time at outbound node.
            soc_beg: SoC at outbound node.
            load_native: Load carried during the trip, in the agent's native load
                unit (passenger count for PassengerAgent, kg for FreightAgent).

        Returns:
            float: Arrival time after a_name travels from n_beg to n_end.
            float: Arrival SoC after a_name travels from n_beg to n_end.
        """
        consumption = self.travel_soc_drop_agent(a_name, n_beg, n_end, load_native)
        travel_time = self.network.time(n_beg, n_end, a_name)
        return t_beg + travel_time, soc_beg - consumption

    def evaluate_objective(
        self, agent_journeys: dict[str, BaseJourney]
    ) -> tuple[float, dict[ObjectiveComponents, float], dict[str, float]]:
        """
        Evaluate the common MILP/ALNS objective route-wise.

        Args:
            agent_journeys: Dict of agent names and their journeys.

        Returns:
            float: The total (cumulative) objective cost.
            dict[ObjectiveComponents, float]: Objective cost split by its components.
            dict[str, float]: Objective cost contribution split by agent name.
        """
        components = {k: 0.0 for k in ObjectiveComponents}
        routes = {k: 0.0 for k in agent_journeys}
        for a_name, journey in agent_journeys.items():
            if not journey.is_unused:
                cost_dsp = self.agents[a_name].cost_dispatch
                components[ObjectiveComponents.DISPATCH] += cost_dsp
                routes[a_name] += cost_dsp
            # accumulate operating cost even if agent is "not dispatched"
            route = journey.route
            cost_opr = (
                1.0e-3
                * self.agents[a_name].cost_per_km_opr
                * sum(self.trip_dist[(i, j)] for i, j in itertools.pairwise(route))
            )
            components[ObjectiveComponents.OPERATION] += cost_opr
            routes[a_name] += cost_opr
            for node in journey.nodes:
                if isinstance(node, StationSolutionNode):
                    cost_chg = (
                        self.stations[node.cs_name].cost_per_min * node.charge_time
                    )
                    components[ObjectiveComponents.CHARGING] += cost_chg
                    routes[a_name] += cost_chg
                elif isinstance(node, RequestSolutionNode):
                    cost_wtg = self.objective_costs.cost_wtg * node.t_wtg
                    components[ObjectiveComponents.WAITING] += cost_wtg
                    routes[a_name] += cost_wtg
                    cost_dly = self.objective_costs.cost_dly * node.t_dly
                    components[ObjectiveComponents.DELAY] += cost_dly
                    routes[a_name] += cost_dly
        components = {k: float(v) for k, v in components.items()}
        return sum(components.values()), components, routes

    @staticmethod
    def validate_basic_feasibility(
        agents: dict[str, BaseAgent],
        requests: Mapping[str, AnyRequest],
        stations: dict[str, BaseStation],
        network: Network,
    ) -> None:
        """
        Validate capacity compatibility and basic energy reachability.

        A request is considered reachable for a given agent if it can be served
        via a CS round-trip (nearest station before/after) OR a hub round-trip
        (the agent's own depot before/after, assuming a full charge); relaxing
        SoC is never an option. With no charging stations at all (station_nodes
        empty), only the hub round-trip is checked -- this is what makes
        zero-CS scenarios natively supported: agents that cannot vist any station
        are still feasible as long as every request fits in a single full-charge
        trip from some agent's depot.

        A static method (not tied to a constructed ProblemScenario), so a
        proposed agents/requests/stations/network combination can be validated
        before committing to building a full scenario -- useful for a
        pre-flight check, or for anything (e.g., an external solver-integration
        layer) that wants to sanity-check a candidate configuration on its own.

        Args:
            agents: Candidate agents, keyed by name.
            requests: Candidate requests, keyed by name.
            stations: Candidate stations, keyed by name (may be empty).
            network: The (already-built) network connecting all of the above.

        Raises:
            ScenarioFeasibilityError: If any request or agent fails the check.
        """
        station_nodes = [network.single_node(cs).name for cs in stations]
        for r_name, request in requests.items():
            if isinstance(request, PassengerRequest):
                load = request.peak_load
                a_compatible = [
                    a_name for a_name, agent in agents.items() if agent.can_carry(load)
                ]
                if not a_compatible:
                    raise ScenarioFeasibilityError(
                        f"{r_name} load is incompatible with every agent"
                    )
                p_node, d_node = network.pickup_delivery_nodes(r_name)
                p_name, d_name = p_node.name, d_node.name
                s_near_p = (
                    min(station_nodes, key=lambda n: network.dist(n, p_name))
                    if station_nodes
                    else None
                )
                s_near_d = (
                    min(station_nodes, key=lambda n: network.dist(d_name, n))
                    if station_nodes
                    else None
                )
                feasible = False
                for a_name in a_compatible:
                    agent = agents[a_name]
                    hub_name = network.single_node(agent.depot_name).name
                    for n_beg, n_end in ((s_near_p, s_near_d), (hub_name, hub_name)):
                        if n_beg is None or n_end is None:
                            continue  # no CS round-trip possible: skip that option
                        # assume the round trip starts fully charged (SoC=1.0)
                        soc_curr = 1.0 - agent.energy_per_trip(
                            network.segments(n_beg, p_name, a_name), 0
                        )
                        soc_curr -= agent.energy_per_trip(
                            network.segments(p_name, d_name, a_name), load
                        )
                        soc_curr -= agent.energy_per_trip(
                            network.segments(d_name, n_end, a_name), 0
                        )
                        if soc_curr >= agent.soc_min:
                            feasible = True
                            break
                    if feasible:
                        break
                if not feasible:
                    raise ScenarioFeasibilityError(
                        f"{r_name} is unreachable via any CS or hub round-trip"
                    )
            else:  # FreightRequest: a single node, delivery then pickup
                a_compatible = [
                    a_name
                    for a_name, agent in agents.items()
                    if agent.can_carry(request.peak_load)
                ]
                if not a_compatible:
                    raise ScenarioFeasibilityError(
                        f"{r_name} load is incompatible with every agent"
                    )
                s_name = network.single_node(r_name).name
                s_near = (
                    min(station_nodes, key=lambda n: network.dist(n, s_name))
                    if station_nodes
                    else None
                )
                feasible = False
                for a_name in a_compatible:
                    agent = agents[a_name]
                    hub_name = network.single_node(agent.depot_name).name
                    for anchor in (s_near, hub_name):
                        if anchor is None:
                            continue  # no CS round-trip possible: skip that option
                        # assume the round trip starts fully charged (SoC=1.0),
                        # carrying the delivery load (worst case for the
                        # outbound leg)
                        soc_curr = 1.0 - agent.energy_per_trip(
                            network.segments(anchor, s_name, a_name),
                            request.load_delivery,
                        )
                        if soc_curr < agent.soc_min:
                            continue
                        soc_curr -= agent.energy_per_trip(
                            network.segments(s_name, anchor, a_name),
                            request.load_pickup,
                        )
                        if soc_curr >= agent.soc_min:
                            feasible = True
                            break
                    if feasible:
                        break
                if not feasible:
                    raise ScenarioFeasibilityError(
                        f"{r_name} is unreachable via any CS or hub round-trip"
                    )
        for a_name, agent in agents.items():
            a_node = network.single_node(a_name).name
            for node_name in station_nodes:
                soc_drop = agent.energy_per_trip(
                    network.segments(a_node, node_name, a_name), 0
                )
                if (agent.soc_beg - soc_drop) < agent.soc_min:
                    raise ScenarioFeasibilityError(
                        f"{a_name} cannot reach {node_name} from its start"
                    )

    def plot_network(
        self, legend: bool | None = None, show: bool = True, outfile: str = ""
    ) -> None:
        """
        Plot the scenario network and optionally save it, dispatches to network.

        Args:
            legend: Optional. Whether to create a legend for the plot. Default is False.
            show: Optional. Whether to show the plot. Default is True.
            outfile: File name to save plot figure. File is not created if empty.
        """
        if legend is None:
            legend = True
            if self.spec.size in (ScenarioSize.XL, ScenarioSize.XXL):
                legend = False
        self.network.plot_network(
            title=f"Network: {self.spec.name}",
            legend=legend,
            show=show,
            outfile=outfile,
        )

    @classmethod
    def from_dict(
        cls,
        data: dict,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> ProblemScenario:
        """
        Reconstruct and validate a ProblemScenario from serialized dictionaries.

        Args:
            data: Serialized scenario dict (from to_dict()).
            agent_registry: Optional extra agent_type -> class registry (e.g., an
                InstanceMaker's own registrations), checked before the built-in
                registry when resolving custom agent classes. Only needed if the
                scenario contains agents built from a class this package doesn't
                ship itself; not needed for PassengerAgent/FreightAgent.
            station_registry: Optional extra station_type -> class registry,
                analogous to agent_registry.
        """
        g = data["generation_data"]
        scenario = cls(
            spec=ScenarioSpec(
                size=ScenarioSize(g["size"]),
                type=ScenarioType(g["type"]),
                arrival=ScenarioArrival(g["arrival"]),
                timing=ScenarioTiming(g["timing"]),
                stress=ScenarioStress(g["stress"]),
                index=int(g["index"]),
                seed=int(g["seed"]),
                context=ProblemContext(g.get("context", ProblemContext.DARP)),
            ),
            agents={
                k: registry.agent_from_dict(v, agent_registry)
                for k, v in data.get("agents", {}).items()
            },
            requests={
                k: BaseRequest.from_dict(v) for k, v in data.get("requests", {}).items()
            },
            stations={
                k: registry.station_from_dict(v, station_registry)
                for k, v in data.get("charging_stations", {}).items()
            },
            depots={
                k: DepotNode.from_dict(v) for k, v in data.get("depots", {}).items()
            },
            nr_duplicates=int(g.get("nr_duplicates_per_cs", 0)),
            network=Network.from_dict(data["network"]),
            generation_data=g,
            objective_costs=ObjectiveCostParameters.from_dict(
                data.get("objective_costs")
            ),
        )
        return scenario

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable scenario representation without inferred data."""
        return {
            "name": self.spec.name,
            "generation_data": self.generation_data,
            "objective_costs": self.objective_costs.to_dict(),
            "agents": {k: v.to_dict() for k, v in self.agents.items()},
            "requests": {k: v.to_dict() for k, v in self.requests.items()},
            "charging_stations": {k: v.to_dict() for k, v in self.stations.items()},
            "depots": {k: v.to_dict() for k, v in self.depots.items()},
            "nr_duplicates_per_cs": self.nr_duplicates,
            "network": self.network.to_dict(),
        }

    def to_learning_features(self) -> dict[str, Any]:
        """
        Export a flat, model-agnostic feature representation for learning-based
        consumption (e.g., graph/attention-based neural solvers), complementing the
        full JSON dump in to_dict(). Every request feature is normalized to (roughly)
        [0, 1], so instances of different grid sizes, load capacities, and planning
        horizons are directly comparable as training examples -- a common
        preprocessing step in neural VRP/DARP solvers built on Python's
        learning-based ecosystem:
          - Coordinates are min-max normalized over the scenario's own bounding box.
          - Passenger/equipment demands are normalized by the scenario's own maximum
            passenger/equipment demand (each request feature scaled independently).
          - Timing variables (all four time-window bounds) are normalized by
            (max request tw_delivery_late + tol), where tol is a 5% margin of that
            maximum -- the same relative margin already used for the horizon axis in
            plot_timing() -- so that a request delayed up to (but not exceeding) the
            latest delivery deadline across the scenario never normalizes to exactly
            1.0, since this generator's time windows are soft (delay is penalized, not
            forbidden) and can legitimately extend past tw_delivery_late.

        Returns:
            dict[str, Any]: "requests" (per-request rows: normalized pickup/delivery
                coordinates, demands, and time-window bounds), "stations" (normalized
                coordinates and duplicate capacity), "depot" (normalized coordinate),
                and "meta" (scenario-level scalars and the normalization constants
                used, so features can be denormalized downstream).
        """
        xs = [node.location[0] for node in self.network.nodes]
        ys = [node.location[1] for node in self.network.nodes]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        x_range_inv = 1.0 / max(1.0e-9, x_max - x_min)
        y_range_inv = 1.0 / max(1.0e-9, y_max - y_min)

        def _norm_loc(loc: tuple[float, float]) -> tuple[float, float]:
            x, y = loc
            return (
                (x - x_min) * x_range_inv,
                (y - y_min) * y_range_inv,
            )

        tw_max_native = max(
            r.tw_delivery_late if isinstance(r, PassengerRequest) else r.tw_late
            for r in self.requests.values()
        )
        tol = 0.05 * tw_max_native
        t_upper = tw_max_native + tol
        t_upper_inv = 1.0 / max(1.0e-9, t_upper)

        def _norm_tw(t: float) -> float:
            return t * t_upper_inv

        max_load = max((agent.max_load for agent in self.agents.values()), default=1)
        max_load_inv = 1.0 / max(1.0e-9, max_load)

        def _norm_load(load: float) -> float:
            return load * max_load_inv

        requests = []
        for r_name, request in self.requests.items():
            if isinstance(request, PassengerRequest):
                requests.append(
                    {
                        "name": r_name,
                        "pickup_xy": _norm_loc(request.pickup_location),
                        "delivery_xy": _norm_loc(request.delivery_location),
                        "load": _norm_load(request.load_psg),
                        "tw_pickup": (
                            _norm_tw(request.tw_pickup_early),
                            _norm_tw(request.tw_pickup_late),
                        ),
                        "tw_delivery": (
                            _norm_tw(request.tw_delivery_early),
                            _norm_tw(request.tw_delivery_late),
                        ),
                    }
                )
            else:
                requests.append(
                    {
                        "name": r_name,
                        "stop_xy": _norm_loc(request.location),
                        "load_pickup": _norm_load(request.load_pickup),
                        "load_delivery": _norm_load(request.load_delivery),
                        "tw": (_norm_tw(request.tw_early), _norm_tw(request.tw_late)),
                    }
                )
        stations = [
            {
                "name": cs_name,
                "xy": _norm_loc(station.location),
                "nr_duplicates": self.nr_duplicates,
            }
            for cs_name, station in self.stations.items()
        ]
        depot_features = [
            {"name": d_name, "xy": _norm_loc(depot.location)}
            for d_name, depot in self.depots.items()
        ]
        meta = {
            "context": str(self.spec.context),
            "nr_agents": len(self.agents),
            "nr_requests": len(self.requests),
            "nr_stations": len(self.stations),
            "nr_depots": len(self.depots),
            "grid_size_m": x_max - x_min if x_max > x_min else y_max - y_min,
            "spatial_type": str(self.spec.type),
            "mix_ratio": self.generation_data.get("mix_ratio"),
            "normalization": {
                "time_upper_bound": t_upper,
                "time_tolerance": tol,
                "max_load": max_load,
            },
        }
        return {
            "requests": requests,
            "stations": stations,
            "depots": depot_features,
            "meta": meta,
        }


@dataclass
class ProblemSolution:
    """
    The complete solution to a ProblemScenario, comprising the scenario name, minimum
    SoC at all nodes, and the journey of each agent (served requests, route, and visited
    nodes).

    Attributes:
        scenario: The problem scenario.
        solution_info: Overview of the solution information.
        agent_journeys: Dict of BaseJourney objects, sorted by agent names.
        _station_usage: Dict of CS names, their currently available duplicate index, and
            their maximum number of CS copies (limit).
    Properties:
        scenario_name: The problem scenario name.
        _available_stations: Earliest available instances of CS copies, which have not
            exceeded their duplicate limit.
    """

    scenario: ProblemScenario
    solution_info: SolutionInfo = field(default_factory=SolutionInfo)
    agent_journeys: dict[str, BaseJourney] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Prepare internal variables."""
        self._station_usage: dict[str, list[int]] = {
            name: [1, self.scenario.nr_duplicates + 1]
            for name in self.scenario.stations
        }
        self._hubs = [
            self.scenario.network.single_node(h) for h in self.scenario.depots
        ]

    @property
    def scenario_name(self) -> str:
        """Inferred property: scenario name."""
        return self.scenario.spec.name

    @property
    def _available_stations(self) -> list[str]:
        """
        Names of earliest available station instances (CS copies), which have not
        exceeded their duplicate limit.
        """
        return [
            NodeName.make_station_dpl_name(dpl_idx, NodeName.index(cs_name))
            for cs_name, (dpl_idx, limit) in self._station_usage.items()
            if dpl_idx <= limit
        ]

    @classmethod
    def from_dict(cls, data: dict, scenario: ProblemScenario) -> ProblemSolution:
        """
        Reconstruct a ProblemSolution from serialized dictionaries and a scenario.

        Args:
            data: Dict solution data with (solution_info) and (agent_journeys).
            scenario: Problem scenario.
        """
        return cls(
            scenario=scenario,
            solution_info=SolutionInfo.from_dict(data.get("solution_info", {})),
            agent_journeys={
                k: BaseJourney.from_dict(v, scenario_in=scenario, agent_name_in=k)
                for k, v in data.get("agent_journeys", {}).items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable solution representation without scenario data."""
        return {
            "scenario_name": self.scenario_name,
            "solution_info": self.solution_info.to_dict(),
            "agent_journeys": {k: v.to_dict() for k, v in self.agent_journeys.items()},
        }

    def _soc_after_passenger_request(
        self, a_name: str, n_beg: str, soc_beg: float, r_name: str
    ) -> tuple[str, float] | None:
        """
        Compute the node reached and SoC remaining after serving a passenger
        request (pickup then delivery), without any CS/hub reachability check.

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            r_name: Request name to be serviced.

        Returns:
            tuple[str, float] | None: (delivery node name, SoC on arrival) if the
                pickup-then-delivery trip stays above soc_min throughout; None if
                it would subceed soc_min at any point.
        """
        agent = self.scenario.agents[a_name]
        request = self.scenario.passenger_request(r_name)
        p_node, d_node = self.scenario.network.pickup_delivery_nodes(r_name)
        p_name, d_name = p_node.name, d_node.name
        soc_p = soc_beg - self.scenario.travel_soc_drop_agent(a_name, n_beg, p_name)
        if soc_p < agent.soc_min:
            return None
        soc_d = soc_p - self.scenario.travel_soc_drop_agent(
            a_name, p_name, d_name, request.load_psg
        )
        if soc_d < agent.soc_min:
            return None
        return d_name, soc_d

    def _soc_after_freight_stop(
        self, a_name: str, n_beg: str, soc_beg: float, load_beg: float, r_name: str
    ) -> tuple[str, float] | None:
        """
        Compute the node reached and SoC remaining after visiting a freight stop
        (delivery then pickup), without any CS/hub reachability check.

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            load_beg: Load currently carried by the agent (kg), before the stop.
            r_name: Request (freight stop) name to be serviced.

        Returns:
            tuple[str, float] | None: (stop node name, SoC on arrival) if the trip
                stays above soc_min and the resulting load stays within capacity;
                None otherwise.
        """
        agent = self.scenario.agents[a_name]
        request = self.scenario.freight_request(r_name)
        s_name = self.scenario.network.single_node(r_name).name
        # Delivery happens before pickup: cannot deliver more than currently
        # carried, even if a simultaneous pickup would net out to something
        # that looks capacity-valid (see the matching check in _update_route).
        if load_beg < request.load_delivery:
            return None
        if not agent.can_carry(load_beg + request.net_load_delta):
            return None
        soc_s = soc_beg - self.scenario.travel_soc_drop_agent(
            a_name, n_beg, s_name, load_beg
        )
        if soc_s < agent.soc_min:
            return None
        return s_name, soc_s

    def _can_do_request_then_reach_cs(
        self, a_name: str, n_beg: str, soc_beg: float, r_name: str
    ) -> bool:
        """
        Check passenger-request service and subsequent reachability of the
        nearest station.

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            r_name: Request name to be serviced.

        Returns:
            bool: True if request can be served and a station can be visited
                afterwards; False otherwise.
        """
        result = self._soc_after_passenger_request(a_name, n_beg, soc_beg, r_name)
        if result is None:
            return False
        d_name, soc_d = result
        return self._nearest_reachable_station(a_name, d_name, soc_d) is not None

    def _can_do_request_then_reach_hub(
        self, a_name: str, n_beg: str, soc_beg: float, r_name: str, h_name: str
    ) -> bool:
        """
        Check passenger-request service and subsequent reachability of the given
        hub (used when no CS round-trip is available/feasible: a request is
        feasible for an agent if it can be served from a CS round-trip OR from a
        hub round-trip).

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            r_name: Request name to be serviced.
            h_name: Hub (depot) name to be checked.

        Returns:
            bool: True if request can be served and the given hub can be visited
                afterwards; False otherwise.
        """
        result = self._soc_after_passenger_request(a_name, n_beg, soc_beg, r_name)
        if result is None:
            return False
        d_name, soc_d = result
        soc_h = soc_d - self.scenario.travel_soc_drop_agent(a_name, d_name, h_name)
        return soc_h >= self.scenario.agents[a_name].soc_min

    def _can_do_freight_stop_then_reach_cs(
        self, a_name: str, n_beg: str, soc_beg: float, load_beg: float, r_name: str
    ) -> bool:
        """
        Check a single freight-stop visit (delivery-then-pickup) and subsequent
        reachability of the nearest station.

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            load_beg: Load currently carried by the agent (kg).
            r_name: Request (freight stop) name to be serviced.

        Returns:
            bool: True if the stop can be served (capacity- and SoC-feasible) and a
                station can subsequently be reached; False otherwise.
        """
        result = self._soc_after_freight_stop(a_name, n_beg, soc_beg, load_beg, r_name)
        if result is None:
            return False
        s_name, soc_s = result
        request = self.scenario.freight_request(r_name)
        load_after = load_beg + request.net_load_delta
        nearest = self._nearest_reachable_station(a_name, s_name, soc_s, load_after)
        return nearest is not None

    def _can_do_freight_stop_then_reach_hub(
        self,
        a_name: str,
        n_beg: str,
        soc_beg: float,
        load_beg: float,
        r_name: str,
        h_name: str,
    ) -> bool:
        """
        Check a single freight-stop visit (delivery-then-pickup) and subsequent
        reachability of the given hub (used when no CS round-trip is
        available/feasible: a stop is feasible for an agent if it can be served
        from a CS round-trip OR from a hub round-trip).

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            load_beg: Load currently carried by the agent (kg), before the stop.
            r_name: Request (freight stop) name to be serviced.
            h_name: Hub (depot) name to be checked.

        Returns:
            bool: True if the stop can be served and the given hub can
                subsequently be reached; False otherwise.
        """
        result = self._soc_after_freight_stop(a_name, n_beg, soc_beg, load_beg, r_name)
        if result is None:
            return False
        s_name, soc_s = result
        request = self.scenario.freight_request(r_name)
        load_after = load_beg + request.net_load_delta
        soc_h = soc_s - self.scenario.travel_soc_drop_agent(
            a_name, s_name, h_name, load_after
        )
        return soc_h >= self.scenario.agents[a_name].soc_min

    def _nearest_reachable_station(
        self, a_name: str, n_beg: str, soc_beg: float, load_native: float = 0.0
    ) -> str | None:
        """
        Return the nearest reachable station with an available copy.

        Args:
            a_name: Agent name.
            n_beg: Current node.
            soc_beg: Current SoC.
            load_native: Load carried during the trip to the station, in the
                agent's native load unit (passenger count for PassengerAgent, kg
                for FreightAgent). Defaults to 0 (e.g., a passenger agent that has
                just completed a delivery).

        Returns:
            str: Nearest reachable station (if any); None if there are no
                stations at all, or none are reachable within soc_min.
        """
        agent = self.scenario.agents[a_name]
        candidates = self._available_stations
        candidates.sort(key=lambda f: self.scenario.trip_dist[n_beg, f])
        for f in candidates:
            soc_drop = self.scenario.travel_soc_drop_agent(
                a_name, n_beg, f, load_native
            )
            if (soc_beg - soc_drop) >= agent.soc_min:
                return f
        return None

    def _delay_start_if_unused(self, a_name: str, r_name: str) -> bool:
        """
        If a_name's journey hasn't served any request yet: delay its departure
        from the depot to just-in-time for r_name's earliest service time
        (instead of leaving the max_drive_time_h clock ticking from t=0 while
        idle), and -- for "as_needed" start_load contexts (see
        ProblemContextConfig) -- dispatch it pre-loaded with exactly enough to
        make r_name's delivery component feasible.

        Args:
            a_name: Agent name.
            r_name: Request (or freight stop) about to be served.

        Returns:
            bool: True if the resulting route is feasible (or nothing needed to
                change); False if delaying the start made the route infeasible.
        """
        journey = self.agent_journeys[a_name]
        if not journey.is_unused:
            return True
        request = self.scenario.requests[r_name]
        if isinstance(request, PassengerRequest):
            stop_name = self.scenario.network.pickup_delivery_nodes(r_name)[0].name
            tw_early = request.tw_pickup_early
        else:
            stop_name = self.scenario.network.single_node(r_name).name
            tw_early = request.tw_early

        start = journey.node(0)
        travel_time = self.scenario.network.time(start.name, stop_name, a_name)
        new_t_dep = max(start.t_dep, tw_early - travel_time, 0.0)
        changed = new_t_dep > start.t_dep

        start_load_policy = PROBLEM_CONTEXT_CONFIG[
            self.scenario.spec.context
        ].start_load
        if start_load_policy == "as_needed" and isinstance(request, FreightRequest):
            agent = self.scenario.agents[a_name]
            initial_load = min(request.load_delivery, agent.max_load)
            if initial_load != start.load_dep:
                start.load_arr = initial_load
                start.load_dep = initial_load
                changed = True

        if not changed:
            return True
        start.t_dep = new_t_dep
        return journey._full_update(1)

    def _insert_request_before_hub(self, a_name: str, r_name: str) -> bool:
        """
        Insert a passenger request's pickup+delivery pair right before a_name's
        hub visit (delaying its departure first if it's currently unused). Rolls
        back to the pre-attempt route if the result is infeasible.

        Args:
            a_name: Agent name, the journey of this agent is manipulated.
            r_name: Passenger request name to insert.

        Returns:
            bool: True if the request was inserted feasibly; False otherwise (the
                journey is left unchanged).
        """
        journey = self.agent_journeys[a_name]
        if not isinstance(journey, PassengerJourney):
            raise JourneyFeasibilityError(f"{a_name} cannot serve {r_name}")
        snapshot = journey.nodes
        if not self._delay_start_if_unused(a_name, r_name):
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
            return False
        p_node, d_node = self.scenario.network.pickup_delivery_nodes(r_name)
        ok = journey._insert_request(
            RequestSolutionNode(
                name=p_node.name,
                type=NodeType.pickup,
                location=p_node.location,
                request_name=r_name,
            ),
            RequestSolutionNode(
                name=d_node.name,
                type=NodeType.delivery,
                location=d_node.location,
                request_name=r_name,
            ),
            -1,
            -1,
        )
        if not ok:
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
        return ok

    def _insert_freight_stop_before_hub(self, a_name: str, r_name: str) -> bool:
        """
        Insert a single freight stop right before a_name's hub visit (delaying
        its departure first if it's currently unused). Rolls back to the
        pre-attempt route if the result is infeasible.

        Args:
            a_name: Agent name, the journey of this agent is manipulated.
            r_name: Freight-stop request name to insert.

        Returns:
            bool: True if the stop was inserted feasibly; False otherwise (the
                journey is left unchanged).
        """
        journey = self.agent_journeys[a_name]
        if not isinstance(journey, FreightJourney):
            raise JourneyFeasibilityError(f"{a_name} cannot serve {r_name}")
        snapshot = journey.nodes
        if not self._delay_start_if_unused(a_name, r_name):
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
            return False
        s_node = self.scenario.network.single_node(r_name)
        ok = journey._insert_freight_stop(
            RequestSolutionNode(
                name=s_node.name,
                type=NodeType.freight,
                location=s_node.location,
                request_name=r_name,
            ),
            -1,
        )
        if not ok:
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
        return ok

    def _insert_station_before_hub(self, a_name: str) -> bool:
        """
        Attempt to insert a station before the hub (last node) in the agent journey.
        Rolls back to the pre-attempt route if the result is infeasible.

        Args:
            a_name: Agent name, the journey of this agent is manipulated.

        Returns:
            bool: True if station is inserted and SoC feasibility is restored; False
                if no available station copies are left, or if inserting the station
                does not restore SoC feasibility (the journey is left unchanged).
        """
        journey = self.agent_journeys[a_name]
        snapshot = journey.nodes
        last = journey.node(-2)  # last service (non-hub) node
        s_name = self._nearest_reachable_station(
            a_name, last.name, last.soc_dep, last.load_dep
        )
        if s_name is None:
            return False
        s_node = self.scenario.network.node(s_name)
        sol_node = StationSolutionNode(
            name=s_node.name,
            type=NodeType.station,
            location=s_node.location,
            cs_name=s_node.creator,
            soc_target=1.0,
        )
        if not journey._insert_station(sol_node, -1):
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
            return False
        self._station_usage[s_node.creator][0] += 1
        return True

    def _build_dummy_routes(self) -> None:
        """
        Reset and initialize all agent journeys with direct trips from their intial
        (starting) positions to the nearest hub. If a direct trip results in SoC
        infeasibility, a trip to the nearest available station in added in-between.

        Raises:
            SolutionGenerationError: If an agent cannot reach a CS or a hub from its
                initial position without experiencing SoC infeasibility.
        """
        # reset agent journeys and station usage
        self.agent_journeys = {}
        self._station_usage = {
            name: [1, self.scenario.nr_duplicates + 1]
            for name in self.scenario.stations
        }
        # loop on all agents
        start_load_policy = PROBLEM_CONTEXT_CONFIG[
            self.scenario.spec.context
        ].start_load
        for a_name, agent in self.scenario.agents.items():
            a_node = self.scenario.network.single_node(a_name)
            load_beg = agent.max_load if start_load_policy == "full" else 0.0
            start = InitialSolutionNode(
                name=a_node.name,
                type=NodeType.initial,
                location=a_node.location,
                t_arr=0.0,
                t_dep=0.0,
                load_arr=load_beg,
                load_dep=load_beg,
                soc_arr=agent.soc_beg,
                soc_dep=agent.soc_beg,
            )
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, [start]
            )
            # each agent is dispatched from, and returns to, its own home depot
            hub = self.scenario.network.single_node(agent.depot_name)
            soc_feasible = self.agent_journeys[a_name]._append(
                FinalSolutionNode(
                    name=hub.name, type=NodeType.final, location=hub.location
                )
            )  # append a hub visit and check SoC feasibility
            if not soc_feasible:
                soc_feasible = self._insert_station_before_hub(a_name)
                if not soc_feasible:
                    raise SolutionGenerationError(
                        f"agent {a_name!r} cannot reach any depot or charging station"
                    )

    def _effective_load_beg(self, a_name: str, r_name: str) -> float:
        """
        Return the load an agent effectively carries before visiting r_name, for
        precheck purposes: the same as its journey's current load_dep, except for
        an "as_needed" start_load context (see PROBLEM_CONTEXT_CONFIG) where the
        agent is still unused -- there, _delay_start_if_unused will dispatch it
        pre-loaded with exactly r_name's delivery amount once actually inserted,
        so the precheck must anticipate that instead of using the agent's
        (still-default, e.g., 0) current load_dep.
        """
        journey = self.agent_journeys[a_name]
        last = journey.node(-2)
        if not journey.is_unused:
            return last.load_dep
        policy = PROBLEM_CONTEXT_CONFIG[self.scenario.spec.context].start_load
        if policy != "as_needed":
            return last.load_dep
        request = self.scenario.freight_request(r_name)
        agent = self.scenario.agents[a_name]
        return min(request.load_delivery, agent.max_load)

    def build_feasible_solution(self) -> None:
        """
        Generate a constructive capacity- and SoC-feasible solution.

        Each journey is initialized with a direct (initial position-to-hub) connection.
        If the direct connection is SoC infeasible, one charging-station visit is
        inserted before the hub first. Afterwards, requests are inserted as follows:

        Requests are processed in ascending order of their earliest (pickup, or
        single-stop) time. For each request, compatible agents are ranked by their
        expected arrival time from the last (service) node of their current journey.
        Three tiers are tried in order, stopping at the first agent/tier that
        satisfies SoC feasibility:
          1. Some agent can serve the request and reach a (charging-station) CS
             copy directly afterwards.
          2. Some agent can first recharge at a CS copy, then serve the request
             and reach a CS copy again afterwards.
          3. Some agent can serve the request and reach its own hub (depot)
             directly afterwards -- tried whenever tiers 1-2 fail, not only when
             the scenario has no charging stations at all. This is what makes
             scenarios with zero (or exhausted) charging stations natively
             supported: a request is feasible for an agent if it can be served
             from a CS round-trip OR a hub round-trip.
        If no current agent can serve a request via either round-trips, the caller
        (InstanceMaker._build_candidate) grows the fleet by one agent and retries
        from scratch.

        For PassengerRequests (DARP), each request inserts a pickup+delivery node
        pair right before the journey's hub visit. For FreightRequests (VRPPD-family
        contexts), each request inserts a single delivery-then-pickup node right
        before the hub visit; the resulting per-agent load trajectory naturally
        trends toward "full"/"empty" for pure-backhaul/pure-delivery contexts, since
        stop generation is restricted accordingly (see PROBLEM_CONTEXT_CONFIG), but
        is not itself guaranteed/enforced as a hard end-of-route postcondition here.
        """
        self._build_dummy_routes()

        def _request_sort_key(r_name: str) -> float:
            """Earliest-service-time sort key, for either request kind."""
            request = self.scenario.requests[r_name]
            if isinstance(request, PassengerRequest):
                return request.tw_pickup_early
            return request.tw_early

        def _expected_arrival_at_pickup(a_name: str, r_name: str) -> float:
            """Return departure time at the journey end plus travel time to
            pickup -- a candidate-ranking heuristic only (which agent to try
            first), not a feasibility determination, so the nominal
            (agent-independent) trip_time approximation is fine here even for
            an agent with its own driving-cycle override: the actual
            feasibility check (via can_do_then_reach_cs/_hub below) already
            goes through the agent-aware travel_soc_drop_agent/travel_arc, so
            a ranking imprecision here cannot produce a wrong result, only a
            possibly-suboptimal try-order."""
            last = self.agent_journeys[a_name].node(-2)  # last service (non-hub) node
            p_name = self.scenario.network.pickup_delivery_nodes(r_name)[0].name
            return last.t_dep + self.scenario.trip_time[(last.name, p_name)]

        def _expected_arrival_at_freight_stop(a_name: str, r_name: str) -> float:
            """Return departure time at the journey end plus travel time to
            stop -- same nominal-approximation reasoning as
            _expected_arrival_at_pickup above."""
            last = self.agent_journeys[a_name].node(-2)  # last service (non-hub) node
            s_name = self.scenario.network.single_node(r_name).name
            return last.t_dep + self.scenario.trip_time[(last.name, s_name)]

        r_unassigned = sorted(
            self.scenario.requests,
            key=_request_sort_key,
            reverse=True,
        )  # reverse sort to pop(-1) for faster execution
        while r_unassigned:
            r_name = r_unassigned[-1]
            request = self.scenario.requests[r_name]
            is_passenger = isinstance(request, PassengerRequest)
            if is_passenger:
                compatible_agents = [
                    a_name
                    for a_name in self.scenario.agents
                    if self.scenario.agents[a_name].can_carry(request.peak_load)
                ]
                expected_arrival = _expected_arrival_at_pickup
                insert_before_hub = self._insert_request_before_hub

                def can_do_then_reach_cs(a_name: str, r_name: str = r_name) -> bool:
                    last = self.agent_journeys[a_name].node(-2)
                    return self._can_do_request_then_reach_cs(
                        a_name, last.name, last.soc_dep, r_name
                    )

                def can_do_then_reach_hub(
                    a_name: str, h_name: str, r_name: str = r_name
                ) -> bool:
                    last = self.agent_journeys[a_name].node(-2)
                    return self._can_do_request_then_reach_hub(
                        a_name, last.name, last.soc_dep, r_name, h_name
                    )

            else:
                compatible_agents = [
                    a_name
                    for a_name in self.scenario.agents
                    if self.scenario.agents[a_name].can_carry(request.peak_load)
                ]
                expected_arrival = _expected_arrival_at_freight_stop
                insert_before_hub = self._insert_freight_stop_before_hub

                def can_do_then_reach_cs(a_name: str, r_name: str = r_name) -> bool:
                    last = self.agent_journeys[a_name].node(-2)
                    load_beg = self._effective_load_beg(a_name, r_name)
                    return self._can_do_freight_stop_then_reach_cs(
                        a_name, last.name, last.soc_dep, load_beg, r_name
                    )

                def can_do_then_reach_hub(
                    a_name: str, h_name: str, r_name: str = r_name
                ) -> bool:
                    last = self.agent_journeys[a_name].node(-2)
                    load_beg = self._effective_load_beg(a_name, r_name)
                    return self._can_do_freight_stop_then_reach_hub(
                        a_name, last.name, last.soc_dep, load_beg, r_name, h_name
                    )

            compatible_agents.sort(key=lambda a_name: expected_arrival(a_name, r_name))
            if not compatible_agents:
                raise SolutionGenerationError(
                    f"no compatible agents exist for request {r_name!r}"
                )

            r_served = False
            # tier 1: serve then reach a CS directly
            for a_name in compatible_agents:
                if not self._available_stations:
                    break
                if can_do_then_reach_cs(a_name) and insert_before_hub(a_name, r_name):
                    r_served = True
                    break
            # tier 2: recharge at a CS first, then serve and reach a CS again
            if not r_served and self._available_stations:
                for a_name in compatible_agents:
                    snapshot = self.agent_journeys[a_name].nodes
                    usage = copy.deepcopy(self._station_usage)
                    if not self._insert_station_before_hub(a_name):
                        continue
                    if can_do_then_reach_cs(a_name) and insert_before_hub(
                        a_name, r_name
                    ):
                        r_served = True
                        break
                    # recharging did not help: drop the visit, free its CS copy
                    self.agent_journeys[a_name] = BaseJourney.new(
                        self.scenario, a_name, snapshot
                    )
                    self._station_usage = usage
            # tier 3: no CS round-trip available (none left, or none exist at
            # all) -- fall back to reaching the agent's own hub directly.
            if not r_served:
                for a_name in compatible_agents:
                    h_name = self.agent_journeys[a_name].node(-1).name
                    if can_do_then_reach_hub(a_name, h_name) and insert_before_hub(
                        a_name, r_name
                    ):
                        r_served = True
                        break
            if not r_served:
                raise SolutionGenerationError(
                    f"no compatible agent can feasibly serve request {r_name!r}"
                )
            r_unassigned.pop(-1)

        objective, _, _ = self.scenario.evaluate_objective(self.agent_journeys)
        self.solution_info = SolutionInfo(status=SolutionStatus.FEASIBLE)
        self.solution_info.objective = objective

    def validate_solution_feasibility(self, tol: float = 1.0e-6) -> None:
        """
        Validate route continuity, loads, capacity, SoC, and served requests.

        Args:
            tol: Optional. Tolerance for floating-point comparisons. Default is 1e-6.

        Raises:
            SolutionFeasibilityError: If the solution is infeasible.
        """
        served: list[str] = []
        for a_name, journey in self.agent_journeys.items():
            if a_name not in self.scenario.agents:
                raise SolutionFeasibilityError(f"unknown agent {a_name}")
            agent = self.scenario.agents[a_name]
            visited_nodes = journey.nodes
            load_curr = visited_nodes[0].load_arr if visited_nodes else 0.0
            for idx, node in enumerate(visited_nodes):
                if node.load_arr != load_curr:
                    raise SolutionFeasibilityError(
                        f"arrival load mismatch for {a_name} at {node.name}"
                    )
                if not agent.can_carry(node.load_arr):
                    raise SolutionFeasibilityError(
                        f"arrival load exceeds capacity for {a_name} at {node.name}"
                    )
                if not agent.can_carry(node.load_dep):
                    raise SolutionFeasibilityError(
                        f"departure load exceeds capacity for {a_name} at {node.name}"
                    )
                if isinstance(node, RequestSolutionNode):
                    request = self.scenario.requests[node.request_name]
                    if isinstance(request, PassengerRequest):
                        load_factor = 1.0 if node.type == NodeType.pickup else -1.0
                        load_delta = load_factor * request.load_psg
                    else:
                        load_delta = request.net_load_delta
                        if node.load_arr + tol < request.load_delivery:
                            raise SolutionFeasibilityError(
                                f"{a_name} delivers more than it carries at "
                                f"{node.name} (freight delivery-before-pickup "
                                "order violated)"
                            )
                    if node.load_dep != (node.load_arr + load_delta):
                        raise SolutionFeasibilityError(
                            f"load transition mismatch for {a_name} at {node.name}"
                        )
                else:
                    if node.load_dep != node.load_arr:
                        raise SolutionFeasibilityError(
                            f"load transition mismatch for {a_name} at {node.name}"
                        )
                if min(node.soc_arr, node.soc_dep) < agent.soc_min - tol:
                    raise SolutionFeasibilityError(
                        f"SoC below minimum for {a_name} at {node.name}"
                    )
                if isinstance(node, StationSolutionNode):
                    station = self.scenario.stations[node.cs_name]
                    soc_exp = station.replenish_value(node.soc_arr, node.charge_time)
                    if abs(node.soc_dep - soc_exp) > tol:
                        raise SolutionFeasibilityError(
                            f"charging value mismatch for {a_name} at {node.name}"
                        )
                elif abs(node.soc_dep - node.soc_arr) > tol:
                    raise SolutionFeasibilityError(
                        f"unexpected SoC change for {a_name} at {node.name}"
                    )
                if idx > 0:
                    n_prev = visited_nodes[idx - 1]
                    t_exp, soc_exp = self.scenario.travel_arc(
                        a_name,
                        n_prev.name,
                        node.name,
                        n_prev.t_dep,
                        n_prev.soc_dep,
                        n_prev.load_dep,
                    )
                    if abs(node.t_arr - t_exp) > tol:
                        raise SolutionFeasibilityError(
                            f"arrival time mismatch for {a_name} at {node.name}"
                        )
                    if abs(node.soc_arr - soc_exp) > tol:
                        raise SolutionFeasibilityError(
                            f"arrival SoC mismatch for {a_name} at {node.name}"
                        )  # disable for MILP if necessary
                load_curr = node.load_dep
            if visited_nodes:
                elapsed_min = visited_nodes[-1].t_arr - visited_nodes[0].t_dep
                if elapsed_min > (agent.max_drive_time_h * 60.0) + tol:
                    raise SolutionFeasibilityError(
                        f"{a_name} exceeds its max_drive_time_h"
                    )
            served.extend(journey.assigned_requests)
        if sorted(served) != sorted(self.scenario.requests):
            raise SolutionFeasibilityError(
                "solution does not serve every request exactly once"
            )

    def _agent_soc_load_series(
        self,
    ) -> tuple[dict[str, dict[str, list[float]]], float, float]:
        """
        Build, per agent, the (time, SoC) and (time, load) step series shared by
        plot_soc and plot_load, so the node-by-node walk over each route is done once.

        Returns:
            tuple: (series keyed by agent name, max time seen (min), max load seen).
        """
        series: dict[str, dict[str, list[float]]] = {}
        t_max = 0.0
        max_load = 1.0
        for a_name, agent_sol in self.agent_journeys.items():
            if not agent_sol.nodes:
                continue
            t_soc: list[float] = []
            soc: list[float] = []
            t_load: list[float] = []
            load: list[float] = []
            for node in agent_sol.nodes:
                t_soc.extend([node.t_arr, node.t_dep])
                soc.extend([node.soc_arr, node.soc_dep])
                if node.type == NodeType.pickup:
                    t_load.extend([node.t_arr, node.t_dep, node.t_dep])
                    load.extend([node.load_arr, node.load_arr, node.load_dep])
                elif node.type == NodeType.delivery:
                    t_load.extend([node.t_arr, node.t_arr, node.t_dep])
                    load.extend([node.load_arr, node.load_dep, node.load_dep])
                elif isinstance(node, RequestSolutionNode):  # freight stop
                    # this natively covers all p/d/d-p/m cases, but is a bit verbose
                    request = self.scenario.freight_request(node.request_name)
                    t_mid = node.t_arr + request.service_time_delivery
                    load_mid = node.load_arr - request.load_delivery
                    t_load.extend([node.t_arr, t_mid, t_mid, node.t_dep, node.t_dep])
                    load.extend(
                        [
                            node.load_arr,
                            node.load_arr,
                            load_mid,
                            load_mid,
                            node.load_dep,
                        ]
                    )
                else:
                    t_load.extend([node.t_arr, node.t_dep])
                    load.extend([node.load_arr, node.load_dep])
                t_max = max(t_max, node.t_dep)
                max_load = max(max_load, node.load_arr, node.load_dep)
            series[a_name] = {
                "t_soc": t_soc,
                "soc": soc,
                "t_load": t_load,
                "load": load,
            }
        # small offsets to improve visibility
        t_max *= 1.02
        max_load *= 1.02
        return dict(sorted(series.items())), t_max, max_load

    def plot_routes(
        self, legend: bool = False, show: bool = True, outfile: str = ""
    ) -> None:
        """
        Plot the network nodes with agent routes as arrows designating their routes.
        Dispatches to the netwokr method.

        Args:
            legend: Optional. Whether to create a legend for the plot. Default is False.
            show: Optional. Whether to show the plot. Default is True.
            outfile: File name to save plot figure. File is not created if empty.
        """
        agent_routes = dict(
            sorted(
                {a: journey.route for a, journey in self.agent_journeys.items()}.items()
            )
        )
        self.scenario.network.plot_route(
            agent_routes,
            title=f"Routes: {self.scenario.spec.name}",
            legend=legend,
            show=show,
            outfile=outfile,
        )

    def plot_timing(
        self,
        default_id: int = 0,
        legend: bool = False,
        show: bool = True,
        outfile: str = "",
    ) -> None:
        """
        Plot a timing diagram: each request's pickup/delivery time windows as
        horizontal bars, overlaid with each agent's actual visit times as a
        connected line through the requests (and depots/stations) it visits.

        Args:
            default_id: Y-value used for non-location nodes (agent start, station, hub).
            legend: Optional. Whether to create a legend for the plot. Default is False.
            show: Optional. Whether to show the plot. Default is True.
            outfile: File name to save plot figure. File is not created if empty.
        """
        plt.rc("text", usetex=False)
        font = {"family": "serif", "size": 24}
        plt.rc("font", **font)
        fig, ax = plt.subplots()
        fig.set_size_inches(18.5, 10.5, forward=True)
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Request ID")
        ax.grid(True, alpha=0.5)
        ax.set_title(f"Timing: {self.scenario.spec.name}", pad=12)

        # colors and markers
        p_color, p_marker = "tab:blue", "s"  # pickup
        d_color, d_marker = "tab:purple", "s"  # delivery
        f_color, f_marker = "tab:green", "D"  # freight (single) stop
        darp_like = False
        for i, r in enumerate(self.scenario.requests.values(), start=1):
            if isinstance(r, PassengerRequest):
                darp_like = True
                ax.plot(
                    [r.tw_pickup_early, r.tw_pickup_late],
                    [i, i],
                    color=p_color,
                    marker=p_marker,
                    markersize=14,
                    linewidth=4,
                )
                ax.plot(
                    [r.tw_delivery_early, r.tw_delivery_late],
                    [i, i],
                    color=d_color,
                    marker=d_marker,
                    markersize=14,
                    linewidth=4,
                )
            else:
                ax.plot(
                    [r.tw_early, r.tw_late],
                    [i, i],
                    color=f_color,
                    marker=f_marker,
                    markersize=14,
                    linewidth=4,
                )

        a_colors = self.scenario.network._agent_colors()
        a_marker = "o"
        t_max = 0.0
        for a_idx, (a_name, a_sol) in enumerate(
            dict(sorted(self.agent_journeys.items())).items()
        ):
            pts_t, pts_y = [], []
            for node in a_sol.nodes:
                req_id = (
                    NodeName.index(node.name)
                    if node.type
                    in (NodeType.pickup, NodeType.delivery, NodeType.freight)
                    else default_id
                )
                pts_t.extend([node.t_arr, node.t_dep])
                pts_y.extend([req_id, req_id])
                t_max = max(t_max, node.t_dep)
            if pts_t:
                ax.plot(
                    pts_t,
                    pts_y,
                    color=a_colors[a_idx % len(a_colors)],
                    marker=a_marker,
                    markersize=8,
                    linewidth=2,
                    label=a_name,
                )

        ax.set_ylim(-0.5, len(self.scenario.requests) + 0.5)
        ax.set_yticks(range(len(self.scenario.requests) + 1))
        tw_max = max(
            (r.tw_delivery_late if isinstance(r, PassengerRequest) else r.tw_late)
            for r in self.scenario.requests.values()
        )
        t_max = 1.05 * max(tw_max, t_max)
        tick = max(10, int(round(t_max / 50) * 5))
        ax.set_xlim(0, t_max)
        ax.set_xticks(np.arange(0, t_max, tick))

        if legend:
            handles: list[Artist]
            if darp_like:
                handles = [
                    Line2D(
                        [0],
                        [0],
                        color=p_color,
                        marker=p_marker,
                        linewidth=3,
                        label="Pickup TW",
                    ),
                    Line2D(
                        [0],
                        [0],
                        color=d_color,
                        marker=d_marker,
                        linewidth=3,
                        label="Delivery TW",
                    ),
                ]
                labels = ["Pickup TW", "Delivery TW"]
            else:
                handles = [
                    Line2D(
                        [0],
                        [0],
                        color=f_color,
                        marker=f_marker,
                        linewidth=3,
                        label="Freight-stop TW",
                    ),
                ]
                labels = ["Freight-stop TW"]
            a_handles, a_labels = ax.get_legend_handles_labels()
            handles += a_handles
            labels += a_labels
            ax.legend(
                handles,
                labels,
                loc="best",
                framealpha=0.7,
                edgecolor="k",
                facecolor="w",
            )

        if outfile:
            plt.savefig(outfile, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        plt.close()

    def plot_soc(
        self, legend: bool = False, show: bool = True, outfile: str = ""
    ) -> None:
        """
        Plot SoC for all agents over time, along with the minimum allowed SoC.

        Args:
            legend: Optional. Whether to create a legend for the plot. Default is False.
            show: Optional. Whether to show the plot. Default is True.
            outfile: File name to save plot figure. File is not created if empty.
        """
        series, t_max, _ = self._agent_soc_load_series()
        a_colors = self.scenario.network._agent_colors()

        # prepare figure and axis
        plt.rc("text", usetex=False)
        font = {"family": "serif", "size": 24}
        plt.rc("font", **font)
        fig, ax = plt.subplots()
        fig.set_size_inches(18.5, 10.5, forward=True)
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("SoC (%)")
        ax.grid(True, axis="x", alpha=0.5)
        ax.set_title(f"SoC: {self.scenario.spec.name}", pad=12)
        ax.set_xlim(0, max(1.0, t_max))
        ax.set_ylim(0.0, 1.01)
        soc_min_values = sorted({a.soc_min for a in self.scenario.agents.values()})
        ax.set_yticks(sorted({0.0, *soc_min_values, 0.5, 0.75, 1.0}))

        handles: list[Artist] = []
        labels: list[str] = []
        # soc data
        for a_idx, (a_name, a_sol) in enumerate(series.items()):
            (h,) = ax.plot(
                a_sol["t_soc"],
                a_sol["soc"],
                color=a_colors[a_idx % len(a_colors)],
                marker="o",
                markersize=6,
                linewidth=2,
                label=f"{a_name}",
            )
            handles.append(h)
            labels.append(a_name)
        for i, soc_min in enumerate(soc_min_values):
            min_line = ax.axhline(
                soc_min,
                c="k",
                alpha=0.7,
                ls="--",
                lw=3,
                label="min SoC" if i == 0 else None,
            )
        handles.append(min_line)
        labels.append("min SoC" if len(soc_min_values) == 1 else "min SoC (per agent)")

        if legend:
            ax.legend(
                handles,
                labels,
                loc="best",
                framealpha=0.7,
                edgecolor="k",
                facecolor="w",
            )

        if outfile:
            plt.savefig(outfile, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        plt.close()

    def plot_load(
        self, legend: bool = False, show: bool = True, outfile: str = ""
    ) -> None:
        """
        Plot passenger and equipment loads for all agents over time.

        Args:
            legend: Optional. Whether to create a legend for the plot. Default is False.
            show: Optional. Whether to show the plot. Default is True.
            outfile: File name to save plot figure. File is not created if empty.
        """
        series, t_max, max_load = self._agent_soc_load_series()
        a_colors = self.scenario.network._agent_colors()
        load_unit = next(iter(self.scenario.agents.values())).LOAD_UNIT_LABEL

        # prepare figure and axis
        plt.rc("text", usetex=False)
        font = {"family": "serif", "size": 24}
        plt.rc("font", **font)
        fig, ax = plt.subplots()
        fig.set_size_inches(18.5, 10.5, forward=True)
        ax.set_xlabel("Time (min)")
        ax.set_ylabel(f"Load ({load_unit})")
        ax.grid(True, axis="x", alpha=0.5)
        ax.set_title(f"Load: {self.scenario.spec.name}", pad=12)
        ax.set_xlim(0, max(1.0, t_max))
        ax.set_ylim(-0.1, max_load)
        nr_ticks = min(int(max_load) + 1, 10)
        ax.set_yticks(np.linspace(0, int(max_load), nr_ticks))

        handles: list[Artist] = []
        labels: list[str] = []
        # load data
        for a_idx, (a_name, a_sol) in enumerate(series.items()):
            (h,) = ax.plot(
                a_sol["t_load"],
                a_sol["load"],
                color=a_colors[a_idx % len(a_colors)],
                marker="o",
                markersize=6,
                linewidth=2,
                label=f"{a_name}",
            )
            handles.append(h)
            labels.append(a_name)

        if legend:
            ax.legend(
                handles,
                labels,
                loc="best",
                framealpha=0.7,
                edgecolor="k",
                facecolor="w",
            )

        if outfile:
            plt.savefig(outfile, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        plt.close()


@dataclass
class ProblemInstance:
    """
    Container binding a ProblemScenario and a ProblemSolution.

    Attributes:
        scenario: The problem scenario.
        make_solution_in: Optional. True to make a feasible solution for the given
            scenario using the constructive heuristic; False otherwise. Default is True.
        solution_in: Optional. Solution to the problem scenario, used for import/export
            to JSON files.
        solution: Non-Init variable, is empty if make_solution is False and solution_in
            is not given.
    """

    scenario: ProblemScenario
    make_solution_in: InitVar[bool] = True
    solution_in: InitVar[ProblemSolution | None] = None
    solution: ProblemSolution = field(init=False)

    def __post_init__(
        self, make_solution_in: bool, solution_in: ProblemSolution | None
    ) -> None:
        """
        Prepare internal solution based on the given data.

        Args:
            make_solution_in: Optional. True to make a feasible solution for the given
                scenario using the constructive heuristic; False otherwise.
            solution_in: Optional. Solution to the problem scenario, used for data
                import/export to JSON files.
        """
        self.solution = ProblemSolution(scenario=self.scenario)
        if solution_in is None:
            if make_solution_in:
                self.solution.build_feasible_solution()
            return
        self.update_solution(solution_in)

    def update_solution(self, solution_in: ProblemSolution) -> None:
        """
        Update instance solution, if the scenario of the given solution is compatible.

        Args:
            solution_in: Problem solution, must be compatible with current instance
                scenario. Raises an error otherwise.
        """
        if self.scenario.spec.name != solution_in.scenario.spec.name:
            raise InstanceCompatibilityError(
                f"Incompatible scenario {self.scenario.spec.name}\n and solution {solution_in.scenario.spec.name} names."
            )
        self.solution.scenario = self.scenario
        self.solution.solution_info = copy.deepcopy(solution_in.solution_info)
        self.solution.agent_journeys = copy.deepcopy(solution_in.agent_journeys)

    def plot(self, outdir: str | Path, legend: bool | None = None) -> dict[str, str]:
        """
        Plot the scenario network and solution diagnostics.

        Args:
            outdir: Path of the output directory.
            legend: Optional. True to create a figure legend; False otherwise. Defaults
                to True for small scenario sizes (XS-L), False for (XL, XXL).

        Returns:
            Dict of generated plot files.
        """
        if legend is None:
            legend = True
            if self.scenario.spec.size in (ScenarioSize.XL, ScenarioSize.XXL):
                legend = False
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        base = outdir / self.scenario.spec.name

        network_path = str(base) + "_network.png"
        routes_path = str(base) + "_routes.png"
        timing_path = str(base) + "_timing.png"
        soc_path = str(base) + "_soc.png"
        load_path = str(base) + "_loads.png"

        self.scenario.plot_network(
            legend=legend,
            show=False,
            outfile=network_path,
        )
        self.solution.plot_routes(legend=legend, show=False, outfile=routes_path)
        self.solution.plot_timing(legend=legend, show=False, outfile=timing_path)
        self.solution.plot_soc(legend=legend, show=False, outfile=soc_path)
        self.solution.plot_load(legend=legend, show=False, outfile=load_path)

        return {
            "network_plot": network_path,
            "routes_plot": routes_path,
            "timing_plot": timing_path,
            "soc_plot": soc_path,
            "load_plot": load_path,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> ProblemInstance:
        """
        Reconstruct and validate a ProblemInstance from serialized dictionaries.

        Args:
            data: Serialized instance dict (from to_dict()).
            agent_registry: Optional extra agent_type -> class registry (e.g.
                an InstanceMaker's own registrations) for resolving custom
                agent classes; see ProblemScenario.from_dict.
            station_registry: Optional extra station_type -> class registry,
                analogous to agent_registry.
        """
        scenario = ProblemScenario.from_dict(
            data["scenario"], agent_registry, station_registry
        )
        solution = ProblemSolution.from_dict(
            data.get("solution", {}), scenario=scenario
        )
        instance = cls(scenario=scenario, solution_in=solution)
        if instance.solution.agent_journeys:
            instance.solution.validate_solution_feasibility()
        return instance

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable instance representation."""
        return {
            "scenario": self.scenario.to_dict(),
            "solution": self.solution.to_dict(),
        }

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> ProblemInstance:
        """
        Load the problem instance from a JSON file. Resolves built-in agent/
        station classes (PassengerAgent, FreightAgent, ChargingStation,
        BatterySwapStation, RefuelStation) automatically; pass
        agent_registry/station_registry (e.g., an InstanceMaker's own
        registrations) if the file contains custom classes -- or use
        InstanceMaker.load_instance_from_json(path) instead, which does this
        for you using that maker's own registries.

        Args:
            path: File path for importing.
            agent_registry: Optional extra agent_type -> class registry.
            station_registry: Optional extra station_type -> class registry.
        """
        with open(path, "r", encoding="utf-8") as file:
            return cls.from_dict(json.load(file), agent_registry, station_registry)

    def to_json(self, path: str | Path) -> str:
        """Export the problem instance to a JSON file and return the file path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
        return str(path)
