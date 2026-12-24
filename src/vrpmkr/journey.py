"""
Agent journeys: the visited nodes of one agent, and the propagation of time, load, and
SoC along its route.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, asdict, dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from .core import AgentKind, FreightRequest
from .network import NetworkNode, NodeType
from .spec import PROBLEM_CONTEXT_CONFIG

if TYPE_CHECKING:
    from .scenario import ProblemScenario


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
        t_wtg: Waiting time between arrival and the start of service: until the time
            window opens, or longer if a passenger is picked up later on purpose, to
            keep within the maximum ride time.
        t_dly: Delay time due to late arrival (service starts after tw_late).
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
        _feasible: Result of the last route propagation.
    Properties:
        is_feasible: True if capacity, SoC, and all limits hold along the route.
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
    _feasible: bool = field(init=False, default=True)

    @property
    def is_feasible(self) -> bool:
        """
        True if capacity, SoC, and all limits (shift, depot, cost, delay, ride time) hold
        along the route, as of its last change. A journey created from given nodes
        (e.g., loaded from a file) counts as feasible until it is changed. A complete
        solution is checked by validation.validate_solution.
        """
        return self._feasible

    @property
    def is_unused(self) -> bool:
        """Helper to identify unused agents (not serving any requests)."""
        return len(self._requests) == 0

    @property
    def is_valid(self) -> bool:
        """
        Check the basic route validity: Starting at an initial agent node, ending at
        a final node, and having no consecutive station visits (unless the scenario
        allows them, see ScenarioLimits).

        Returns:
            bool: True if route is valid; False otherwise.
        """
        if not isinstance(self.node(0), InitialSolutionNode):
            return False
        if not isinstance(self.node(-1), FinalSolutionNode):
            return False
        if self._scenario.limits.allows_consecutive_stations:
            return True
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

    @classmethod
    def from_route(
        cls,
        scenario: ProblemScenario,
        agent_name: str,
        visits: Sequence[str],
        *,
        t_dep: float | None = None,
        load: float | None = None,
        soc_targets: Mapping[str, float] | None = None,
    ) -> BaseJourney:
        """
        Build a journey from the node names that an agent visits, in order. Times, loads,
        and SoC are computed. The result can be infeasible; see is_feasible.

        Args:
            scenario: The problem scenario.
            agent_name: The agent name.
            visits: Names of the visited network nodes, without the agent's start and
                its depot, which are added.
            t_dep: Optional. Departure time (min) from the start. Defaults to just in
                time for the first request.
            load: Optional. Load when leaving the start. Defaults to the start_load of
                the problem context (see ProblemContextConfig); for "as_needed", to
                the smallest load that covers every delivery on the route.
            soc_targets: Optional. Desired SoC on departure per visited station node.
                Defaults to a full charge.

        Raises:
            JourneyFeasibilityError: If the visits are malformed: a repeated node, an
                agent or depot node, or a passenger request that is not picked up and
                then delivered.
        """
        network = scenario.network
        nodes = [network.node(name) for name in visits]
        cls._check_visits(nodes)
        agent = scenario.agents[agent_name]
        if load is None:
            load = cls._default_start_load(scenario, agent_name, nodes)
        a_node = network.single_node(agent_name)
        hub = network.single_node(agent.depot_name)
        targets = soc_targets or {}
        start = InitialSolutionNode(
            name=a_node.name,
            type=NodeType.initial,
            location=a_node.location,
            t_dep=t_dep or 0.0,
            load_arr=load,
            load_dep=load,
            soc_arr=agent.soc_beg,
            soc_dep=agent.soc_beg,
        )
        final = FinalSolutionNode(
            name=hub.name, type=NodeType.final, location=hub.location
        )
        middle: list[SolutionNode] = [
            StationSolutionNode(
                name=n.name,
                type=n.type,
                location=n.location,
                cs_name=n.creator,
                soc_target=targets.get(n.name, 1.0),
            )
            if n.type == NodeType.station
            else RequestSolutionNode(
                name=n.name, type=n.type, location=n.location, request_name=n.creator
            )
            for n in nodes
        ]
        journey = cls.new(scenario, agent_name, [start, *middle, final])
        feasible = journey._full_update(1)
        if t_dep is None:
            feasible = journey._depart_just_in_time()
        journey._feasible = (
            feasible
            and journey.is_valid
            and agent.can_carry(load)
            and all(
                agent.can_use_station(scenario.stations[n.creator])
                for n in nodes
                if n.type == NodeType.station
            )
        )
        return journey

    @staticmethod
    def _check_visits(nodes: Sequence[NetworkNode]) -> None:
        """Raise JourneyFeasibilityError if from_route cannot use the visits."""
        position = {n.name: i for i, n in enumerate(nodes)}
        if len(position) != len(nodes):
            raise JourneyFeasibilityError("a node is visited more than once")
        pickups: dict[str, int] = {}
        deliveries: dict[str, int] = {}
        for i, n in enumerate(nodes):
            if n.type in (NodeType.initial, NodeType.final):
                raise JourneyFeasibilityError(f"{n.name} is not a request or station")
            if n.type == NodeType.pickup:
                pickups[n.creator] = i
            elif n.type == NodeType.delivery:
                deliveries[n.creator] = i
        for r_name in pickups.keys() | deliveries.keys():
            if pickups.get(r_name, len(nodes)) > deliveries.get(r_name, -1):
                raise JourneyFeasibilityError(
                    f"{r_name} must be picked up and then delivered"
                )

    @staticmethod
    def _default_start_load(
        scenario: ProblemScenario, agent_name: str, nodes: Sequence[NetworkNode]
    ) -> float:
        """Return the start load that the problem context asks for (see from_route)."""
        policy = PROBLEM_CONTEXT_CONFIG[scenario.spec.context].start_load
        if policy == "empty":
            return 0.0
        max_load = scenario.agents[agent_name].max_load
        if policy == "full":
            return max_load
        needed = on_board = 0.0
        for n in nodes:
            request = scenario.requests.get(n.creator)
            if isinstance(request, FreightRequest):
                needed = max(needed, request.load_delivery - on_board)
                on_board += request.net_load_delta
        return min(needed, max_load)

    def copy(self) -> BaseJourney:
        """Return an independent copy that shares the scenario."""
        journey = self.new(self._scenario, self._agent_name, self._nodes)
        journey._feasible = self._feasible
        return journey

    def insert_request(
        self, r_name: str, idx: int, delivery_idx: int | None = None
    ) -> bool:
        """
        Insert a request before the given position in route, if the result is feasible.
        The departure time and start load are chosen again, as in from_route.

        Args:
            r_name: Name of the request.
            idx: Position in route, from 1 (first visit) to -1 (last, before the depot).
            delivery_idx: Optional. For a passenger request, the position before which
                it is delivered, also counted in the current route. Defaults to idx:
                directly after the pickup.

        Returns:
            bool: True if the request was inserted; False if the result would be
                infeasible (the journey is left unchanged).
        """
        if r_name in self._requests:
            raise JourneyFeasibilityError(f"{r_name} is already served")
        visits = self.route[1:-1]
        i = self._visit_position(idx)
        if isinstance(self._scenario.requests[r_name], FreightRequest):
            visits.insert(i, self._scenario.network.single_node(r_name).name)
        else:
            pickup, delivery = self._scenario.network.pickup_delivery_nodes(r_name)
            j = i if delivery_idx is None else self._visit_position(delivery_idx)
            if j < i:
                raise JourneyFeasibilityError(f"{r_name} is delivered before pickup")
            visits.insert(j, delivery.name)
            visits.insert(i, pickup.name)
        return self._replace_visits(visits)

    def insert_station(self, name: str, idx: int, soc_target: float = 1.0) -> bool:
        """
        Insert a station visit before the given position in route, if the result is
        feasible. The departure time and start load are chosen again, as in from_route.

        Args:
            name: Name of the station node, i.e., of one copy (see
                Network.station_copies).
            idx: Position in route, from 1 (first visit) to -1 (last, before the depot).
            soc_target: Optional. Desired SoC on departure. Defaults to a full charge.

        Returns:
            bool: True if the visit was inserted; False if the result would be
                infeasible (the journey is left unchanged).
        """
        if self._scenario.network.node(name).type != NodeType.station:
            raise JourneyFeasibilityError(f"{name} is not a station")
        visits = self.route[1:-1]
        visits.insert(self._visit_position(idx), name)
        return self._replace_visits(visits, {name: soc_target})

    def remove_request(self, r_name: str) -> bool:
        """
        Remove a request, if the result is feasible. The departure time and start load
        are chosen again, as in from_route.

        Args:
            r_name: Name of the request.

        Returns:
            bool: True if the request was removed; False if the result would be
                infeasible (the journey is left unchanged).
        """
        if r_name not in self._requests:
            raise JourneyFeasibilityError(f"{r_name} is not served")
        removed = self._requests[r_name]
        return self._replace_visits([n for n in self.route[1:-1] if n not in removed])

    def remove_station(self, name: str) -> bool:
        """
        Remove a station visit, if the result is feasible. The departure time and start
        load are chosen again, as in from_route.

        Args:
            name: Name of the station node, as in visited_stations.

        Returns:
            bool: True if the visit was removed; False if the result would be infeasible
                (the journey is left unchanged).
        """
        if name not in self._stations:
            raise JourneyFeasibilityError(f"{name} is not visited")
        return self._replace_visits([n for n in self.route[1:-1] if n != name])

    def _visit_position(self, idx: int) -> int:
        """Return the position among the visits (without the start) of a route index."""
        position = self._fix_idx(idx) - 1
        if not 0 <= position <= len(self._nodes) - 2:
            raise IndexError(
                f"route index {idx} is not between the start and the depot"
            )
        return position

    def _replace_visits(
        self, visits: list[str], soc_targets: Mapping[str, float] | None = None
    ) -> bool:
        """Switch to the given visits if feasible; keep other stations' SoC targets."""
        targets = {
            n.name: n.soc_target
            for n in self._nodes
            if isinstance(n, StationSolutionNode)
        }
        targets |= soc_targets or {}
        new = self.from_route(
            self._scenario, self._agent_name, visits, soc_targets=targets
        )
        if not new.is_feasible:
            return False
        self._nodes, self._requests = new._nodes, new._requests
        self._stations, self._feasible = new._stations, new._feasible
        return True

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
        feasibility of unmodified nodes. Also check the feasibility of modified nodes.

        If a passenger would be on board for too long because of waiting on the way, the
        pickup is postponed, and the route is propagated again from there.

        Args:
            i_beg: Index of the first modified node in journey.
            tol: Tolerance for feasibility checks.

        Returns:
            bool: True if route is feasible after propagation; False otherwise.
        """
        if i_beg == 0:
            raise JourneyFeasibilityError("initial node cannot be modified.")
        pickup_starts: dict[
            str, float
        ] = {}  # postponed starts of service, by node name
        while True:
            feasible, postponed = self._propagate(i_beg, pickup_starts, tol)
            if postponed is None:
                return feasible
            i_pickup, start = postponed
            pickup_starts[self._nodes[i_pickup].name] = start
            i_beg = min(i_beg, i_pickup)  # keep checking all modified nodes

    def _postponed_pickup(self, idx: int, tol: float) -> tuple[bool, float | None]:
        """
        Check the ride time of the passenger who is delivered at the given node.

        Args:
            idx: Route index of a (propagated) delivery node.
            tol: Tolerance for feasibility checks.

        Returns:
            bool: True if the ride time is, or can be made, short enough.
            float: The later start of service at the pickup that achieves this; None if
                the pickup can stay as it is.
        """
        delivery = self._nodes[idx]
        assert isinstance(delivery, RequestSolutionNode)
        i_pickup = min(self._requests[delivery.request_name].values())
        pickup = self._nodes[i_pickup]
        assert isinstance(pickup, RequestSolutionNode)
        ride_time = delivery.t_arr + delivery.t_wtg - pickup.t_dep
        excess = ride_time - self._scenario.ride_time_limit(
            self._agent_name, delivery.request_name
        )
        if excess <= tol:
            return True, None
        # a later pickup only helps as far as it replaces waiting on the way
        waiting = sum(
            n.t_wtg
            for n in self._nodes[i_pickup + 1 : idx + 1]
            if isinstance(n, RequestSolutionNode)
        )
        start = pickup.t_arr + pickup.t_wtg + excess
        latest = self._scenario.passenger_request(delivery.request_name).tw_pickup_late
        if waiting + tol < excess or start > latest + tol:
            return False, None
        return True, start

    def _propagate(
        self, i_beg: int, pickup_starts: Mapping[str, float], tol: float
    ) -> tuple[bool, tuple[int, float] | None]:
        """
        Propagate the route once; see _update_route.

        Args:
            i_beg: Index of the first node to update.
            pickup_starts: Earliest start of service at postponed pickups, by node name.
            tol: Tolerance for feasibility checks.

        Returns:
            bool: True if the route is feasible.
            tuple[int, float]: Route index and new start of service of a pickup that must
                be postponed, in which case propagation stopped early; None otherwise.
        """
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
                # a negative load is already infeasible (see can_carry below)
                a_name,
                n_prev.name,
                n_curr.name,
                max(0.0, n_prev.load_dep),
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
                earliest = max(tw_early, pickup_starts.get(n_curr.name, 0.0))
                t_wtg = max(0.0, earliest - n_curr.t_arr)
                # service must start in time
                t_dly = max(0.0, n_curr.t_arr + t_wtg - tw_late)
                if not self._scenario.limits.allows_delay(t_dly, tol):
                    soc_feasible = False
                t_dep = n_curr.t_arr + t_wtg + request.service_time
                n_curr.t_wtg = t_wtg
                n_curr.t_dly = t_dly
                n_curr.t_dep = t_dep
                n_curr.load_dep = n_curr.load_arr + load_delta
                n_curr.soc_dep = n_curr.soc_arr
                # a negative load_dep (e.g., delivering more than currently carried)
                # or one exceeding capacity is caught by can_carry (min_load=0.0)
                if not self._agent.can_carry(n_curr.load_dep):
                    soc_feasible = False
                if n_curr.type == NodeType.delivery:
                    ride_feasible, start = self._postponed_pickup(idx, tol)
                    if start is not None:
                        i_pickup = min(self._requests[n_curr.request_name].values())
                        return False, (i_pickup, start)
                    if not ride_feasible:
                        soc_feasible = False
            elif isinstance(n_curr, StationSolutionNode):
                soc_dep = min(1.0, max(n_curr.soc_target, n_curr.soc_arr))
                cs = self._scenario.stations[n_curr.cs_name]
                # a negative SoC is already infeasible (see above)
                t_chg = cs.replenish_time(max(0.0, n_curr.soc_arr), max(0.0, soc_dep))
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
                if elapsed_min > (self._agent.max_shift_h * 60.0) + tol:
                    soc_feasible = False
                closing_time = self._scenario.depots[
                    self._agent.depot_name
                ].closing_time
                if closing_time is not None and n_curr.t_arr > closing_time + tol:
                    soc_feasible = False
                if self._agent.max_cost is not None:
                    cost = sum(self._scenario.agent_costs(a_name, self._nodes).values())
                    if cost > self._agent.max_cost + tol:
                        soc_feasible = False
            else:
                raise JourneyFeasibilityError("invalid node type.")
        return soc_feasible, None

    def _depart_just_in_time(self) -> bool:
        """
        Leave the start later instead of waiting at the first request, so that the shift
        does not start too early. Only for a journey that leaves at the earliest time.

        Returns:
            bool: True if the route is feasible after propagation; False otherwise.
        """
        first = next(
            (n for n in self._nodes if isinstance(n, RequestSolutionNode)), None
        )
        if first is not None and first.t_wtg > 0.0:
            self._nodes[0].t_dep += first.t_wtg
            return self._full_update(1)
        return self._feasible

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
        self._feasible = self._update_route(i_beg, tol)
        return self._feasible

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
