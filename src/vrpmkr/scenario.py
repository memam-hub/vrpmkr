"""
The problem to solve: agents, requests, stations, depots, and network, with the travel
and objective functions, and the learning-feature export.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from . import registry
from .core import (
    AnyRequest,
    BaseAgent,
    BaseRequest,
    BaseStation,
    DepotNode,
    FreightRequest,
    PassengerRequest,
    Validator,
)
from .journey import (
    BaseJourney,
    RequestSolutionNode,
    SolutionNode,
    StationSolutionNode,
)
from .network import Network
from .spec import (
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)


class ScenarioFeasibilityError(RuntimeError):
    """Raised when the scenario data fails a basic feasibility check."""


class ObjectiveComponents(StrEnum):
    """
    Components of the objective (cost) function:
        - Dispatch: One-time cost incurred when an agent leaves its depot.
        - Operation: Operating cost per km of traveled distance.
        - Charging: Cost of charging at a replenish (charging) station per min.
        - Waiting: Penalized time due to early arrivals (before time window opens).
        - Delay: Penalized time due to late service starts (after time window closes).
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
        cost_dly: Penalized cost of delays (due to late service starts) per minute.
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


@dataclass(frozen=True)
class ScenarioLimits:
    """
    Hard service limits of a scenario. They hold for every request, whichever algorithm
    solves the scenario. See ScenarioLimits.default for the values per problem context.

    Attributes:
        max_delay_min: Maximum delay in minutes, i.e., how long after the end of its time
            window a service may start. None = no limit: delays are only penalized (soft
            time windows). 0 = hard time windows.
        max_ride_factor: Maximum time that a passenger spends on board, as a multiple of
            the direct trip: from leaving the pickup until service starts at the
            delivery. None = no limit. Has no effect on freight requests.
    """

    max_delay_min: float | None = None
    max_ride_factor: float | None = 2.5

    def __post_init__(self) -> None:
        if self.max_delay_min is not None:
            Validator.is_non_negative("max_delay_min", self.max_delay_min)
        if self.max_ride_factor is not None:
            Validator.is_less_equal("1.0", 1.0, "max_ride_factor", self.max_ride_factor)

    @classmethod
    def default(cls, context: ProblemContext) -> ScenarioLimits:
        """Return the default limits: a maximum delay of 15 min for DARP only."""
        return cls(max_delay_min=15.0 if context == ProblemContext.DARP else None)

    @property
    def has_hard_time_windows(self) -> bool:
        """True if no delay is allowed at all."""
        return self.max_delay_min == 0.0

    def allows_delay(self, delay: float, tol: float = 1.0e-6) -> bool:
        """Whether a delay (min) is within the limit."""
        return self.max_delay_min is None or delay <= self.max_delay_min + tol

    @classmethod
    def from_dict(cls, data: dict) -> ScenarioLimits:
        return cls(**data)

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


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
        limits: Hard service limits: maximum delay and ride time.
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
    limits: ScenarioLimits = field(default_factory=ScenarioLimits)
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

    def agent_costs(
        self, a_name: str, nodes: Sequence[SolutionNode]
    ) -> dict[ObjectiveComponents, float]:
        """
        Return the costs that an agent causes on a route, without penalties for waiting
        or delays. Their sum is limited by BaseAgent.max_cost.

        Args:
            a_name: Agent name.
            nodes: Visited nodes in order, including the start and the depot.
        """
        agent = self.agents[a_name]
        # an agent that serves no request is "not dispatched", but may still move
        is_used = any(isinstance(n, RequestSolutionNode) for n in nodes)
        distance_m = sum(
            self.trip_dist[(i.name, j.name)] for i, j in itertools.pairwise(nodes)
        )
        return {
            ObjectiveComponents.DISPATCH: agent.cost_dispatch if is_used else 0.0,
            ObjectiveComponents.OPERATION: (
                1.0e-3 * agent.cost_per_km_opr * distance_m
            ),
            ObjectiveComponents.CHARGING: sum(
                self.stations[n.cs_name].cost_per_min * n.charge_time
                for n in nodes
                if isinstance(n, StationSolutionNode)
            ),
        }

    def ride_time_limit(self, a_name: str, r_name: str) -> float:
        """
        Return the maximum time (min) that a passenger may spend on board; infinite if
        there is no limit (see ScenarioLimits.max_ride_factor).

        Args:
            a_name: Name of the serving agent, whose driving cycle sets the direct time.
            r_name: Passenger request name.
        """
        factor = self.limits.max_ride_factor
        if factor is None:
            return math.inf
        pickup, delivery = self.network.pickup_delivery_nodes(r_name)
        return factor * self.network.time(pickup.name, delivery.name, a_name)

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
            nodes = journey.nodes
            for component, cost in self.agent_costs(a_name, nodes).items():
                components[component] += cost
                routes[a_name] += cost
            for node in nodes:
                if isinstance(node, RequestSolutionNode):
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
        via a CS round-trip (nearest compatible station before/after) OR a hub round-trip
        (the agent's own depot before/after, assuming a full charge); relaxing
        SoC is never an option. With no compatible charging station at
        all, only the hub round-trip is checked -- this is what makes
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
        # each agent's own stations: only those that it can be replenished at
        station_nodes = {
            a_name: [
                network.single_node(cs_name).name
                for cs_name, station in stations.items()
                if agent.can_use_station(station)
            ]
            for a_name, agent in agents.items()
        }

        def _nearest_station(a_name: str, n_name: str) -> str | None:
            """Return the agent's nearest compatible station to a node, if any."""
            return min(
                station_nodes[a_name],
                key=lambda n: network.dist(n, n_name),
                default=None,
            )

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
                feasible = False
                for a_name in a_compatible:
                    agent = agents[a_name]
                    hub_name = network.single_node(agent.depot_name).name
                    s_near_p = _nearest_station(a_name, p_name)
                    s_near_d = _nearest_station(a_name, d_name)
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
                feasible = False
                for a_name in a_compatible:
                    agent = agents[a_name]
                    hub_name = network.single_node(agent.depot_name).name
                    for anchor in (_nearest_station(a_name, s_name), hub_name):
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
            for node_name in station_nodes[a_name]:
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
            limits=ScenarioLimits.from_dict(data["limits"]),
        )
        return scenario

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable scenario representation without inferred data."""
        return {
            "name": self.spec.name,
            "generation_data": self.generation_data,
            "objective_costs": self.objective_costs.to_dict(),
            "limits": self.limits.to_dict(),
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
            "limits": self.limits.to_dict(),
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
