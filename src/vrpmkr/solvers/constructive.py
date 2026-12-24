"""
The built-in constructive heuristic. It also decides the fleet size of generated
scenarios (see InstanceMaker._grow_fleet).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core import PassengerRequest
from ..journey import (
    BaseJourney,
    FinalSolutionNode,
    FreightJourney,
    InitialSolutionNode,
    JourneyFeasibilityError,
    PassengerJourney,
    RequestSolutionNode,
    StationSolutionNode,
)
from ..network import NodeName, NodeType
from ..scenario import ProblemScenario
from ..solution import (
    ProblemSolution,
    SolutionGenerationError,
    SolutionInfo,
    SolutionStatus,
)
from ..spec import PROBLEM_CONTEXT_CONFIG
from .base import SolutionAlgorithm


class ConstructiveHeuristic(SolutionAlgorithm):
    """Greedy insertion of requests, in order of their earliest service time."""

    name = "Constructive"

    def solve(self, scenario: ProblemScenario) -> ProblemSolution:
        """
        Generate a constructive capacity- and SoC-feasible solution.

        Each journey is initialized with a direct (initial position-to-hub) connection.
        If the direct connection is SoC infeasible, one charging-station visit is
        inserted before the hub first. Afterwards, requests are inserted as follows:

        Requests are processed in ascending order of their earliest (pickup, or
        single-stop) time. For each request, compatible agents are ranked by their
        expected arrival time from the last (service) node of their current journey.
        The following is tried in order, for every agent, until the route is feasible:
          1. Serve the request; a (charging-station) CS copy is reachable afterwards.
          2. Recharge at a CS copy first, then serve the request. All reachable stations
             are tried, the one with the smallest detour first.
          3. Recharge after the request, and also before it if necessary. This serves
             requests from which the hub cannot be reached directly.
          4. Serve the request and reach the hub directly afterwards. This supports
             scenarios without any (available) charging stations.
        If no current agent can serve a request, the caller
        (InstanceMaker._build_candidate) grows the fleet by one agent and retries
        from scratch.

        For PassengerRequests (DARP), each request inserts a pickup+delivery node
        pair right before the journey's hub visit. For FreightRequests (VRPPD-family
        contexts), each request inserts a single delivery-then-pickup node right
        before the hub visit; the resulting per-agent load trajectory naturally
        trends toward "full"/"empty" for pure-backhaul/pure-delivery contexts, since
        stop generation is restricted accordingly (see PROBLEM_CONTEXT_CONFIG), but
        is not itself guaranteed/enforced as a hard end-of-route postcondition here.

        Args:
            scenario: The problem scenario.

        Returns:
            ProblemSolution: A feasible solution that serves every request.

        Raises:
            SolutionGenerationError: If the fleet cannot serve every request.
        """
        return _RouteBuilder(scenario).build()


@dataclass
class _RouteBuilder:
    """
    Working state of one ConstructiveHeuristic run.

    Attributes:
        scenario: The problem scenario.
        agent_journeys: Journeys built so far, keyed by agent names.
        _station_usage: Dict of CS names, their currently available duplicate index, and
            their maximum number of CS copies (limit).
    Properties:
        _available_stations: Earliest available instances of CS copies, which have not
            exceeded their duplicate limit.
    """

    scenario: ProblemScenario
    agent_journeys: dict[str, BaseJourney] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Start with every station copy unused."""
        self._station_usage: dict[str, list[int]] = {
            name: [1, self.scenario.nr_duplicates + 1]
            for name in self.scenario.stations
        }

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

    def _usable_stations(self, a_name: str, taken: str | None = None) -> list[str]:
        """
        Available station copies that the agent can use.

        Args:
            a_name: Agent name.
            taken: Station copy the agent is about to visit, if any. The next copy of
                the same station is returned in its place.

        Returns:
            list[str]: Names of the station copies, at most one per station.
        """
        network = self.scenario.network
        agent = self.scenario.agents[a_name]
        names = self._available_stations
        if taken is not None:
            names.remove(taken)
            cs_name = network.node(taken).creator
            next_idx, limit = self._station_usage[cs_name]
            if next_idx < limit:
                names.append(
                    NodeName.make_station_dpl_name(
                        next_idx + 1, NodeName.index(cs_name)
                    )
                )
        return [
            f
            for f in names
            if agent.can_use_station(self.scenario.stations[network.node(f).creator])
        ]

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
        Return the nearest reachable station that the agent can use and that has an
        available copy.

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
                stations at all, or none are both compatible and reachable within
                soc_min.
        """
        agent = self.scenario.agents[a_name]
        candidates = self._usable_stations(a_name)
        candidates.sort(key=lambda f: self.scenario.trip_dist[n_beg, f])
        for f in candidates:
            soc_drop = self.scenario.travel_soc_drop_agent(
                a_name, n_beg, f, load_native
            )
            if (soc_beg - soc_drop) >= agent.soc_min:
                return f
        return None

    def _load_if_unused(self, a_name: str, r_name: str) -> None:
        """
        If an agent is still unused and the problem context has an "as_needed" start
        load (see ProblemContextConfig), load it with exactly what the given freight
        stop needs delivered. The caller propagates the route.

        Args:
            a_name: Agent name.
            r_name: Freight stop about to be served.
        """
        journey = self.agent_journeys[a_name]
        policy = PROBLEM_CONTEXT_CONFIG[self.scenario.spec.context].start_load
        if not journey.is_unused or policy != "as_needed":
            return
        start = journey.node(0)
        start.load_arr = start.load_dep = self._effective_load_beg(a_name, r_name)

    def _station_visit(self, s_name: str) -> StationSolutionNode:
        """Visit to a station copy, with a full recharge."""
        node = self.scenario.network.node(s_name)
        return StationSolutionNode(
            name=node.name,
            type=NodeType.station,
            location=node.location,
            cs_name=node.creator,
            soc_target=1.0,
        )

    def _insert_before_hub(
        self,
        a_name: str,
        r_name: str,
        station_before: str | None = None,
        station_after: str | None = None,
    ) -> bool:
        """
        Insert a request right before a_name's hub visit, optionally with a station
        visit before and after it. An unused agent also departs as late as possible.
        Rolls back to the pre-attempt route if the result is infeasible.

        Args:
            a_name: Agent name, the journey of this agent is manipulated.
            r_name: Request name to insert.
            station_before: Station copy to visit right before the request, if any.
            station_after: Station copy to visit right after the request, if any.

        Returns:
            bool: True if the request was inserted feasibly; False otherwise (the
                journey is left unchanged).
        """
        journey = self.agent_journeys[a_name]
        network = self.scenario.network
        snapshot = journey.nodes
        was_unused = journey.is_unused
        self._load_if_unused(a_name, r_name)
        if station_before is not None:
            journey._insert_station(self._station_visit(station_before), -1)
        if isinstance(journey, PassengerJourney):
            p_node, d_node = network.pickup_delivery_nodes(r_name)
            journey._insert_request(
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
        elif isinstance(journey, FreightJourney):
            s_node = network.single_node(r_name)
            journey._insert_freight_stop(
                RequestSolutionNode(
                    name=s_node.name,
                    type=NodeType.freight,
                    location=s_node.location,
                    request_name=r_name,
                ),
                -1,
            )
        else:
            raise JourneyFeasibilityError(f"{a_name} cannot serve {r_name}")
        if station_after is not None:
            journey._insert_station(self._station_visit(station_after), -1)
        # each insertion only checks the nodes from its position on, and the start load
        # of an unused agent can have changed
        if was_unused or station_before is not None or station_after is not None:
            journey._full_update(1)
        if was_unused:
            journey._depart_just_in_time()
        if not journey.is_feasible:
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
            return False
        for s_name in (station_before, station_after):
            if s_name is not None:
                self._station_usage[network.node(s_name).creator][0] += 1
        return True

    def _after_serving(
        self, a_name: str, n_beg: str, soc_beg: float, r_name: str
    ) -> tuple[str, float, float] | None:
        """
        Compute the state of an agent after serving a request from a given node.

        Args:
            a_name: Agent name.
            n_beg: Node the agent leaves from.
            soc_beg: SoC when leaving.
            r_name: Request name to be serviced.

        Returns:
            tuple[str, float, float] | None: (last node of the request, SoC, load), or
                None if the request cannot be served.
        """
        request = self.scenario.requests[r_name]
        if isinstance(request, PassengerRequest):
            result = self._soc_after_passenger_request(a_name, n_beg, soc_beg, r_name)
            load = 0.0
        else:
            load_beg = self._effective_load_beg(a_name, r_name)
            result = self._soc_after_freight_stop(
                a_name, n_beg, soc_beg, load_beg, r_name
            )
            load = load_beg + request.net_load_delta
        return None if result is None else (*result, load)

    def _can_reach(
        self, a_name: str, n_beg: str, soc_beg: float, n_end: str, load: float
    ) -> bool:
        """Check whether a trip keeps the agent at or above its minimum SoC."""
        soc_drop = self.scenario.travel_soc_drop_agent(a_name, n_beg, n_end, load)
        return soc_beg - soc_drop >= self.scenario.agents[a_name].soc_min

    def _stations_before(self, a_name: str, r_name: str) -> list[str]:
        """
        Station copies that the agent can visit on the way to a request.

        Args:
            a_name: Agent name.
            r_name: Request name to be serviced afterwards.

        Returns:
            list[str]: Names of the station copies, smallest detour first.
        """
        scenario = self.scenario
        last = self.agent_journeys[a_name].node(-2)
        if (
            last.type == NodeType.station
            and not scenario.limits.allows_consecutive_stations
        ):
            return []
        if isinstance(scenario.requests[r_name], PassengerRequest):
            load = 0.0
            first = scenario.network.pickup_delivery_nodes(r_name)[0].name
        else:
            load = self._effective_load_beg(a_name, r_name)
            first = scenario.network.single_node(r_name).name
        reachable = [
            f
            for f in self._usable_stations(a_name)
            if self._can_reach(a_name, last.name, last.soc_dep, f, load)
        ]
        dist = scenario.trip_dist
        return sorted(reachable, key=lambda f: dist[last.name, f] + dist[f, first])

    def _station_after(
        self,
        a_name: str,
        n_beg: str,
        soc_beg: float,
        load: float,
        station_before: str | None,
    ) -> str | None:
        """
        Station copy with the smallest detour on the way from a request to the hub.

        Args:
            a_name: Agent name.
            n_beg: Last node of the request.
            soc_beg: SoC when leaving it.
            load: Load when leaving it.
            station_before: Station copy visited right before the request, if any.

        Returns:
            str | None: Name of the station copy, or None if there is none from which
                the hub can be reached.
        """
        h_name = self.agent_journeys[a_name].node(-1).name
        dist = self.scenario.trip_dist
        return min(
            (
                f
                for f in self._usable_stations(a_name, taken=station_before)
                if self._can_reach(a_name, n_beg, soc_beg, f, load)
                and self._can_reach(a_name, f, 1.0, h_name, load)
            ),
            key=lambda f: dist[n_beg, f] + dist[f, h_name],
            default=None,
        )

    def _serve_after_charging(self, agents: list[str], r_name: str) -> bool:
        """
        Insert a request together with one station visit right before it. The first
        feasible combination of agent and station is used.

        Args:
            agents: Names of the agents to try, in this order.
            r_name: Request name to insert.

        Returns:
            bool: True if the request was inserted; False otherwise.
        """
        for a_name in agents:
            h_name = self.agent_journeys[a_name].node(-1).name
            for station in self._stations_before(a_name, r_name):
                state = self._after_serving(a_name, station, 1.0, r_name)
                if state is None:
                    continue
                end, soc, load = state
                if self._can_reach(
                    a_name, end, soc, h_name, load
                ) and self._insert_before_hub(a_name, r_name, station_before=station):
                    return True
        return False

    def _serve_then_charge(self, agents: list[str], r_name: str) -> bool:
        """
        Insert a request together with a station visit right after it, and another one
        right before it if necessary. The first feasible combination is used.

        Args:
            agents: Names of the agents to try, in this order.
            r_name: Request name to insert.

        Returns:
            bool: True if the request was inserted; False otherwise.
        """
        for a_name in agents:
            last = self.agent_journeys[a_name].node(-2)
            for before in (None, *self._stations_before(a_name, r_name)):
                n_beg, soc_beg = (
                    (last.name, last.soc_dep) if before is None else (before, 1.0)
                )
                state = self._after_serving(a_name, n_beg, soc_beg, r_name)
                if state is None:
                    continue
                after = self._station_after(a_name, *state, station_before=before)
                if after is not None and self._insert_before_hub(
                    a_name, r_name, station_before=before, station_after=after
                ):
                    return True
        return False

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
        if not journey._insert_station(self._station_visit(s_name), -1):
            self.agent_journeys[a_name] = BaseJourney.new(
                self.scenario, a_name, snapshot
            )
            return False
        self._station_usage[self.scenario.network.node(s_name).creator][0] += 1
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

    def build(self) -> ProblemSolution:
        """Build the routes; see ConstructiveHeuristic.solve for the method."""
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

        # reversed, to pop(-1) for faster execution; ties keep the order of the requests
        r_unassigned = sorted(self.scenario.requests, key=_request_sort_key)[::-1]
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
            # 1. serve, a CS is reachable afterwards
            for a_name in compatible_agents:
                if not self._available_stations:
                    break
                if can_do_then_reach_cs(a_name) and self._insert_before_hub(
                    a_name, r_name
                ):
                    r_served = True
                    break
            # 2. and 3. recharge before and/or after serving
            r_served = (
                r_served
                or self._serve_after_charging(compatible_agents, r_name)
                or self._serve_then_charge(compatible_agents, r_name)
            )
            # 4. serve, only the agent's own hub is reachable afterwards
            if not r_served:
                for a_name in compatible_agents:
                    h_name = self.agent_journeys[a_name].node(-1).name
                    if can_do_then_reach_hub(
                        a_name, h_name
                    ) and self._insert_before_hub(a_name, r_name):
                        r_served = True
                        break
            if not r_served:
                raise SolutionGenerationError(
                    f"no compatible agent can feasibly serve request {r_name!r}"
                )
            r_unassigned.pop(-1)

        objective, _, _ = self.scenario.evaluate_objective(self.agent_journeys)
        return ProblemSolution(
            scenario=self.scenario,
            solution_info=SolutionInfo(
                status=SolutionStatus.FEASIBLE,
                objective=objective,
                solver_name=ConstructiveHeuristic.name,
            ),
            agent_journeys=self.agent_journeys,
        )
