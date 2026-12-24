"""
The built-in constructive heuristic. It also decides the fleet size of generated
scenarios (see InstanceMaker._grow_fleet).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from ..core import FreightRequest, PassengerRequest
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
        candidates = [
            f
            for f in self._available_stations
            if agent.can_use_station(
                self.scenario.stations[self.scenario.network.node(f).creator]
            )
        ]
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
        return ProblemSolution(
            scenario=self.scenario,
            solution_info=SolutionInfo(
                status=SolutionStatus.FEASIBLE,
                objective=objective,
                solver_name=ConstructiveHeuristic.name,
            ),
            agent_journeys=self.agent_journeys,
        )
